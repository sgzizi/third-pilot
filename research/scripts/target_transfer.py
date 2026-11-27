"""Estimate a receive chain from unknown pilots and localize an untouched target."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from comparison_stats import paired_change, wilson
from localization_budget import (EQUAL_SHARE, RANGE_BOUNDS, choose_candidates, coadd,
                                 draw_scene, fit_slots, impairments)
from nearfield import normalized_distance, range_from_uv, uv_from_range
from oracle_diagnostic import U_MAX
from validation_suite import APERTURE, K_D, RESULTS, X, Z


SEED = 9331543
CALIBRATION_SNR_DB = 35
TARGET_SNR_DB = 25
TARGET_U_RANGE = (-.76, .76)
TARGET_R_RANGE = (1.45, 4.0)
SUCCESS_M = .10
THIRD_METHOD = "distinct_third"
ORACLE_METHOD = "known_static_chain"
SPREADING_REPEAT_METHODS = ("repeat_spreading_1", "repeat_spreading_2")
METRICS = ("position_m", "range_m", "angle_deg", "chain_rms_deg")
METRIC_LEVELS = (.50, .90)
BOOTSTRAPS = 3000
TARGET_SEARCH = None


def initialize_target_search():
    global TARGET_SEARCH
    TARGET_SEARCH = BoundedTargetSearch()


def phasor(values):
    return np.exp(1j * np.angle(values))


def spherical_phase(uv):
    distances, _ = normalized_distance(Z, uv)
    return np.exp(-1j * K_D * distances)


class BoundedTargetSearch:
    """Profile scalar source gain with spherical matched filtering and refinement."""

    def __init__(self, range_bounds=RANGE_BOUNDS):
        self.lower = [-U_MAX, np.log(range_bounds[0])]
        self.upper = [U_MAX, np.log(range_bounds[1])]
        direction, log_range = np.meshgrid(
            np.linspace(self.lower[0], self.upper[0], 177),
            np.linspace(self.lower[1], self.upper[1], 36), indexing="ij",
        )
        self.grid = np.column_stack([direction.ravel(), log_range.ravel()])
        uv = uv_from_range(self.grid[:, 0], np.exp(self.grid[:, 1]), APERTURE)
        self.adjoint = spherical_phase(uv).conj().T.copy()

    def estimate(self, pilots):
        scores = np.abs(self.adjoint @ pilots)**2
        return np.stack([self.fit(pilot, scores[:, col]) for col, pilot in enumerate(pilots.T)])

    def fit(self, pilot, scores):
        def model(parameters):
            uv = uv_from_range(parameters[0], np.exp(parameters[1]), APERTURE)
            phase, jac = normalized_distance(Z, uv[None])
            u, v = uv
            jac = jac[:, 0, :]
            jac[:, 0] -= jac[:, 1] * (2 * u * v / (1 - u**2))
            jac[:, 1] *= -v
            steer = np.exp(-1j * K_D * phase[:, 0])
            return steer, (-1j * K_D) * steer[:, None] * jac

        def residual(parameters):
            steer, _ = model(parameters)
            error = pilot - steer * np.vdot(steer, pilot) / len(steer)
            return np.r_[error.real, error.imag]

        def derivative(parameters):
            steer, jac = model(parameters)
            gain = np.vdot(steer, pilot) / len(steer)
            d_gain = jac.conj().T @ pilot / len(steer)
            d_error = -jac * gain - steer[:, None] * d_gain
            return np.vstack((d_error.real, d_error.imag))

        starts = np.argpartition(scores, -3)[-3:]
        candidates = [least_squares(residual, self.grid[index], jac=derivative,
                                    bounds=(self.lower, self.upper), max_nfev=35) for index in starts]
        best = min(candidates, key=lambda fit: fit.cost).x
        return uv_from_range(best[0], np.exp(best[1]), APERTURE)


def chain_estimate(pilots, estimated_geometry, nominal_snr):
    if not np.all(np.isfinite(estimated_geometry)):
        return None
    depropagated = phasor(pilots) * spherical_phase(estimated_geometry).conj()
    receiver = depropagated[:, 0]
    for _ in range(12):
        pilot_phase = phasor(np.sum(receiver[:, None].conj() * depropagated, axis=0))
        receiver = phasor((depropagated * pilot_phase.conj()) @ nominal_snr)
    return receiver


def observation_fields(rng, positions, ranges):
    truth = uv_from_range(positions, ranges, APERTURE)
    # Target is generated last, after two replica slots and every candidate.
    slot_users = np.r_[np.arange(len(truth) - 1), 0, 1, len(truth) - 1]
    distances, _ = normalized_distance(Z, truth[slot_users])
    spreading = 1 / (1 + APERTURE * distances / ranges[slot_users])
    gains = 10 ** (rng.normal(0, .5, (len(X), 1)) / 20)
    chain = np.exp(1j * rng.uniform(-np.pi, np.pi, len(X)))
    pilot_phases = np.exp(1j * rng.uniform(-np.pi, np.pi, len(slot_users)))
    channels = gains * spreading * np.exp(-1j * K_D * distances) * chain[:, None] * pilot_phases
    channels /= np.sqrt(np.mean(np.abs(channels)**2, axis=0))
    noise = (rng.standard_normal(channels.shape) + 1j * rng.standard_normal(channels.shape)) / np.sqrt(2)
    drift = impairments(rng, len(slot_users))
    return truth, chain, channels, noise, drift


def fit_receiver_chains(channels, noise, chosen, *, include_spreading_repeats=False,
                        third_share=EQUAL_SHARE):
    """Estimate phase from calibration slots only, with replica slots last."""
    total = 10 ** (CALIBRATION_SNR_DB / 10)
    half = np.full(2, total / 2)
    if third_share == EQUAL_SHARE:
        powers = np.full(3, total / 3)
    else:
        powers = total * np.array([(1 - third_share) / 2] * 2 + [third_share])
    pair = channels[:, :2] + noise[:, :2] / np.sqrt(half)
    triplet_slots = [0, 1, chosen]
    triplet = channels[:, triplet_slots] + noise[:, triplet_slots] / np.sqrt(powers)
    chains = {
        "two_pilots": chain_estimate(pair, fit_slots(pair, half), half),
        THIRD_METHOD: chain_estimate(triplet, fit_slots(triplet, powers), powers),
    }
    for user in (0, 1):
        repeat_slot = channels.shape[1] - 2 + user
        replica = channels[:, repeat_slot] + noise[:, repeat_slot] / np.sqrt(powers[2])
        combined = triplet[:, :2].copy()
        combined[:, user] = coadd(combined[:, user], replica, powers[user], powers[2])
        repetition_snr = powers[:2].copy()
        repetition_snr[user] += powers[2]
        fit = fit_slots(combined, repetition_snr)
        repetition = np.column_stack((triplet[:, :2], replica))
        repeat_geometry = [0, 1, user]
        chains[f"repeat_{user + 1}"] = chain_estimate(repetition, fit[repeat_geometry], powers)
        if include_spreading_repeats:
            spreading_fit = fit_slots(combined, repetition_snr, spreading=True)
            chains[SPREADING_REPEAT_METHODS[user]] = chain_estimate(
                repetition, spreading_fit[repeat_geometry], powers,
            )
    return chains


def localization_error(estimated, truth):
    estimate_range = range_from_uv(estimated, APERTURE)
    true_range = range_from_uv(truth, APERTURE)
    angle = np.arcsin(estimated[0]) - np.arcsin(truth[0])
    distance = estimate_range - true_range
    squared = distance**2 + 4 * estimate_range * true_range * np.sin(angle / 2)**2
    return float(np.sqrt(squared)), float(abs(distance)), float(abs(np.rad2deg(angle)))


def assess_target(pilot, chain_fits, true_chain, target_truth):
    values = {name: (np.inf,) * len(METRICS) for name in chain_fits}
    active = {name: estimate for name, estimate in chain_fits.items() if estimate is not None}
    if not active:
        return values
    corrected = np.column_stack([pilot * estimate.conj() for estimate in active.values()])
    results = TARGET_SEARCH.estimate(corrected)
    for (name, estimate), uv in zip(active.items(), results):
        difference = estimate * true_chain.conj()
        difference *= phasor(difference.mean()).conj()
        phase_error = float(np.rad2deg(np.sqrt(np.mean(np.angle(difference)**2))))
        values[name] = (*localization_error(uv, target_truth), phase_error)
    return values


def draw_transfer_scene(seed, index):
    """Share the original draw order across independent-target experiments."""
    seeds = np.random.SeedSequence([seed, index]).spawn(3)
    calibration_rng, target_rng, signal_rng = map(np.random.default_rng, seeds)
    layout, calibrator_u, calibrator_r = draw_scene(calibration_rng, index)
    chosen = choose_candidates(calibration_rng, calibrator_u, calibrator_r)["cubic"]
    target_u = target_rng.uniform(*TARGET_U_RANGE)
    target_r = target_rng.uniform(*TARGET_R_RANGE)
    fields = observation_fields(
        signal_rng, np.r_[calibrator_u, target_u], np.r_[calibrator_r, target_r],
    )
    return layout, chosen, *fields


def run_chunk(task):
    seed, first, last = task
    rows = []
    for index in range(first, last):
        layout, chosen, truth, chain, channels, noise, drift = draw_transfer_scene(seed, index)
        target_norm = 10 ** (TARGET_SNR_DB / 20)
        perturbed = channels * np.exp(1j * np.deg2rad(1) * drift)
        for condition, calibration, target in (
            ("clean", channels, channels[:, -1]),
            ("target_drift_1deg", channels, perturbed[:, -1]),
            ("calibration_and_target_drift_1deg", perturbed, perturbed[:, -1]),
        ):
            if condition != "target_drift_1deg":
                receivers = fit_receiver_chains(
                    calibration[:, :-1], noise[:, :-1], chosen, include_spreading_repeats=True,
                )
                spreading_receivers = {
                    method: receivers.pop(method) for method in SPREADING_REPEAT_METHODS
                }
                receivers[ORACLE_METHOD] = chain
            pilot = target + noise[:, -1] / target_norm
            errors = assess_target(pilot, receivers, chain, truth[-1])
            # Keep the original target search batch for the phase-only controls.
            errors.update(assess_target(pilot, spreading_receivers, chain, truth[-1]))
            for name, metrics in errors.items():
                rows.append(dict(trial=index, method=name, condition=condition, calibration_layout=layout,
                                 **dict(zip(METRICS, metrics))))
    print(f"Transfer scenes {first}–{last}", flush=True)
    return rows


def json_values(values):
    return [float(item) if np.isfinite(item) else None for item in values]


def summarize(rows):
    conditions = {}
    for row in rows:
        conditions.setdefault(row["condition"], {}).setdefault(row["method"], []).append(row)
    rng = np.random.default_rng(604148)
    # The new success-rate comparisons must not advance the existing bootstrap stream.
    spreading_rng = np.random.default_rng(604149)
    report = {}
    for condition, groups in conditions.items():
        count = len(groups[THIRD_METHOD])
        samples = rng.integers(0, count, (BOOTSTRAPS, count))
        methods, estimated, resampled = {}, {}, {}
        for method, items in groups.items():
            values = np.array([[row[metric] for metric in METRICS] for row in items])
            estimated[method] = values
            quantiles = np.quantile(values, METRIC_LEVELS, method="inverted_cdf", axis=0)
            resampled[method] = np.quantile(values[samples], METRIC_LEVELS, method="inverted_cdf", axis=1)
            intervals = np.quantile(resampled[method], [.025, .975], method="inverted_cdf", axis=1)
            successes = int(np.count_nonzero(values[:, 0] <= SUCCESS_M))
            methods[method] = {
                "scenes": count, "invalid": int(np.count_nonzero(~np.isfinite(values[:, 0]))),
                "within_10cm": successes, "within_10cm_wilson_95": wilson(successes, count),
                "quantiles": {metric: dict(
                    p50=json_values(quantiles[:, j])[0], p90=json_values(quantiles[:, j])[1],
                    p50_bootstrap_95=json_values(intervals[:, 0, j]), p90_bootstrap_95=json_values(intervals[:, 1, j]),
                ) for j, metric in enumerate(METRICS)},
            }
        paired = {}
        winning = estimated[THIRD_METHOD]
        for method in groups:
            if method in (THIRD_METHOD, ORACLE_METHOD):
                continue
            baseline = estimated[method]
            with np.errstate(invalid="ignore"):
                delta = resampled[method] - resampled[THIRD_METHOD]
                observed = (np.quantile(baseline, METRIC_LEVELS, method="inverted_cdf", axis=0)
                            - np.quantile(winning, METRIC_LEVELS, method="inverted_cdf", axis=0))
            success_rng = spreading_rng if method in SPREADING_REPEAT_METHODS else rng
            paired[method] = {
                "success_change": paired_change(
                    baseline[:, 0] <= SUCCESS_M, winning[:, 0] <= SUCCESS_M, success_rng,
                ),
                "baseline_minus_distinct_third_quantiles": {metric: dict(
                    p50=json_values(observed[:, j])[0], p90=json_values(observed[:, j])[1],
                    p50_paired_bootstrap_95=paired_interval(delta[0, :, j]),
                    p90_paired_bootstrap_95=paired_interval(delta[1, :, j]),
                ) for j, metric in enumerate(METRICS)},
            }
        report[condition] = {"methods": methods, "paired_vs_distinct_third": paired}
    return report


def paired_interval(values):
    if np.isnan(values).any():
        return None
    return json_values(np.quantile(values, [.025, .975], method="inverted_cdf"))


def verify():
    rng = np.random.default_rng(943)
    truth, chain, channels, _, _ = observation_fields(rng, np.array([-.4, .5, .7, -.65]),
                                                     np.array([1.6, 2.3, 1.6, 2.2]))
    approximation = chain_estimate(channels[:, :3], truth[:3], np.ones(3))
    phase_agreement = approximation * chain.conj()
    np.testing.assert_allclose(phase_agreement, phase_agreement[0], atol=5e-14)
    np.testing.assert_allclose(np.mean(np.abs(channels)**2, axis=0), 1, atol=1e-14)
    np.testing.assert_allclose(localization_error(truth[0], truth[0]), 0)
    adjusted = (channels[:, -1] * chain.conj())[:, None]
    np.testing.assert_allclose(BoundedTargetSearch().estimate(adjusted)[0], truth[-1], atol=2e-7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=384)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=type(RESULTS), default=RESULTS / "target_transfer")
    args = parser.parse_args()
    if args.trials < 4 or args.trials % 4 or args.jobs < 1:
        parser.error("trials must be a positive multiple of four and jobs must be positive")
    started = perf_counter()
    verify()
    chunk = 12
    tasks = [(args.seed, first, min(args.trials, first + chunk)) for first in range(0, args.trials, chunk)]
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize_target_search) as pool:
        rows = [row for batch in pool.map(run_chunk, tasks) for row in batch]
    result = dict(
        seed=args.seed, scenes=args.trials, total_calibration_snr_db=CALIBRATION_SNR_DB,
        target_snr_db=TARGET_SNR_DB, target_u_uniform=list(TARGET_U_RANGE), target_r_uniform_m=list(TARGET_R_RANGE),
        shared_known_radial_search_zone_m=list(RANGE_BOUNDS),
        success_m=SUCCESS_M, bootstrap_replicates=BOOTSTRAPS, pilot_slots={
            "two_pilots": [0.5, 0.5], "distinct_third": [1 / 3] * 3, "repeat_1": [1 / 3] * 3, "repeat_2": [1 / 3] * 3,
            **{method: [1 / 3] * 3 for method in SPREADING_REPEAT_METHODS},
        },
        calibration_geometry="Half angularly separated and half near-collinear reference pairs; half of each 40% farther. Coarse geometry prior used only to select a distinct third; phase fit gets no true or coarse locations.",
        chain_fit="Depropagate using estimated absolute spherical geometry; weighted alternating synchronization over receiver-only and pilot-only unit phases. Repeat baselines use all three raw slots for synchronization after geometry fits on the coadd.",
        spreading_repeats="Amplitude-assisted repeats add centered log-magnitude contrasts from known 1/d spreading in the same calibration geometry fit. The phase synchronization and target matched filter are unchanged.",
        target_protocol="Independent RNG stream draws the location; raw target pilot and drift shared exactly across estimators. Data are only used after phase fit. Scores are coplanar absolute angle, radial range and Euclidean position errors.",
        oracle_protocol="Given exact static receiver phase only; the same per-target drift is unknown to the matched-filter oracle in the two drift conditions.",
        drift="Independent standardized per-slot residuals. 35% variance shared within contiguous 16-chain blocks. Clean, target-only 1 degree RMS, or same RMS independently in calibration and target slots.",
        uncertainty="Independent paired scene resampling, percentile intervals. Quantiles with nonfinite endpoints are null, and invalid fits count as failures.",
        conditions=summarize(rows), runtime_s=perf_counter() - started,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
