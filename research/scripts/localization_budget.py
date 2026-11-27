"""Compare equal-energy, three-slot pilot allocations in randomized 60 GHz scenes."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from comparison_stats import paired_change, wilson
from nearfield import (center_rows, distances_to_contrasts, estimate_geometry, fisher_common,
                       normalized_distance, range_from_uv, reference_contrasts,
                       relative_prediction, spreading_prediction, uv_from_range)
from pilot_selection import wavefront_gradients, weak_direction
from validation_suite import APERTURE, K_D, RESULTS, WAVELENGTH, X, Z


SEED = 2057723
SNR_DB = 35
EPSILON = APERTURE / 2
V_BOUNDS = (.006, .23)
RANGE_BOUNDS = (1.20, 4.25)
SUCCESS_M = .10
SHARES = (.001, .01, .04, .12, 1 / 3)
EQUAL_SHARE = 1 / 3


def draw_scene(rng, trial):
    candidate_u = rng.uniform(-.78, .78, 8)
    if trial % 2 == 0:
        group = "spread"
        u = np.r_[rng.uniform(-.55, -.15), rng.uniform(.15, .55), candidate_u]
        r = np.r_[rng.uniform(1.50, 2.40, 2), rng.uniform(1.45, 2.85, len(candidate_u))]
    else:
        group = "clustered"
        center = rng.choice([-1, 1]) * rng.uniform(.27, .64)
        u = np.r_[center + rng.uniform(-.06, .06, 2), candidate_u]
        r = np.r_[rng.uniform(1.45, 1.85), rng.uniform(2.00, 2.65),
                  rng.uniform(1.45, 2.85, len(candidate_u))]
    if trial % 4 >= 2:
        r *= 1.4
    return group, u, r


def candidate_geometry(rng, u, r):
    coarse_u = np.clip(u + .035 * rng.standard_normal(len(u)), -.85, .85)
    coarse_r = r * np.exp(.12 * rng.standard_normal(len(r)))
    coarse = uv_from_range(coarse_u, coarse_r, APERTURE)
    gradients, _ = wavefront_gradients(coarse, EPSILON)
    cubic = np.abs((gradients[2:] - gradients[0]) @ weak_direction(gradients))
    angular = np.min(np.abs(coarse_u[2:, None] - coarse_u[:2]), axis=1)
    return coarse, {"cubic": 2 + int(np.argmax(cubic)), "angular": 2 + int(np.argmax(angular))}


def choose_candidates(rng, u, r):
    return candidate_geometry(rng, u, r)[1]


def cartesian_jacobian(uv):
    """Map errors in physical [u, v/epsilon] coordinates to x-y meters."""
    u, v = uv.T
    r = range_from_uv(uv, APERTURE)
    root = np.sqrt(1 - u**2)
    radial = np.column_stack((u, root))
    radial_u = np.column_stack((np.ones_like(u), -u / root))
    derivative_u = radial_u * r[:, None] - radial * (2 * u * r / root**2)[:, None]
    derivative_w = -radial * (r * EPSILON / v)[:, None]
    return np.stack((derivative_u, derivative_w), axis=-1)


def predicted_position_risk(uv, powers):
    """Largest first-pair Cartesian CRB trace for this local geometry."""
    _, jac = relative_prediction(X, WAVELENGTH, uv)
    jac[..., 1] *= EPSILON
    whiten = reference_contrasts(powers)
    parameter_count = 2 * len(uv)
    efficient = np.einsum("ij,mjkb->mikb", whiten, jac).reshape(-1, parameter_count)
    _, singular_values, right = np.linalg.svd(efficient, full_matrices=False)
    if singular_values[-1] <= 1e-12 * singular_values[0]:
        return float("inf")
    root_covariance = (right.T / singular_values).reshape(len(uv), 2, parameter_count)
    position_root = cartesian_jacobian(uv[:2]) @ root_covariance[:2]
    return np.max(np.sum(position_root**2, axis=(1, 2)))


def impairments(rng, slots):
    """Per-link perturbations with a 16-chain block component."""
    blocks = rng.standard_normal((int(np.ceil(len(X) / 16)), slots))
    grouped = np.repeat(blocks, 16, axis=0)[:len(X)]
    return np.sqrt(.65) * rng.standard_normal((len(X), slots)) + np.sqrt(.35) * grouped


def draw_case(rng, u, r):
    truth = uv_from_range(u, r, APERTURE)
    users = np.r_[np.arange(len(truth)), 0, 1]
    distance, _ = normalized_distance(Z, truth[users])
    spreading = 1 / (1 + APERTURE * distance / r[users])
    gain = 10 ** (rng.normal(0, .5, (len(X), 1)) / 20)
    chain = rng.uniform(-np.pi, np.pi, (len(X), 1))
    pilot_phase = rng.uniform(-np.pi, np.pi, (1, len(users)))
    base = gain * spreading * np.exp(1j * (chain + pilot_phase - K_D * distance))
    noise = (rng.standard_normal(base.shape) + 1j * rng.standard_normal(base.shape)) / np.sqrt(2)
    amplitude_error = impairments(rng, len(truth))[:, users]
    phase_error = impairments(rng, len(users))
    return truth, base, noise, phase_error, amplitude_error


def observations(case, phase_rms_deg, amplitude_rms_db):
    _, base, _, phase_error, amplitude_error = case
    channel = base * np.exp(1j * np.deg2rad(phase_rms_deg) * phase_error)
    channel *= 10 ** (amplitude_rms_db * amplitude_error / 20)
    return channel / np.sqrt(np.mean(np.abs(channel)**2, axis=0))


def coadd(primary, replica, primary_power, replica_power):
    """Phase-align the replicas and coadd at inverse noise variance."""
    relative_phase = np.angle(np.vdot(primary, replica))
    replica = replica * np.exp(-1j * relative_phase)
    return (primary_power * primary + replica_power * replica) / (primary_power + replica_power)


def physical_error(fit, uv):
    if not np.all(np.isfinite(fit)):
        return (float("inf"),) * 3
    angle_fit, angle_true = (np.arcsin(points[:2, 0]) for points in (fit, uv))
    r_fit, r_true = (range_from_uv(points[:2], APERTURE) for points in (fit, uv))
    missed_range = r_fit - r_true
    missed_angle = angle_fit - angle_true
    squared_position = missed_range**2 + 4 * r_fit * r_true * np.sin(missed_angle / 2)**2
    return np.sqrt(np.max(squared_position)), np.max(np.abs(missed_range)), np.rad2deg(np.max(np.abs(missed_angle)))


def weak_info(uv, snr):
    jac = fisher_common(X, WAVELENGTH, uv, snr, EPSILON)
    return np.linalg.svd(jac, compute_uv=False)[-1]**2


def fit_slots(slots, powers, spreading=False):
    return estimate_geometry(slots, X, WAVELENGTH, powers, v_bounds=V_BOUNDS,
                             range_bounds=RANGE_BOUNDS, spreading=spreading)


def fit_allocation(truth, channel, noise, picks, powers, alternate_rules):
    first_two = channel[:, :2] + noise[:, :2] / np.sqrt(powers[:2])
    estimates = {}
    evaluated = {}
    for method, candidate in picks.items():
        if method == "angular" and not alternate_rules:
            continue
        if candidate not in evaluated:
            third = channel[:, candidate] + noise[:, candidate] / np.sqrt(powers[2])
            slots = np.column_stack((first_two, third))
            evaluated[candidate] = (fit_slots(slots, powers), weak_info(truth[[0, 1, candidate]], powers))
        estimates[method] = evaluated[candidate]
    for repeated in (0, 1):
        slot = len(truth) + repeated
        receiver = channel[:, slot] + noise[:, slot] / np.sqrt(powers[2])
        combined = first_two.copy()
        combined[:, repeated] = coadd(first_two[:, repeated], receiver, powers[repeated], powers[2])
        repetition_snr = powers[:2].copy()
        repetition_snr[repeated] += powers[2]
        estimates[f"repeat_{repeated + 1}"] = (fit_slots(combined, repetition_snr), weak_info(truth[:2], repetition_snr))
        if alternate_rules:
            estimates[f"repeat_spreading_{repeated + 1}"] = (fit_slots(combined, repetition_snr, spreading=True), None)
    return estimates


def simulate_chunk(specification):
    trials, seed, first, last = specification
    total_snr = 10 ** (SNR_DB / 10)
    records = []
    for index in range(first, min(last, trials)):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        group, u, r = draw_scene(rng, index)
        coarse, picks = candidate_geometry(rng, u, r)
        case = draw_case(rng, u, r)
        truth, _, noise, _, _ = case
        pair_info = weak_info(truth[:2], [total_snr / 2] * 2)
        risks = {share: [predicted_position_risk(coarse[[0, 1, index]], total_snr * np.array(
            [(1 - share) / 2] * 2 + [share])) for index in range(2, len(coarse))] for share in SHARES}
        for phase_deg, amplitude_db, shares in (
            (0, 0, SHARES), (0, .20, (EQUAL_SHARE,)), (1, .20, (.12, EQUAL_SHARE)),
            (3, .20, (EQUAL_SHARE,)),
        ):
            channel = observations(case, phase_deg, amplitude_db)
            for share in shares:
                powers = total_snr * np.array([(1 - share) / 2] * 2 + [share])
                selected = dict(picks, cartesian=2 + int(np.argmin(risks[share])))
                optimized = fit_allocation(truth, channel, noise, selected, powers, share == EQUAL_SHARE)
                for method, (fit, info) in optimized.items():
                    distance, range_error, angle = physical_error(fit, truth)
                    records.append(dict(
                        trial=index, layout=group, range_scale=1.4 if index % 4 >= 2 else 1,
                        phase_rms_deg=phase_deg, amplitude_rms_db=amplitude_db, share=share,
                        method=method, third_candidate=selected.get(method),
                        position_m=distance, range_m=range_error, angle_deg=angle,
                        weak_gain=None if info is None else info / pair_info,
                    ))
    print(f"Scenes {first}–{min(last, trials)}", flush=True)
    return records


def paired_p90(base, challenger, rng):
    if not np.all(np.isfinite(np.r_[base, challenger])):
        return None
    samples = rng.integers(0, len(base), size=(4000, len(base)))
    differences = np.quantile(base[samples], .9, axis=1) - np.quantile(challenger[samples], .9, axis=1)
    return dict(difference_m=np.quantile(base, .9) - np.quantile(challenger, .9),
                paired_bootstrap_95=np.quantile(differences, [.025, .975]).tolist())


def summarize(rows):
    groups = {}
    for row in rows:
        key = f"{row['phase_rms_deg']}|{row['amplitude_rms_db']:g}|{row['share']:.8g}"
        groups.setdefault(key, {}).setdefault(row["method"], []).append(row)
    rng = np.random.default_rng(4341991)
    result = {}
    for key, methods in groups.items():
        result[key] = {}
        for subset in ("all", "spread", "clustered"):
            entries, scores = {}, {}
            for name, collection in methods.items():
                selected = [r for r in collection if subset == "all" or r["layout"] == subset]
                position = np.array([r["position_m"] for r in selected])
                scores[name] = position
                success = int(np.sum(position <= SUCCESS_M))
                finite = bool(np.all(np.isfinite(position)))
                entries[name] = dict(
                    n=len(position), invalid=int(np.sum(~np.isfinite(position))), success_10cm=success,
                    success_10cm_wilson_95=wilson(success, len(position)),
                    position_p50_p90_m=np.quantile(position, [.50, .90]).tolist() if finite else None,
                    range_p50_p90_m=np.quantile([r["range_m"] for r in selected], [.50, .90]).tolist() if finite else None,
                    angle_p50_p90_deg=np.quantile([r["angle_deg"] for r in selected], [.50, .90]).tolist() if finite else None,
                    position_rmse_m=float(np.sqrt(np.mean(position**2))) if finite else None,
                    weak_gain_median=float(np.median([r["weak_gain"] for r in selected])) if selected[0]["weak_gain"] is not None else None,
                )
            comparisons = {}
            for challenger in ("cubic", "cartesian"):
                comparisons[f"{challenger}_vs"] = {name: dict(
                    success_10cm_change=paired_change(old <= SUCCESS_M, scores[challenger] <= SUCCESS_M, rng),
                    p90_reduction=paired_p90(old, scores[challenger], rng),
                ) for name, old in scores.items() if name != challenger}
            result[key][subset] = dict(methods=entries, **comparisons)
    return result


def verify():
    truth = uv_from_range(np.array([-.3, .55]), np.array([1.7, 2.2]), APERTURE)
    angle = np.exp(1j * .8)
    np.testing.assert_allclose(coadd(np.array([1, -1j]), np.array([1, -1j]) * angle, 80, 20), [1, -1j])
    np.testing.assert_allclose(physical_error(truth, truth), 0)
    expected, jac = spreading_prediction(Z, truth)
    step = 1e-7 * np.eye(truth.size)
    finite = np.stack([(spreading_prediction(Z, (truth.ravel() + delta).reshape(truth.shape))[0]
                        - spreading_prediction(Z, (truth.ravel() - delta).reshape(truth.shape))[0]) / 2e-7
                       for delta in step], axis=-1)
    np.testing.assert_allclose(jac.reshape(*expected.shape, 4), finite, atol=2e-9)
    def xy(points):
        return range_from_uv(points, APERTURE)[:, None] * np.column_stack(
            (points[:, 0], np.sqrt(1 - points[:, 0]**2)))

    delta = 1e-7 * np.array([[1, 0], [0, EPSILON]])
    approx = np.stack([(xy(truth + direction) - xy(truth - direction)) / 2e-7 for direction in delta], axis=-1)
    np.testing.assert_allclose(cartesian_jacobian(truth), approx, atol=2e-8)
    rng = np.random.default_rng(7)
    _, case_u, case_r = draw_scene(rng, 1)
    case = draw_case(rng, case_u, case_r)
    data = observations(case, 0, 0)
    measured = center_rows(distances_to_contrasts(np.log(np.abs(data[:, :2]))))
    np.testing.assert_allclose(measured, spreading_prediction(Z, case[0][:2])[0], atol=1e-12)
    np.testing.assert_allclose(np.mean(np.abs(observations(case, 1, .2))**2, axis=0), 1, atol=1e-12)
    np.testing.assert_allclose(fit_slots(data[:, :2], np.ones(2), spreading=True), case[0][:2], atol=1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=480)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=RESULTS / "localization_budget")
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    verify()
    if args.checks_only:
        return
    if args.trials < 4 or args.trials % 4 or args.jobs < 1:
        parser.error("trials must be a positive multiple of four and jobs must be positive")
    chunk = min(24, args.trials // 4)
    inputs = [(args.trials, args.seed, start, start + chunk) for start in range(0, args.trials, chunk)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = [row for batch in pool.map(simulate_chunk, inputs) for row in batch]
    report = dict(seed=args.seed, scenes=args.trials, total_received_pilot_snr_db=SNR_DB,
                  success_threshold_m=SUCCESS_M, main_share=EQUAL_SHARE,
                  common_search_zone_r_m=RANGE_BOUNDS,
                  layout_description="50% angularly separated and 50% close-angle first pair; half of each 40% farther",
                  pairing="same scene, receiver phases and first two raw pilots within each impairment and share",
                  candidate_rule="coarse u/log-range errors with standard deviations .035/.12 used only for scheduling",
                  approximations="unit average link energy after 1/d and nuisance gains; FIM ratio uses phase-only sensor-flat nominal model",
                  conditions=summarize(rows))
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
