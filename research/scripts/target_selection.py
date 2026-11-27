"""Compare third-pilot selection rules on unseen targets under matched budgets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

from localization_budget import (
    EPSILON, candidate_geometry, cartesian_jacobian, coadd, draw_scene, fit_slots,
    predicted_position_risk,
)
from nearfield import center_rows, normalized_distance, reference_contrasts, relative_prediction, uv_from_range
from target_transfer import (
    BOOTSTRAPS, CALIBRATION_SNR_DB, METRICS, TARGET_R_RANGE, TARGET_SNR_DB, TARGET_U_RANGE,
    assess_target, chain_estimate, initialize_target_search, observation_fields, paired_interval,
)
from transfer_scaling import tangent_covariance
from validation_suite import APERTURE, K_D, RESULTS, WAVELENGTH, X, Z


SEED = 34096721
TOTAL = 10 ** (CALIBRATION_SNR_DB / 10)
TARGET_POWER = 10 ** (TARGET_SNR_DB / 10)
EQUAL_POWERS = np.full(3, TOTAL / 3)
CALIBRATION_WHITENER = reference_contrasts(EQUAL_POWERS)
REPEAT_SHARES = {
    "equal_repeat_1": (0, [1 / 3, 1 / 3, 1 / 3]),
    "equal_repeat_2": (1, [1 / 3, 1 / 3, 1 / 3]),
    "balanced_repeat_1": (0, [.25, .50, .25]),
    "balanced_repeat_2": (1, [.50, .25, .25]),
}
SELECTORS = ("cubic", "angular", "first_pair_crb", "target_transfer_risk")
OUTPUT = RESULTS / "target_selection"


def centered_gradient(geometry):
    """Exact centered phase derivatives in scaled (u, w) coordinates."""
    _, gradient = normalized_distance(Z, geometry)
    gradient[..., 1] *= EPSILON
    return -K_D * center_rows(gradient)


def prior_projection():
    """Precompute equal-prior target inverse maps on a 5-by-5 quadrature grid."""
    nodes, weights = np.polynomial.legendre.leggauss(5)

    def scale(bounds):
        lo, hi = bounds
        return (lo + hi) / 2 + nodes * (hi - lo) / 2

    u, r = np.meshgrid(scale(TARGET_U_RANGE), scale(TARGET_R_RANGE), indexing="ij")
    geometry = uv_from_range(u.ravel(), r.ravel(), APERTURE)
    weights = np.outer(weights, weights).ravel() / 4
    target_inverse = np.linalg.pinv(np.moveaxis(centered_gradient(geometry), 1, 0))
    maps = cartesian_jacobian(geometry) @ target_inverse
    return geometry, maps, weights


PRIOR_GEOMETRY, PRIOR_MAPS, PRIOR_WEIGHTS = prior_projection()


def predicted_target_risk(calibrators):
    """Prior-average trace of the two-stage local Cartesian target covariance."""
    _, jac = relative_prediction(X, WAVELENGTH, calibrators)
    jac[..., 1] *= EPSILON
    whitened = np.einsum("ij,mjkb->mikb", CALIBRATION_WHITENER, jac).reshape(-1, 6)
    _, values, right = np.linalg.svd(whitened, full_matrices=False)
    if values[-1] <= 1e-12 * values[0]:
        return float("inf")
    # Equal pilot powers give equal depropagation weights. Contrasts and the
    # phase-noise mean are independent, so their covariance traces add.
    mean_gradient = (centered_gradient(calibrators) / 3).reshape(len(Z), 6)
    calibration_root = PRIOR_MAPS @ mean_gradient @ (right.T / values)
    mean_and_target_noise = 1 / (2 * TOTAL) + 1 / (2 * TARGET_POWER)
    trace = (np.sum(calibration_root**2, axis=(1, 2))
             + mean_and_target_noise * np.sum(PRIOR_MAPS**2, axis=(1, 2)))
    return float(PRIOR_WEIGHTS @ trace)


def distinct_chain(channel, noise, pick):
    slots = [0, 1, pick]
    pilots = channel[:, slots] + noise[:, slots] / np.sqrt(EQUAL_POWERS)
    return chain_estimate(pilots, fit_slots(pilots, EQUAL_POWERS), EQUAL_POWERS)


def repeated_chain(channel, noise, repeated, shares):
    slots = [0, 1, channel.shape[1] - 2 + repeated]
    powers = TOTAL * np.asarray(shares)
    pilots = channel[:, slots] + noise[:, slots] / np.sqrt(powers)
    combined = pilots[:, :2].copy()
    combined[:, repeated] = coadd(combined[:, repeated], pilots[:, 2], powers[repeated], powers[2])
    pooled_powers = powers[:2].copy()
    pooled_powers[repeated] += powers[2]
    fitted = fit_slots(combined, pooled_powers, spreading=True)
    return chain_estimate(pilots, fitted[[0, 1, repeated]], powers)


def run_chunk(task):
    seed, first, last = task
    rows = []
    for index in range(first, last):
        seeds = np.random.SeedSequence([seed, index]).spawn(3)
        geometry_rng, target_rng, signal_rng = map(np.random.default_rng, seeds)
        layout, u, r = draw_scene(geometry_rng, index)
        coarse, picks = candidate_geometry(geometry_rng, u, r)
        options = [coarse[[0, 1, candidate]] for candidate in range(2, len(coarse))]
        pair_risk = [predicted_position_risk(option, EQUAL_POWERS) for option in options]
        target_risk = [predicted_target_risk(option) for option in options]
        for method, risk in (("first_pair_crb", pair_risk), ("target_transfer_risk", target_risk)):
            picks[method] = 2 + int(np.argmin(risk)) if np.isfinite(risk).any() else picks["cubic"]

        # Selection is finished before any realized target or raw CSI is drawn.
        target_u = target_rng.uniform(*TARGET_U_RANGE)
        target_r = target_rng.uniform(*TARGET_R_RANGE)
        truth, chain, channels, noise, _ = observation_fields(signal_rng, np.r_[u, target_u], np.r_[r, target_r])
        calibration, calibration_noise = channels[:, :-1], noise[:, :-1]
        chosen = {pick: distinct_chain(calibration, calibration_noise, pick) for pick in set(picks.values())}
        fits = {method: chosen[picks[method]] for method in SELECTORS}
        for method, (repeated, shares) in REPEAT_SHARES.items():
            fits[method] = repeated_chain(calibration, calibration_noise, repeated, shares)
        observed = channels[:, -1] + noise[:, -1] / np.sqrt(TARGET_POWER)
        for method, errors in assess_target(observed, fits, chain, truth[-1]).items():
            candidate = picks.get(method)
            risk = target_risk[candidate - 2] if candidate is not None else None
            rows.append(dict(trial=index, layout=layout, method=method, candidate=candidate,
                             predicted_target_risk_m2=risk, **dict(zip(METRICS, errors))))
    print(f"Selection scenes {first}–{last}", flush=True)
    return rows


def summarize(rows, count):
    errors = {method: np.full(count, np.nan) for method in (*SELECTORS, *REPEAT_SHARES)}
    candidates = {method: np.full(count, -1) for method in SELECTORS}
    risks = {method: np.full(count, np.nan) for method in SELECTORS}
    for row in rows:
        method, trial = row["method"], row["trial"]
        errors[method][trial] = row["position_m"]
        if method in candidates:
            candidates[method][trial] = row["candidate"]
            risks[method][trial] = row["predicted_target_risk_m2"]
    if not all(np.isfinite(error).all() for error in errors.values()):
        raise ValueError("Missing or nonfinite paired localization results")
    draws = np.random.default_rng(261047).integers(count, size=(BOOTSTRAPS, count))
    points = {method: np.quantile(values, [.5, .9], method="inverted_cdf").tolist()
              for method, values in errors.items()}
    bootstrap = {method: np.quantile(values[draws], .9, axis=1, method="inverted_cdf")
                 for method, values in errors.items()}
    results = {
        method: {
            "p50_m": point[0], "p90_m": point[1], "p90_bootstrap_95_m": paired_interval(bootstrap[method]),
            "method_minus_cubic_p90_m": point[1] - points["cubic"][1],
            "method_minus_cubic_paired_95_m": paired_interval(bootstrap[method] - bootstrap["cubic"]),
        }
        for method, point in points.items()
    }
    for method in SELECTORS:
        results[method]["same_pick_as_cubic"] = int(np.sum(candidates[method] == candidates["cubic"]))
        median = np.median(risks[method])
        results[method]["median_predicted_target_risk_m2"] = float(median) if np.isfinite(median) else None
    for name, methods in (
        ("better_balanced_repeat", ("balanced_repeat_1", "balanced_repeat_2")),
        ("better_repeat", tuple(REPEAT_SHARES)),
    ):
        preferred = min(methods, key=lambda method: points[method][1])
        resampled_p90 = np.minimum.reduce([bootstrap[method] for method in methods])
        results[name] = {
            "method": preferred, "p90_m": points[preferred][1],
            "p90_bootstrap_95_m": paired_interval(resampled_p90),
            "method_minus_cubic_p90_m": points[preferred][1] - points["cubic"][1],
            "method_minus_cubic_paired_95_m": paired_interval(resampled_p90 - bootstrap["cubic"]),
            "method_minus_target_transfer_p90_m": points[preferred][1] - points["target_transfer_risk"][1],
            "method_minus_target_transfer_paired_95_m": paired_interval(resampled_p90 - bootstrap["target_transfer_risk"]),
        }
    return results


def verify():
    calibrators = uv_from_range(np.array([-.37, .25, .63]), np.array([1.7, 2.49, 2.1]), APERTURE)
    np.testing.assert_allclose(sum(PRIOR_WEIGHTS), 1)
    traces = []
    for target in PRIOR_GEOMETRY:
        covariance = tangent_covariance(calibrators, target, EQUAL_POWERS, TARGET_POWER, EPSILON)
        transform = cartesian_jacobian(target[None, :])[0]
        traces.append(np.trace(transform @ covariance @ transform.T))
    np.testing.assert_allclose(predicted_target_risk(calibrators), PRIOR_WEIGHTS @ traces, rtol=2e-10)
    assert np.isinf(predicted_target_risk(np.broadcast_to(calibrators[0], calibrators.shape)))
    for user, shares in REPEAT_SHARES.values():
        np.testing.assert_allclose(sum(shares), 1)
        if shares[2] == .25:
            np.testing.assert_allclose(shares[user] + shares[2], shares[1 - user])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=384)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    verify()
    if args.checks_only:
        return
    if args.trials < 4 or args.jobs < 1:
        parser.error("Use at least four trials and at least one worker.")
    tasks = [(args.seed, start, min(start + 8, args.trials)) for start in range(0, args.trials, 8)]
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize_target_search) as pool:
        rows = [row for group in pool.map(run_chunk, tasks) for row in group]
    result = {
        "scenes": args.trials,
        "seed": args.seed,
        "phase_drift_deg": 0,
        "calibration_sum_snr_db": CALIBRATION_SNR_DB,
        "target_snr_db": TARGET_SNR_DB,
        "target_population": {"u_uniform": TARGET_U_RANGE, "r_m_uniform": TARGET_R_RANGE},
        "target_transfer_risk": "Prior mean trace of local Cartesian covariance of the fixed-calibration "
                                "target estimator, evaluated at noisy coarse candidate positions. Uses a "
                                "5-by-5 Gauss–Legendre grid over the predetermined target population, "
                                "never the realized target position or its pilot.",
        "first_pair_crb": "Maximum of the first two users' local Cartesian CRB traces at nominal coarse geometry.",
        "candidate_inputs": "The four selectors share the same eight candidate slots and coarse pilot positions. "
                            "All fits use the same phase procedure without coarse starts. Any slot shared by "
                            "different methods shares its underlying noise draw, scaled by the allotted power.",
        "repeat_shares": {method: {"repeated_user": user + 1, "received_energy_fraction": shares}
                          for method, (user, shares) in REPEAT_SHARES.items()},
        "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_comparisons": "Percentile intervals of paired scene draws. In best-repeat summaries, "
                                 "take the minimum over the applicable methods in each draw.",
        "methods": summarize(rows, args.trials),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
