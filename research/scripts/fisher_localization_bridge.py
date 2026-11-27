"""Compare profiled Fisher predictions, local GLS, and practical localization."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from comparison_stats import paired_change, wilson
from nearfield import center_rows, estimate_geometry, fisher_common, range_from_uv
from nearfield import reference_contrasts, relative_prediction, uv_from_range
from oracle_diagnostic import U_MAX, V_BOUNDS, estimate_with_oracle, true_winding
from run_experiments import APERTURE, RESULTS, WAVELENGTH, raw_observation


TRACKS = {
    "reference": ((-0.4, 0.4, 0.6), (1.0, 1.4, 1.0)),
    "winding_stress": ((-0.70, 0.69, 0.78), (1.0, 1.30, 1.05)),
}
RANGES = (1.6, 2.4, 3.2)
TOTAL_DB = (20, 33, 70)
ELEMENTS = 129
K_D = 2 * np.pi * APERTURE / WAVELENGTH


def fit_known_winding(pilot, unwrapped, x, snr):
    """Grant winding information while retaining data-derived multistart seeds."""
    count = pilot.shape[1]
    whiten = reference_contrasts(snr)
    target = center_rows(unwrapped) @ whiten.T
    basis = np.polynomial.polynomial.polyvander(x / APERTURE, 5)
    coefficients = np.linalg.lstsq(basis, unwrapped, rcond=None)[0]
    relative_u = np.r_[0.0, coefficients[1] / K_D]
    relative_v = np.r_[0.0, -coefficients[2] / K_D]
    lower = np.tile([-U_MAX, V_BOUNDS[0]], count)
    upper = np.tile([U_MAX, V_BOUNDS[1]], count)
    observed = pilot[:, 1:] * pilot[:, :1].conj()
    unit = np.exp(1j * np.angle(observed))

    def residual(parameters):
        prediction, _ = relative_prediction(x, WAVELENGTH, parameters.reshape(count, 2))
        return (prediction @ whiten.T - target).ravel()

    def derivative(parameters):
        _, jacobian = relative_prediction(x, WAVELENGTH, parameters.reshape(count, 2))
        return np.einsum("ij,mjkb->mikb", whiten, jacobian).reshape(-1, 2 * count)

    def starts(offsets, limits):
        lo = limits[0] - min(offsets)
        hi = limits[1] - max(offsets)
        return np.linspace(lo, hi, 5)[1:-1] if lo <= hi else [(lo + hi) / 2]

    best = None
    for u0, v0 in product(starts(relative_u, (-U_MAX, U_MAX)), starts(relative_v, V_BOUNDS)):
        guess = np.column_stack((u0 + relative_u, v0 + relative_v)).ravel()
        guess = np.clip(guess, lower + 1e-8, upper - 1e-8)
        result = least_squares(
            residual, guess, jac=derivative, bounds=(lower, upper), max_nfev=70, ftol=1e-8,
        )
        estimate = result.x.reshape(count, 2)
        fitted, _ = relative_prediction(x, WAVELENGTH, estimate)
        agreement = np.abs(np.mean(unit * np.exp(-1j * fitted), axis=0))
        score = np.average(1 - agreement, weights=snr[1:])
        if best is None or score < best[0]:
            best = score, estimate
    return best[1]


def winding_disagreement(pilot, estimate, true_unwrapped, x):
    """Compare geometry-inferred winding representatives up to a constant per contrast."""
    if not np.all(np.isfinite(estimate)):
        return None
    prediction, _ = relative_prediction(x, WAVELENGTH, estimate)
    wrapped = np.angle(pilot[:, 1:] * pilot[:, :1].conj())
    offset = np.angle(np.mean(np.exp(1j * (wrapped - prediction)), axis=0))
    inferred = wrapped + 2 * np.pi * np.rint((prediction + offset - wrapped) / (2 * np.pi))
    difference = np.rint((inferred - true_unwrapped) / (2 * np.pi)).astype(int)
    return bool(np.any(difference != difference[:1]))


def direction_and_coordinate_sd(jacobian, direction=None):
    singular_values, vectors = np.linalg.svd(jacobian, full_matrices=False)[1:]
    weak = vectors[-1]
    weak = weak if weak[0] >= 0 else -weak
    sd = None if direction is None else np.linalg.norm((vectors @ direction) / singular_values)
    return weak, 1 / singular_values[-1], sd


def location_errors(estimate, truth, ranges, epsilon):
    if not np.all(np.isfinite(estimate)):
        return None
    user_u = estimate[:2, 0]
    true_u = truth[:2, 0]
    fitted_ranges = range_from_uv(estimate[:2], APERTURE)
    angle = np.rad2deg(np.arcsin(user_u) - np.arcsin(true_u))
    relative_range = fitted_ranges / ranges[:2] - 1
    fitted_xy = fitted_ranges * np.stack([user_u, np.sqrt(1 - user_u**2)])
    true_xy = ranges[:2] * np.stack([true_u, np.sqrt(1 - true_u**2)])
    cartesian = np.linalg.norm(fitted_xy - true_xy, axis=0)
    common = (estimate[0] - truth[0]) / [1.0, epsilon]
    return common, np.max(np.abs(angle)), np.max(np.abs(relative_range)), np.max(cartesian)


def summarize_errors(data, linear, own_weak, pair_weak, own_sd, pair_sd, rng):
    valid = np.array([row is not None for row in data])
    success = np.array([row is not None and row[1] <= 10 and row[2] <= .5 for row in data])
    common = np.stack([row[0] for row in data if row is not None])
    physical = np.array([row[1:] for row in data if row is not None])
    own_z = (common @ own_weak) / own_sd
    pair_z = (common @ pair_weak) / pair_sd
    scores = (linear[valid] @ own_weak) / own_sd
    draws = rng.integers(0, len(common), (2000, len(common)))
    quantiles = np.quantile(physical, (0.5, 0.9, 0.95), axis=0).T
    return {
        "valid_estimates": int(valid.sum()),
        "successes": int(success.sum()),
        "success_wilson_95": wilson(int(success.sum()), len(data)),
        "own_weak_error_over_crb_sd_rmse": float(np.sqrt(np.mean(own_z**2))),
        "own_weak_error_over_crb_sd_rmse_bootstrap_95": np.quantile(
            np.sqrt(np.mean(own_z[draws] ** 2, axis=1)), [0.025, 0.975]
        ).tolist(),
        "own_weak_error_over_crb_sd_bias": float(own_z.mean()),
        "own_weak_error_over_crb_sd_std": float(np.std(own_z, ddof=1)),
        "own_weak_empirical_sd": float(np.std(common @ own_weak, ddof=1)),
        "own_weak_abs_z_q50_q90_q95": np.quantile(np.abs(own_z), [0.5, 0.9, 0.95]).tolist(),
        "own_weak_abs_z_le_1_96": float(np.mean(np.abs(own_z) <= 1.96)),
        "own_weak_error_minus_linear_score_over_crb_sd_rmse": float(
            np.sqrt(np.mean((own_z - scores) ** 2))
        ),
        "common_pair_direction_rmse": float(np.sqrt(np.mean((common @ pair_weak) ** 2))),
        "common_pair_direction_rmse_over_its_crb_sd": float(np.sqrt(np.mean(pair_z**2))),
        **dict(zip(("max_angle_deg", "max_relative_range", "max_cartesian_m"), quantiles.tolist())),
    }, success


def prepare_information(x, uv, total_snr, epsilon):
    pair_jacobian = fisher_common(x, WAVELENGTH, uv[:2], [total_snr / 2] * 2, epsilon)
    pair_weak = direction_and_coordinate_sd(pair_jacobian)[0]
    forecasts = {}
    for count in (2, 3):
        snr = np.full(count, total_snr / count)
        jacobian = fisher_common(x, WAVELENGTH, uv[:count], snr, epsilon)
        forecasts[count] = (
            snr, reference_contrasts(snr), np.linalg.pinv(jacobian),
            *direction_and_coordinate_sd(jacobian, pair_weak),
        )
    return pair_weak, forecasts


def simulate(arguments):
    track, reference_range, db, trials, seed = arguments
    print(f"{track}: R={reference_range:g} m, {db} dB", flush=True)
    rng = np.random.default_rng(seed)
    x = np.linspace(-APERTURE / 2, APERTURE / 2, ELEMENTS)
    u, range_ratios = TRACKS[track]
    ranges = np.asarray(range_ratios) * reference_range
    epsilon = APERTURE / reference_range
    uv = uv_from_range(u, ranges, APERTURE)
    total_snr = 10 ** (db / 10)
    pair_weak, forecasts = prepare_information(x, uv, total_snr, epsilon)
    observed_methods = ["practical", "truth_seeded_known_winding"]
    if db == min(TOTAL_DB):
        observed_methods.append("blind_starts_known_winding")
    records = {
        count: {
            "errors": {method: [] for method in observed_methods},
            "linear": [], "winding": [], "noise_energy": [],
        }
        for count in (2, 3)
    }
    true_predictions = {
        count: relative_prediction(x, WAVELENGTH, uv[:count])[0] for count in (2, 3)
    }
    for _ in range(trials):
        clean_all, standard_noise = raw_observation(rng, x, uv)
        for count in (2, 3):
            snr, whiten, pseudoinverse, *_ = forecasts[count]
            clean = clean_all[:, :count]
            pilot = clean + standard_noise[:, :count] / np.sqrt(snr)
            unwrapped = true_winding(pilot, clean, true_predictions[count])
            practical = estimate_geometry(pilot, x, WAVELENGTH, snr)
            seeded = estimate_with_oracle(pilot, clean, x, uv[:count], snr)
            estimates = {"practical": practical, "truth_seeded_known_winding": seeded}
            if "blind_starts_known_winding" in observed_methods:
                estimates["blind_starts_known_winding"] = fit_known_winding(pilot, unwrapped, x, snr)
            record = records[count]
            for method, estimate in estimates.items():
                record["errors"][method].append(location_errors(estimate, uv, ranges, epsilon))
            record["winding"].append(winding_disagreement(pilot, practical, unwrapped, x))
            noise = pilot - clean
            record["noise_energy"].append(np.sum(np.abs(noise) ** 2, axis=0))
            tangent_noise = np.imag(noise * clean.conj())
            contrasts = center_rows(tangent_noise[:, 1:] - tangent_noise[:, :1]) @ whiten.T
            record["linear"].append(pseudoinverse @ contrasts.ravel())

    results, successes = {}, {}
    for count in (2, 3):
        _, _, _, weak, weak_sd, pair_sd = forecasts[count]
        record = records[count]
        linear = np.stack(record["linear"])
        projected = linear @ weak / weak_sd
        realized = (ELEMENTS * trials / np.sum(record["noise_energy"], axis=0)).sum()
        methods = {}
        for method, data in record["errors"].items():
            methods[method], successes[count, method] = summarize_errors(
                data, linear, weak, pair_weak, weak_sd, pair_sd, rng
            )
        mismatched = np.array([status is True for status in record["winding"]])
        practical_success = successes[count, "practical"]
        seeded_success = successes[count, "truth_seeded_known_winding"]
        seed_gain = seeded_success & ~practical_success
        interventions = {
            "truth_seeded_over_practical": paired_change(practical_success, seeded_success, rng),
            "practical_winding_disagreement_count": int(mismatched.sum()),
            "practical_winding_unavailable_count": sum(status is None for status in record["winding"]),
            "practical_failures_with_winding_disagreement": int(np.sum(mismatched & ~practical_success)),
            "truth_seeded_only_success_with_practical_winding_disagreement": int(np.sum(seed_gain & mismatched)),
        }
        if "blind_starts_known_winding" in observed_methods:
            known_success = successes[count, "blind_starts_known_winding"]
            interventions["known_winding_over_practical"] = paired_change(
                practical_success, known_success, rng
            )
            interventions["known_winding_and_seed_over_known_winding"] = paired_change(
                known_success, seeded_success, rng
            )
        results[str(count)] = {
            "realized_summed_snr_db": float(10 * np.log10(realized)),
            "own_weak_direction_u_w": weak.tolist(),
            "own_weak_crb_sd": float(weak_sd),
            "pair_direction_crb_sd": float(pair_sd),
            "linear_score_control_own_weak_z_rmse": float(np.sqrt(np.mean(projected**2))),
            "methods": methods, "interventions": interventions,
        }
    expected_ratio = results["3"]["pair_direction_crb_sd"] / results["2"]["pair_direction_crb_sd"]
    reductions = {
        method: {
            "three_over_two_common_pair_direction_rmse": (
                results["3"]["methods"][method]["common_pair_direction_rmse"]
                / results["2"]["methods"][method]["common_pair_direction_rmse"]
            ),
            "three_over_two_success_change": paired_change(successes[2, method], successes[3, method], rng),
        }
        for method in observed_methods
    }
    return {
        "track": track, "reference_range_m": reference_range, "epsilon": epsilon,
        "total_snr_db": db, "seed": seed, "pair_weak_direction_u_w": pair_weak.tolist(),
        "predicted_three_over_two_pair_direction_crb_sd": expected_ratio,
        "realized_three_over_two": reductions, "pilot_counts": results,
    }


def endpoints(cases):
    output = {}
    for track in TRACKS:
        end = [
            next(case for case in cases if case["track"] == track and case["total_snr_db"] == max(TOTAL_DB)
                 and case["reference_range_m"] == distance)
            for distance in (RANGES[0], RANGES[-1])
        ]
        denominator = np.log(RANGES[-1] / RANGES[0])
        output[track] = {}
        for count in ("2", "3"):
            near, far = [case["pilot_counts"][count] for case in end]
            slopes = {"exact_profiled_crb_sd": float(np.log(far["own_weak_crb_sd"] / near["own_weak_crb_sd"])
                                                    / denominator)}
            for method in ("practical", "truth_seeded_known_winding"):
                slopes[method] = float(np.log(far["methods"][method]["own_weak_empirical_sd"]
                                              / near["methods"][method]["own_weak_empirical_sd"]) / denominator)
            output[track][count] = slopes
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--trials", type=int, default=160)
    parser.add_argument("--output", type=Path, default=RESULTS / "fisher_localization_bridge.json")
    args = parser.parse_args()
    if args.trials < 2 or args.jobs < 1:
        parser.error("require at least two trials and one worker")
    cells = list(product(TRACKS, RANGES, TOTAL_DB))
    inputs = [(*cell, args.trials, 60273 + 19 * index) for index, cell in enumerate(cells)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        cases = list(pool.map(simulate, inputs))
    output = {
        "paired_trials_per_cell": args.trials,
        "geometry_tracks": TRACKS, "range_scales_m": RANGES, "summed_received_snr_db": TOTAL_DB,
        "elements": ELEMENTS, "aperture_m": APERTURE, "wavelength_m": WAVELENGTH,
        "methods": {
            "practical": "No true geometry or phases available to wrap/branch enumeration and nine-start GLS.",
            "blind_starts_known_winding": "Truth supplies only per-link integer windings; same data-derived starting grid.",
            "truth_seeded_known_winding": "Truth supplies winding and initial geometry for one exact GLS fit.",
            "linear_score_control": "Oracle uses true clean phases and tangent model to project raw AWGN; diagnostic only.",
        },
        "error_scope": (
            "CRB predictions refer to the common coordinate of the exact complex phase-only model in (u,w). "
            "Physical errors score the first two users. Physical quantiles are 50%, 90%, 95% among finite fits. "
            "Winding disagreement is inferred from returned geometry and circular offsets, not an internal solver trace."
        ),
        "near_to_far_empirical_sd_exponents_at_high_snr": endpoints(cases),
        "cases": cases,
    }
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
