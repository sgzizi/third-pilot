"""Sweep independent and block-correlated slot phase variation in target transfer."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from time import perf_counter

import numpy as np

from localization_budget import EPSILON, RANGE_BOUNDS, choose_candidates, draw_scene
from nearfield import fisher_common, uv_from_range
from target_transfer import (
    BOOTSTRAPS, CALIBRATION_SNR_DB, METRICS, ORACLE_METHOD, SPREADING_REPEAT_METHODS,
    SUCCESS_M, TARGET_R_RANGE, TARGET_SNR_DB, TARGET_U_RANGE, THIRD_METHOD,
    assess_target, fit_receiver_chains, initialize_target_search, json_values,
    observation_fields, paired_interval, summarize, verify,
)
from validation_suite import APERTURE, RESULTS, WAVELENGTH, X


SEED = 6027613
LEVELS = (0, .25, .5, 1, 2, 3)
ENGINEERING_LEVELS = (0, .5, 1, 2, 5)
GROUP_LENGTH = 16
GROUP_VARIANCE = .35
STRUCTURES = ("iid", "grouped")
OUTPUT = RESULTS / "target_drift_sensitivity"
ENGINEERING_OUTPUT = RESULTS / "target_drift_engineering"


def condition_label(structure, degree):
    return "clean" if not degree else f"{structure}|{degree:g}"


def phase_draws(rng, shape):
    sensors, slots = shape
    independent = rng.standard_normal(shape)
    groups = rng.standard_normal(((sensors + GROUP_LENGTH - 1) // GROUP_LENGTH, slots))
    shared = np.repeat(groups, GROUP_LENGTH, axis=0)[:sensors]
    grouped = np.sqrt(1 - GROUP_VARIANCE) * independent + np.sqrt(GROUP_VARIANCE) * shared
    return {"iid": independent, "grouped": grouped}


def sweep_chunk(task):
    seed, first, last, engineering = task
    levels = ENGINEERING_LEVELS if engineering else LEVELS
    target_noise_scale = 10 ** (-TARGET_SNR_DB / 20)
    rows = []
    for index in range(first, last):
        seeds = np.random.SeedSequence([seed, index]).spawn(4)
        geometry_rng, target_rng, fields_rng, phase_rng = map(np.random.default_rng, seeds)
        layout, pilot_u, pilot_r = draw_scene(geometry_rng, index)
        chosen = choose_candidates(geometry_rng, pilot_u, pilot_r)["cubic"]
        target_u = target_rng.uniform(*TARGET_U_RANGE)
        target_r = target_rng.uniform(*TARGET_R_RANGE)
        truth, chain, clean, noise, _ = observation_fields(fields_rng, np.r_[pilot_u, target_u], np.r_[pilot_r, target_r])
        variation = phase_draws(phase_rng, clean.shape)
        conditions = [("clean", 0, clean)]
        for degrees in levels[1:]:
            for structure, drift in variation.items():
                channels = clean * np.exp(1j * np.deg2rad(degrees) * drift)
                conditions.append((structure, degrees, channels))
        for structure, degrees, channels in conditions:
            fits = fit_receiver_chains(
                channels[:, :-1], noise[:, :-1], chosen,
                include_spreading_repeats=engineering,
            )
            spreading_fits = {method: fits.pop(method) for method in SPREADING_REPEAT_METHODS if method in fits}
            fits[ORACLE_METHOD] = chain
            target = channels[:, -1] + target_noise_scale * noise[:, -1]
            estimates = assess_target(target, fits, chain, truth[-1])
            # Keep the original matched-search batch for the established controls.
            estimates.update(assess_target(target, spreading_fits, chain, truth[-1]))
            for method, errors in estimates.items():
                rows.append(dict(
                    trial=index, condition=condition_label(structure, degrees), phase_structure=structure,
                    phase_rms_deg=degrees, method=method, calibration_layout=layout,
                    **dict(zip(METRICS, errors)),
                ))
    print(f"Drift sensitivity scenes {first}–{last}", flush=True)
    return rows


def reference_differences(rows, trials, levels, engineering):
    """Pair Euclidean P90 contrasts across levels and correlation structures."""
    observed = {}
    for row in rows:
        key = (row["condition"], row["method"])
        if key not in observed:
            observed[key] = np.full(trials, np.nan)
        observed[key][row["trial"]] = row["position_m"]
    if any(np.isnan(values).any() for values in observed.values()):
        raise ValueError("Incomplete ordered scene pairing")
    rng = np.random.default_rng(484781)
    selections = rng.integers(0, trials, size=(BOOTSTRAPS, trials))
    draws = {key: np.quantile(values[selections], .90, axis=1, method="inverted_cdf")
             for key, values in observed.items()}
    estimates = {key: np.quantile(values, .90, method="inverted_cdf") for key, values in observed.items()}

    def difference(left, right):
        with np.errstate(invalid="ignore"):
            point = estimates[left] - estimates[right]
            bootstrap = draws[left] - draws[right]
        return {"p90_difference_m": json_values([point])[0], "paired_bootstrap_95_m": paired_interval(bootstrap)}

    contrast_methods = (THIRD_METHOD, "repeat_1", "repeat_2", ORACLE_METHOD)
    if engineering:
        contrast_methods += SPREADING_REPEAT_METHODS
    result = {
        "grouped_minus_iid_by_rms": {
            f"{degrees:g}": {method: difference((condition_label("grouped", degrees), method),
                                                  (condition_label("iid", degrees), method))
                             for method in contrast_methods}
            for degrees in levels[1:]
        },
        "condition_minus_clean_p90_by_method": {
            condition_label(structure, degrees): {
                method: difference((condition_label(structure, degrees), method), ("clean", method))
                for method in contrast_methods
            } for structure in STRUCTURES for degrees in levels[1:]
        },
    }
    if engineering:
        comparisons = {}
        conditions = dict.fromkeys(row["condition"] for row in rows)
        for condition in conditions:
            best = min(SPREADING_REPEAT_METHODS, key=lambda method: estimates[condition, method])
            observed_best = estimates[condition, best]
            bootstrap_best = np.minimum.reduce([draws[condition, method] for method in SPREADING_REPEAT_METHODS])
            with np.errstate(invalid="ignore"):
                gain = observed_best - estimates[condition, THIRD_METHOD]
                bootstrap_gain = bootstrap_best - draws[condition, THIRD_METHOD]
            comparisons[condition] = {
                "observed_method": best,
                "p90_m": json_values([observed_best])[0],
                "p90_bootstrap_95_m": paired_interval(bootstrap_best),
                "p90_reduction_m": json_values([gain])[0],
                "p90_reduction_bootstrap_95_m": paired_interval(bootstrap_gain),
            }
        result["best_amplitude_repeat_by_condition"] = comparisons
        result["distinct_minus_known_static_by_condition"] = {
            condition: difference((condition, THIRD_METHOD), (condition, ORACLE_METHOD))
            for condition in conditions
        }
    return result


def weak_mode_summary(seed, trials):
    """Measure nominal variance amplification in each exact calibration weak mode."""
    factor = []
    for index in range(trials):
        calibration_seed = np.random.SeedSequence([seed, index]).spawn(4)[0]
        rng = np.random.default_rng(calibration_seed)
        _, pilot_u, pilot_r = draw_scene(rng, index)
        chosen = choose_candidates(rng, pilot_u, pilot_r)["cubic"]
        members = [0, 1, chosen]
        geometry = uv_from_range(pilot_u[members], pilot_r[members], APERTURE)
        efficient = fisher_common(X, WAVELENGTH, geometry, np.ones(3), EPSILON)
        left, _, _ = np.linalg.svd(efficient, full_matrices=False)
        mode = left[:, -1].reshape(len(X), 2)
        block_sum = np.add.reduceat(mode, np.arange(0, len(X), GROUP_LENGTH), axis=0)
        factor.append(1 - GROUP_VARIANCE + GROUP_VARIANCE * np.sum(block_sum**2))
    per_link_snr = 10 ** (CALIBRATION_SNR_DB / 10) / 3
    iid_thermal_degrees = np.rad2deg(1 / np.sqrt(2 * per_link_snr))
    return {
        "normalized_coordinate_epsilon": EPSILON,
        "variance_ratio_grouped_over_iid_p10_p50_p90": np.percentile(factor, [10, 50, 90]).tolist(),
        "nominal_iid_thermal_parity_rms_deg": float(iid_thermal_degrees),
        "nominal_grouped_thermal_parity_rms_deg_p10_p50_p90": np.percentile(
            iid_thermal_degrees / np.sqrt(factor), [10, 50, 90],
        ).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=384)
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--engineering", action="store_true",
                        help="use 0, 0.5, 1, 2, and 5 degrees RMS with amplitude-aided repeats")
    parser.add_argument("--output", type=type(RESULTS))
    args = parser.parse_args()
    if args.trials < 4 or args.trials % 4 or args.jobs < 1:
        parser.error("trials must be a positive multiple of four and jobs must be positive")
    started = perf_counter()
    verify()
    levels = ENGINEERING_LEVELS if args.engineering else LEVELS
    output = args.output or (ENGINEERING_OUTPUT if args.engineering else OUTPUT)
    width = 8
    jobs = [(args.seed, first, min(first + width, args.trials), args.engineering)
            for first in range(0, args.trials, width)]
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize_target_search) as pool:
        rows = [row for batch in pool.map(sweep_chunk, jobs) for row in batch]
    pilot_slots = {"two_pilots": [1 / 2] * 2, THIRD_METHOD: [1 / 3] * 3,
                   "repeat_1": [1 / 3] * 3, "repeat_2": [1 / 3] * 3}
    if args.engineering:
        pilot_slots.update({method: [1 / 3] * 3 for method in SPREADING_REPEAT_METHODS})
    report = {
        "scenes": args.trials, "seed": args.seed, "phase_rms_levels_deg": levels,
        "calibration_total_received_snr_db": CALIBRATION_SNR_DB, "target_received_snr_db": TARGET_SNR_DB,
        "shared_known_r_search_m": RANGE_BOUNDS, "target_u_uniform": TARGET_U_RANGE,
        "target_r_uniform_m": TARGET_R_RANGE, "success_m": SUCCESS_M,
        "pilot_slots": pilot_slots,
        "phase_structure": {"iid": "Independent across receiver chains and pilot/target slots.",
                            "grouped": {"group_length": GROUP_LENGTH, "within_group_shared_variance": GROUP_VARIANCE,
                                        "across_slots": "Independent"}},
        "pairing": "Independent scene draws with calibration, target and noise paired across methods and regimes. The iid Gaussian field is reused inside the grouped construction, and the field is scaled without resampling to produce successive RMS levels.",
        "operation": "Perturb all physical pilot-and-target slots at the same nominal RMS. Target pilot is excluded from calibration and used only for downstream localization. Calibrated reference is given the exact static receiver phase but not its slot-specific perturbation.",
        "uncertainty": "Pointwise percentile intervals from paired scene resampling. Cross-condition contrasts preserve scene pairing; no multiple-testing adjustment.",
        "bootstrap_replicates_quantile": BOOTSTRAPS,
        "conditions": summarize(rows),
        "cross_condition_p90_differences": reference_differences(rows, args.trials, levels, args.engineering),
        "weak_mode_local_variance": weak_mode_summary(args.seed, args.trials),
        "runtime_s": perf_counter() - started,
    }
    if args.engineering:
        report["amplitude_repeat_comparison"] = (
            "Both repeats add known 1/d log-magnitude contrasts in the calibration geometry fit. "
            "The better repeat has the smaller method-level P90. The paired interval recomputes "
            "the minimum in every scene-bootstrap replicate before subtracting distinct-third P90."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
