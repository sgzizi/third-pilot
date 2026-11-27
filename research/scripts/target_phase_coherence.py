"""Hold marginal phase RMS fixed while changing its correlation across pilots."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from time import perf_counter

import numpy as np

from localization_budget import choose_candidates, draw_scene
from target_drift_sensitivity import GROUP_LENGTH, GROUP_VARIANCE, phase_draws
from target_transfer import (
    BOOTSTRAPS, CALIBRATION_SNR_DB, METRICS, ORACLE_METHOD, SPREADING_REPEAT_METHODS,
    TARGET_R_RANGE, TARGET_SNR_DB, TARGET_U_RANGE, THIRD_METHOD, assess_target,
    fit_receiver_chains, initialize_target_search, observation_fields, paired_interval, summarize,
)
from validation_suite import RESULTS


SEED = 7611949
PHASE_RMS_DEG = 5.
COHERENCE = (0., .75, .96, 1.)
OUTPUT = RESULTS / "target_phase_coherence"


def run_chunk(task):
    seed, first, last = task
    rows = []
    for index in range(first, last):
        seeds = np.random.SeedSequence([seed, index]).spawn(4)
        geometry_rng, target_rng, fields_rng, phase_rng = map(np.random.default_rng, seeds)
        layout, pilot_u, pilot_r = draw_scene(geometry_rng, index)
        chosen = choose_candidates(geometry_rng, pilot_u, pilot_r)["cubic"]
        target_u = target_rng.uniform(*TARGET_U_RANGE)
        target_r = target_rng.uniform(*TARGET_R_RANGE)
        truth, chain, clean, noise, _ = observation_fields(
            fields_rng, np.r_[pilot_u, target_u], np.r_[pilot_r, target_r],
        )
        variation = phase_draws(phase_rng, (len(chain), clean.shape[1] + 1))["grouped"]
        block_phase = variation[:, [-1]]
        scale = np.deg2rad(PHASE_RMS_DEG)
        target = clean[:, -1] * np.exp(1j * scale * variation[:, -2])
        target += 10 ** (-TARGET_SNR_DB / 20) * noise[:, -1]
        for correlation in COHERENCE:
            phase = np.sqrt(correlation) * block_phase + np.sqrt(1 - correlation) * variation[:, :-2]
            channels = clean[:, :-1] * np.exp(1j * scale * phase)
            all_fits = fit_receiver_chains(channels, noise[:, :-1], chosen, include_spreading_repeats=True)
            fits = {method: all_fits[method] for method in (THIRD_METHOD, *SPREADING_REPEAT_METHODS)}
            fits[ORACLE_METHOD] = chain
            # The block reference is given the shared component, but no target-phase realization.
            fits["known_block_phase"] = chain * np.exp(1j * scale * np.sqrt(correlation) * block_phase[:, 0])
            for method, metrics in assess_target(target, fits, chain, truth[-1]).items():
                rows.append(dict(trial=index, condition=f"{correlation:g}", correlation=correlation,
                                 calibration_layout=layout, method=method, **dict(zip(METRICS, metrics))))
    print(f"Coherence scenes {first}–{last}", flush=True)
    return rows


def paired_contrasts(rows, trials):
    errors = {(coherence, method): np.full(trials, np.nan) for coherence in COHERENCE
              for method in (THIRD_METHOD, *SPREADING_REPEAT_METHODS)}
    for row in rows:
        key = row["correlation"], row["method"]
        if key in errors:
            errors[key][row["trial"]] = row["position_m"]
    if any(not np.isfinite(values).all() for values in errors.values()):
        raise ValueError("Missing or nonfinite localization result")
    picks = np.random.default_rng(305202).integers(trials, size=(BOOTSTRAPS, trials))
    point = {key: np.quantile(values, .9, method="inverted_cdf") for key, values in errors.items()}
    draws = {key: np.quantile(values[picks], .9, axis=1, method="inverted_cdf") for key, values in errors.items()}
    comparisons = {}
    for coherence in COHERENCE:
        third = coherence, THIRD_METHOD
        repeat_keys = [(coherence, method) for method in SPREADING_REPEAT_METHODS]
        repeat_p90 = min(point[key] for key in repeat_keys)
        repeat_draws = np.minimum.reduce([draws[key] for key in repeat_keys])
        uncoupled = 0., THIRD_METHOD
        comparisons[f"{coherence:g}"] = {
            "better_amplitude_repeat_p90_m": float(repeat_p90),
            "better_amplitude_repeat_p90_95_m": paired_interval(repeat_draws),
            "repeat_minus_third_m": float(repeat_p90 - point[third]),
            "repeat_minus_third_paired_95_m": paired_interval(repeat_draws - draws[third]),
            "independent_minus_current_third_m": float(point[uncoupled] - point[third]),
            "independent_minus_current_third_paired_95_m": paired_interval(draws[uncoupled] - draws[third]),
        }
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=384)
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=type(RESULTS), default=OUTPUT)
    args = parser.parse_args()
    if args.trials < 4 or args.trials % 4 or args.jobs < 1:
        parser.error("trials must be a positive multiple of four and jobs must be positive")
    started = perf_counter()
    width = 8
    tasks = [(args.seed, lo, min(lo + width, args.trials)) for lo in range(0, args.trials, width)]
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize_target_search) as pool:
        rows = [row for batch in pool.map(run_chunk, tasks) for row in batch]
    report = {
        "seed": args.seed, "scenes": args.trials, "phase_rms_deg": PHASE_RMS_DEG,
        "calibration_phase_correlation": COHERENCE, "calibration_sum_snr_db": CALIBRATION_SNR_DB,
        "target_snr_db": TARGET_SNR_DB, "group_length": GROUP_LENGTH, "group_variance": GROUP_VARIANCE,
        "phase_model": "Each calibration observation has an independent residual group field and a common "
                       "group field. Their variances add to 5 deg RMS squared. The target has an independent "
                       "group field, and the same target observation is used throughout.",
        "pilot_budget": "Three observations at equal received energies, including for both repeats. "
                        "Only the correlation of the calibration phase fluctuations changes.",
        "conditions": summarize(rows), "paired_contrasts": paired_contrasts(rows, args.trials),
        "runtime_s": perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
