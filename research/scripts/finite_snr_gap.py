"""Measure the finite-SNR gap to the Fisher ratio on the far reference layout."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fisher_localization_bridge import (
    ELEMENTS,
    TRACKS,
    fit_known_winding,
    location_errors,
    prepare_information,
    summarize_errors,
    winding_disagreement,
)
from nearfield import center_rows, estimate_geometry, relative_prediction, uv_from_range
from oracle_diagnostic import U_MAX, V_BOUNDS, estimate_with_oracle, true_winding
from run_experiments import APERTURE, RESULTS, WAVELENGTH, raw_observation


SNR_DB = (30, 33, 40, 50, 60, 70)
REFERENCE_RANGE = 3.2
SEED = 2611264
BOOTSTRAP_RESAMPLES = 5000
BOUND_ATOL = 1e-5
FIT_METHODS = ("practical", "blind_starts_known_winding", "truth_seeded_known_winding")


def paired_ratio(pair, triple, draws):
    pair_squares = np.square(pair)
    triple_squares = np.square(triple)
    pair_rmse = np.sqrt(pair_squares.mean())
    triple_rmse = np.sqrt(triple_squares.mean())
    boot_ratio = np.sqrt(triple_squares[draws].mean(axis=1) / pair_squares[draws].mean(axis=1))
    return {
        "two_rmse": float(pair_rmse),
        "three_rmse": float(triple_rmse),
        "ratio": float(triple_rmse / pair_rmse),
        "paired_interval_95": np.quantile(boot_ratio, [0.025, 0.975]).tolist(),
    }


def count_bound_hits(estimate):
    lower = np.array([-U_MAX, V_BOUNDS[0]])
    upper = np.array([U_MAX, V_BOUNDS[1]])
    near_u, near_v = np.any(
        (np.abs(estimate - lower) <= BOUND_ATOL) | (np.abs(estimate - upper) <= BOUND_ATOL),
        axis=0,
    )
    return bool(near_u), bool(near_v)


def simulate(condition):
    db, trials, seed = condition
    rng = np.random.default_rng(seed)
    rng_boot = np.random.default_rng(seed + 1)
    x = np.linspace(-APERTURE / 2, APERTURE / 2, ELEMENTS)
    u, range_ratios = TRACKS["reference"]
    ranges = REFERENCE_RANGE * np.asarray(range_ratios)
    epsilon = APERTURE / REFERENCE_RANGE
    truth = uv_from_range(u, ranges, APERTURE)
    pair_direction, forecasts = prepare_information(x, truth, 10 ** (db / 10), epsilon)
    predictions = {count: relative_prediction(x, WAVELENGTH, truth[:count])[0] for count in (2, 3)}
    errors = {count: {name: [] for name in FIT_METHODS} for count in (2, 3)}
    bound_hits = {count: {name: [] for name in FIT_METHODS} for count in (2, 3)}
    linear_errors = {count: [] for count in (2, 3)}
    practical_winding = {count: [] for count in (2, 3)}
    for _ in range(trials):
        clean, standard_noise = raw_observation(rng, x, truth)
        for count in (2, 3):
            snr, whiten, pseudoinverse, *_ = forecasts[count]
            noise = standard_noise[:, :count] / np.sqrt(snr)
            pilot = clean[:, :count] + noise
            unwrapped = true_winding(pilot, clean[:, :count], predictions[count])
            practical = estimate_geometry(pilot, x, WAVELENGTH, snr)
            fits = {
                "practical": practical,
                "blind_starts_known_winding": fit_known_winding(pilot, unwrapped, x, snr),
                "truth_seeded_known_winding": estimate_with_oracle(pilot, clean[:, :count], x, truth[:count], snr),
            }
            for method, estimate in fits.items():
                errors[count][method].append(location_errors(estimate, truth, ranges, epsilon))
                bound_hits[count][method].append(count_bound_hits(estimate))
            practical_winding[count].append(winding_disagreement(pilot, practical, unwrapped, x))
            phase_tangent = np.imag(noise * clean[:, :count].conj())
            contrast_tangent = center_rows(phase_tangent[:, 1:] - phase_tangent[:, :1]) @ whiten.T
            linear_errors[count].append(pseudoinverse @ contrast_tangent.ravel())

    projected = {}
    method_metrics = {}
    pilot_metadata = {}
    for count, (_, _, _, own_direction, own_sd, pair_sd) in forecasts.items():
        pilot_metadata[str(count)] = {
            "own_weak_direction_u_w": own_direction.tolist(),
            "own_weak_crb_sd": float(own_sd),
            "pair_direction_crb_sd": float(pair_sd),
        }
        method_metrics[count], projected[count] = {}, {}
        linear = np.stack(linear_errors[count])
        for method in FIT_METHODS:
            values = errors[count][method]
            metrics, _ = summarize_errors(values, linear, own_direction, pair_direction, own_sd, pair_sd, rng_boot)
            active = np.asarray(bound_hits[count][method], dtype=bool)
            valid = np.array([row is not None for row in values])
            metrics["bound_hit_rate"] = float(np.any(active[valid], axis=1).mean())
            metrics["u_bound_hit_rate"] = float(active[valid, 0].mean())
            metrics["v_bound_hit_rate"] = float(active[valid, 1].mean())
            if method == "practical":
                counts = practical_winding[count]
                metrics["winding_disagreements"] = sum(value is True for value in counts)
                metrics["winding_unavailable"] = sum(value is None for value in counts)
            method_metrics[count][method] = metrics
            projected[count][method] = np.array([
                row[0] @ pair_direction if row is not None else np.nan for row in values
            ])
        projected[count]["linear_score_control"] = linear @ pair_direction
        linear_z = linear @ own_direction / own_sd
        method_metrics[count]["linear_score_control"] = {
            "own_weak_error_over_crb_sd_rmse": float(np.sqrt(np.mean(linear_z**2))),
            "own_weak_error_over_crb_sd_bias": float(linear_z.mean()),
            "own_weak_error_over_crb_sd_std": float(np.std(linear_z, ddof=1)),
            "own_weak_abs_z_le_1_96": float(np.mean(np.abs(linear_z) <= 1.96)),
        }

    local_ratio = forecasts[3][-1] / forecasts[2][-1]
    methods = {}
    for name in (*FIT_METHODS, "linear_score_control"):
        pair, triple = (projected[count][name] for count in (2, 3))
        valid = np.isfinite(pair) & np.isfinite(triple)
        draws = rng_boot.integers(0, valid.sum(), size=(BOOTSTRAP_RESAMPLES, valid.sum()))
        result = paired_ratio(pair[valid], triple[valid], draws)
        result["paired_valid"] = int(valid.sum())
        result["own_modes"] = {str(count): method_metrics[count][name] for count in (2, 3)}
        result["paired_weak_errors"] = np.column_stack((pair[valid], triple[valid])).tolist()
        methods[name] = result

    correct = np.array([
        first is False and second is False
        for first, second in zip(practical_winding[2], practical_winding[3])
    ])
    if correct.any() and not correct.all():
        pair, triple = (projected[count]["practical"][correct] for count in (2, 3))
        draws = rng_boot.integers(0, correct.sum(), size=(BOOTSTRAP_RESAMPLES, correct.sum()))
        correct_only = paired_ratio(pair, triple, draws)
    else:
        correct_only = {
            key: value for key, value in methods["practical"].items()
            if key in ("ratio", "two_rmse", "three_rmse", "paired_interval_95")
        } if correct.all() else {}
    correct_only["paired_valid"] = int(correct.sum())

    case = {
        "snr_db": db,
        "paired_trials": trials,
        "local_ratio": float(local_ratio),
        "pair_weak_direction_u_w": pair_direction.tolist(),
        "pilot_metadata": pilot_metadata,
        "methods": methods,
        "practical_correct_winding_only": correct_only,
    }
    measured = methods["practical"]
    interval = measured["paired_interval_95"]
    print(f"{db} dB: practical ratio {measured['ratio']:.4f} "
          f"[{interval[0]:.4f}, {interval[1]:.4f}], local {local_ratio:.4f}", flush=True)
    return case


def write_csv(path, cases):
    rows = []
    for case in cases:
        for name, result in case["methods"].items():
            row = {
                "snr_db": case["snr_db"],
                "method": name,
                "paired_trials": case["paired_trials"],
                "paired_valid": result["paired_valid"],
                "two_pair_mode_rmse": result["two_rmse"],
                "three_pair_mode_rmse": result["three_rmse"],
                "paired_ratio": result["ratio"],
                "paired_ci_low": result["paired_interval_95"][0],
                "paired_ci_high": result["paired_interval_95"][1],
                "local_ratio": case["local_ratio"],
            }
            for count, stats in result["own_modes"].items():
                row.update({
                    f"own_mode_crb_sd_{count}": case["pilot_metadata"][count]["own_weak_crb_sd"],
                    f"own_mode_z_rmse_{count}": stats["own_weak_error_over_crb_sd_rmse"],
                    f"own_mode_z_bias_{count}": stats["own_weak_error_over_crb_sd_bias"],
                    f"own_mode_z_std_{count}": stats["own_weak_error_over_crb_sd_std"],
                    f"own_mode_within_1_96_crb_sd_rate_{count}": stats["own_weak_abs_z_le_1_96"],
                    f"bound_hit_rate_{count}": stats.get("bound_hit_rate"),
                    f"u_bound_hit_rate_{count}": stats.get("u_bound_hit_rate"),
                    f"v_bound_hit_rate_{count}": stats.get("v_bound_hit_rate"),
                    f"winding_disagreements_{count}": stats.get("winding_disagreements"),
                    f"gross_error_passes_{count}": stats.get("successes"),
                })
            rows.append(row)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=320)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--output-prefix", type=Path, default=RESULTS / "finite_snr_gap")
    args = parser.parse_args()
    if args.trials < 2 or args.jobs < 1:
        parser.error("require at least two trials and one worker")
    conditions = [(db, args.trials, SEED) for db in SNR_DB]
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(conditions))) as pool:
        cases = list(pool.map(simulate, conditions))
    output = {
        "range_m": REFERENCE_RANGE,
        "direction_cosines": TRACKS["reference"][0],
        "range_ratios": TRACKS["reference"][1],
        "elements": ELEMENTS,
        "aperture_m": APERTURE,
        "wavelength_m": WAVELENGTH,
        "seed": SEED,
        "shared_across_snr": "The standardized noise and clean phases for each trial index are shared across SNR points.",
        "energy": "Equal pilot shares of the same summed received SNR per element for both configurations.",
        "bootstrap": {"kind": "paired trial-index percentile", "resamples": BOOTSTRAP_RESAMPLES},
        "coordinates": "The user-1 coordinate [u, v/(D/R)] represents the profiled common shift; user contrasts are nuisance parameters.",
        "bound_hit": {"atol": BOUND_ATOL, "bounds_u": [-U_MAX, U_MAX], "bounds_v": V_BOUNDS,
                      "scope": "Any estimated user coordinate is within atol of either bound."},
        "methods": {
            "practical": "Data-derived winding branches and starts.",
            "blind_starts_known_winding": "Oracle winding and data-derived starts.",
            "truth_seeded_known_winding": "Oracle winding and the true starting geometry.",
            "linear_score_control": "Oracle tangent-noise projection at the true geometry.",
        },
        "cases": cases,
    }
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_csv(args.output_prefix.with_suffix(".csv"), cases)


if __name__ == "__main__":
    main()
