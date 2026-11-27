"""Grant integer windings, retaining noisy samples and data-derived geometry starts."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from comparison_stats import paired_change, wilson
from localization_budget import (EPSILON, RANGE_BOUNDS, SEED, SHARES, SNR_DB, V_BOUNDS,
                                 choose_candidates, draw_case, draw_scene, observations,
                                 paired_p90, physical_error)
from nearfield import estimate_geometry, relative_prediction
from oracle_diagnostic import true_winding
from validation_suite import RESULTS, WAVELENGTH, X


U_TOL = .020
W_TOL = .050


def branch_errors(pilot, prediction, oracle_phase):
    """Number of winding differences after removing each contrast's integer gauge."""
    wrapped = np.angle(pilot[:, 1:] * pilot[:, :1].conj())
    offset = np.angle(np.mean(np.exp(1j * (wrapped - prediction)), axis=0))
    fitted = wrapped + 2 * np.pi * np.rint((prediction + offset - wrapped) / (2 * np.pi))
    difference = np.rint((fitted - oracle_phase) / (2 * np.pi)).astype(int)
    return [len(column) - np.unique(column, return_counts=True)[1].max() for column in difference.T]


def fit_metrics(fitted, pilot, truth, oracle):
    if not np.all(np.isfinite(fitted)):
        return (np.inf, np.inf, np.inf, len(X), len(X))
    position = physical_error(fitted, truth)[0]
    contrast_error = (fitted[2] - fitted[0] - truth[2] + truth[0]) / [1., EPSILON]
    prediction, _ = relative_prediction(X, WAVELENGTH, fitted)
    wrong_2, wrong_3 = branch_errors(pilot, prediction, oracle)
    return position, *abs(contrast_error), wrong_2, wrong_3


def run_chunk(task):
    first, last = task
    result = []
    total = 10 ** (SNR_DB / 10)
    for trial in range(first, last):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, trial]))
        layout, u, r = draw_scene(rng, trial)
        candidate = choose_candidates(rng, u, r)["cubic"]
        case = draw_case(rng, u, r)
        selected = [0, 1, candidate]
        truth = case[0][selected]
        clean = observations(case, 0, 0)[:, selected]
        noise = case[2][:, selected]
        prediction, _ = relative_prediction(X, WAVELENGTH, truth)
        for share in SHARES:
            powers = total * np.array([(1 - share) / 2] * 2 + [share])
            pilot = clean + noise / np.sqrt(powers)
            oracle = true_winding(pilot, clean, prediction)
            for method, contrast in (("blind", None), ("oracle_winding", oracle)):
                fitted = estimate_geometry(
                    pilot, X, WAVELENGTH, powers, v_bounds=V_BOUNDS,
                    range_bounds=RANGE_BOUNDS, unwrapped_contrasts=contrast,
                )
                result.append(dict(
                    trial=trial, layout=layout, share=share, method=method, third_candidate=candidate,
                    **dict(zip(("first_pair_worst_m", "error_relative_u3", "error_relative_w3",
                                "winding_errors_2", "winding_errors_3"), fit_metrics(fitted, pilot, truth, oracle))),
                ))
    print(f"Weak-pilot diagnostics: scenes {first}–{last}", flush=True)
    return result


def summarize(rows):
    report = {}
    rng = np.random.default_rng(SEED + 31)
    for share in SHARES:
        position, success = {}, {}
        group = {}
        for method in ("blind", "oracle_winding"):
            paired = sorted((row for row in rows if row["share"] == share and row["method"] == method),
                            key=lambda row: row["trial"])
            values = {field: np.array([row[field] for row in paired]) for field in (
                "first_pair_worst_m", "error_relative_u3", "error_relative_w3",
                "winding_errors_2", "winding_errors_3",
            )}
            position[method] = values["first_pair_worst_m"]
            if not np.all(np.isfinite(position[method])):
                raise ValueError(f"Non-finite position error at {share:g}, {method}")
            success[method] = (values["error_relative_u3"] <= U_TOL) & (values["error_relative_w3"] <= W_TOL)
            valid_branch = values["winding_errors_3"] == 0
            group[method] = dict(
                first_pair_position_p50_p90=np.quantile(position[method], [.5, .9]).tolist(),
                relative_u3_abs_p50_p90=np.quantile(values["error_relative_u3"], [.5, .9]).tolist(),
                relative_w3_abs_p50_p90=np.quantile(values["error_relative_w3"], [.5, .9]).tolist(),
                third_relative_passes=int(np.count_nonzero(success[method])),
                exact_second_winding_count=int(np.count_nonzero(values["winding_errors_2"] == 0)),
                exact_third_winding_count=int(np.count_nonzero(valid_branch)),
                exact_third_winding_wilson_95=wilson(np.count_nonzero(valid_branch), len(paired)),
                erroneous_third_winding_fraction_p50_p90=np.quantile(values["winding_errors_3"] / len(X), [.5, .9]).tolist(),
            )
        report[f"{share:.8g}"] = dict(methods=group, third_received_snr_db=SNR_DB + 10*np.log10(share),
                                     oracle_p90_reduction_m=paired_p90(position["blind"], position["oracle_winding"], rng),
                                     oracle_relative_pass_change=paired_change(success["blind"], success["oracle_winding"], rng))
    return report


def verify():
    rng = np.random.default_rng(53)
    _, u, r = draw_scene(rng, 1)
    case = draw_case(rng, u, r)
    truth = case[0][:3]
    clean = observations(case, 0, 0)[:, :3]
    prediction, _ = relative_prediction(X, WAVELENGTH, truth)
    unwrapped = true_winding(clean, clean, prediction)
    assert branch_errors(clean, prediction, unwrapped) == [0, 0]
    assert branch_errors(clean, prediction, unwrapped + 2 * np.pi * np.array([5, -3])) == [0, 0]
    fits = estimate_geometry(clean, X, WAVELENGTH, np.ones(3), range_bounds=RANGE_BOUNDS, unwrapped_contrasts=unwrapped)
    np.testing.assert_allclose(fits, truth, rtol=0, atol=1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--trials", type=int, default=480)
    parser.add_argument("--output", type=Path, default=RESULTS / "weak_pilot_diagnostic")
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    verify()
    if args.checks_only:
        return
    if args.jobs < 1 or args.trials < 4:
        parser.error("At least four trials and one worker are required")
    tasks = [(first, min(first + 24, args.trials)) for first in range(0, args.trials, 24)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = [row for batch in pool.map(run_chunk, tasks) for row in batch]
    report = dict(
        trials=args.trials, summed_snr_db=SNR_DB, seed=SEED, epsilon_normalization=EPSILON,
        relative_pass_threshold={"u3_minus_u1_abs_error": U_TOL, "w3_minus_w1_abs_error": W_TOL},
        dataset="Identical clean cubic selections, complex observations and bounds as localization_budget.py.",
        winding_scope="Compares geometry-implied winding of the observed contrast to the integer nearest the clean prediction, modulo a per-contrast constant.",
        intervention="Supplies both contrast windings but no initial positions. All other solver choices and noisy phase samples are shared.",
        conditions=summarize(rows),
    )
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
