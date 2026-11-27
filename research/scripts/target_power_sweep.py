"""Compare third-slot energy allocations on the original stable-phase target scenes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from localization_budget import SHARES
from target_transfer import (
    BOOTSTRAPS, CALIBRATION_SNR_DB, METRICS, ORACLE_METHOD, SEED,
    SPREADING_REPEAT_METHODS, SUCCESS_M, TARGET_SNR_DB, THIRD_METHOD,
    assess_target, draw_transfer_scene, fit_receiver_chains, initialize_target_search,
    json_values, paired_interval, verify,
)
from validation_suite import RESULTS


PHASE_REPEATS = ("repeat_1", "repeat_2")
METHODS = (THIRD_METHOD, *PHASE_REPEATS, *SPREADING_REPEAT_METHODS)
LEVELS = (.50, .90)


def simulate_chunk(task):
    seed, first, last = task
    target_norm = 10 ** (TARGET_SNR_DB / 20)
    rows = []
    for index in range(first, last):
        layout, chosen, truth, chain, channels, noise, _ = draw_transfer_scene(seed, index)
        pilot = channels[:, -1] + noise[:, -1] / target_norm
        for share in SHARES:
            receivers = fit_receiver_chains(
                channels[:, :-1], noise[:, :-1], chosen,
                include_spreading_repeats=True, third_share=share,
            )
            spreading_receivers = {method: receivers.pop(method) for method in SPREADING_REPEAT_METHODS}
            receivers[ORACLE_METHOD] = chain
            errors = assess_target(pilot, receivers, chain, truth[-1])
            # Match the original target search layout for exact endpoint replication.
            errors.update(assess_target(pilot, spreading_receivers, chain, truth[-1]))
            for method in METHODS:
                rows.append(dict(
                    trial=index, calibration_layout=layout, share=share, method=method,
                    **dict(zip(METRICS, errors[method])),
                ))
    print(f"Target power scenes {first}–{last}", flush=True)
    return rows


def best_repeat(methods, point, draws):
    selected = min(methods, key=lambda method: point[method][1])
    observed_p90 = point[selected][1]
    replicate_p90 = np.minimum.reduce([draws[method][:, 1] for method in methods])
    with np.errstate(invalid="ignore"):
        reduction = observed_p90 - point[THIRD_METHOD][1]
        replicate_reduction = replicate_p90 - draws[THIRD_METHOD][:, 1]
    return {
        "methods": list(methods), "observed_method": selected,
        "p90_m": json_values([observed_p90])[0],
        "p90_bootstrap_95_m": paired_interval(replicate_p90),
        "p90_reduction_m": json_values([reduction])[0],
        "p90_reduction_bootstrap_95_m": paired_interval(replicate_reduction),
    }


def summarize(rows, trials):
    grouped = {(share, method): np.full(trials, np.nan) for share in SHARES for method in METHODS}
    for row in rows:
        grouped[row["share"], row["method"]][row["trial"]] = row["position_m"]
    if any(np.isnan(values).any() for values in grouped.values()):
        raise ValueError("Incomplete paired target scenes")

    rng = np.random.default_rng(604148)
    sample = rng.integers(0, trials, (BOOTSTRAPS, trials))
    conditions = {}
    for share in SHARES:
        methods, point, draws = {}, {}, {}
        for method in METHODS:
            values = grouped[share, method]
            point[method] = np.quantile(values, LEVELS, method="inverted_cdf")
            draws[method] = np.quantile(values[sample], LEVELS, method="inverted_cdf", axis=1).T
            p50, p90 = json_values(point[method])
            methods[method] = {
                "p50_m": p50, "p90_m": p90,
                "p50_bootstrap_95_m": paired_interval(draws[method][:, 0]),
                "p90_bootstrap_95_m": paired_interval(draws[method][:, 1]),
                "within_10cm": int(np.count_nonzero(values <= SUCCESS_M)),
                "invalid": int(np.count_nonzero(~np.isfinite(values))),
            }
        conditions[f"{share:.8g}"] = {
            "methods": methods,
            "best_amplitude_repeat": best_repeat(SPREADING_REPEAT_METHODS, point, draws),
            "best_phase_repeat": best_repeat(PHASE_REPEATS, point, draws),
        }
    return conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=384)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=RESULTS / "target_power_sweep")
    args = parser.parse_args()
    if args.trials < 4 or args.trials % 4 or args.jobs < 1:
        parser.error("trials must be a positive multiple of four and jobs must be positive")
    started = perf_counter()
    verify()
    chunk = 12
    tasks = [(args.seed, first, min(args.trials, first + chunk)) for first in range(0, args.trials, chunk)]
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize_target_search) as pool:
        rows = [row for batch in pool.map(simulate_chunk, tasks) for row in batch]
    result = dict(
        seed=args.seed, scenes=args.trials, shares=SHARES,
        total_calibration_snr_db=CALIBRATION_SNR_DB, target_snr_db=TARGET_SNR_DB,
        phase_condition="stable across calibration and target slots", bootstrap_replicates=BOOTSTRAPS,
        allocation="Third slot gets its listed share of the calibration energy. Slots 1 and 2 split the remainder equally.",
        pairing="The original target-transfer scene draws are shared across methods and power fractions. The exact same target pilot is localized after freezing calibration.",
        comparison="Best repeat is the lower of the two method-level P90s. The minimum is recomputed within each paired scene-bootstrap replicate before subtracting distinct-third P90. Intervals are pointwise.",
        conditions=summarize(rows, args.trials), runtime_s=perf_counter() - started,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
