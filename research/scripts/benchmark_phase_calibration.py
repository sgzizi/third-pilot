"""Time the calibration geometry fits used in Fig. 1(b) and Table I."""

import argparse
import json
import os
import platform
from time import perf_counter
from unittest.mock import patch

import numpy as np
import scipy

from finite_snr_gap import ELEMENTS, REFERENCE_RANGE, SEED, SNR_DB, TRACKS
from localization_budget import coadd, fit_slots
from nearfield import estimate_geometry, least_squares, uv_from_range
from run_experiments import APERTURE, WAVELENGTH, raw_observation
from target_transfer import CALIBRATION_SNR_DB, SEED as TRANSFER_SEED, draw_transfer_scene


def measure_fit(estimator, *args, **kwargs):
    evaluations = []

    def instrumented_solve(*args, **kwargs):
        solution = least_squares(*args, **kwargs)
        evaluations.append(solution.nfev)
        return solution

    with patch("nearfield.least_squares", instrumented_solve):
        start = perf_counter()
        fitted = estimator(*args, **kwargs)
        elapsed_ms = (perf_counter() - start) * 1000
    if not np.isfinite(fitted).all() or not evaluations:
        raise RuntimeError("Calibration produced no valid fit")
    return elapsed_ms, len(evaluations), sum(evaluations)


def summarize_fits(fits):
    elapsed, starts, nfev = np.asarray(fits).T
    return {
        "wall_time_ms_p50_p90": np.quantile(elapsed, [.5, .9]).tolist(),
        "starts_p50_max": [float(np.median(starts)), int(max(starts))],
        "total_nfev_p50_max": [float(np.median(nfev)), int(max(nfev))],
    }


def benchmark(trials):
    x = np.linspace(-APERTURE / 2, APERTURE / 2, ELEMENTS)
    directions, relative_ranges = TRACKS["reference"]
    positions = uv_from_range(directions, REFERENCE_RANGE * np.asarray(relative_ranges), APERTURE)
    results = []
    for db in SNR_DB:
        rng = np.random.default_rng(SEED)
        records = {count: [] for count in (2, 3)}
        for _ in range(trials):
            clean, noise = raw_observation(rng, x, positions)
            for count in records:
                snr = np.full(count, 10 ** (db / 10) / count)
                pilots = clean[:, :count] + noise[:, :count] / np.sqrt(snr)
                records[count].append(measure_fit(estimate_geometry, pilots, x, WAVELENGTH, snr))

        for count, fits in records.items():
            results.append({"total_snr_db": db, "pilots": count, **summarize_fits(fits)})
    return results


def benchmark_repeats(trials):
    """Use the same stable-phase, equal-slot observations as Table I."""
    powers = np.full(3, 10 ** (CALIBRATION_SNR_DB / 10) / 3)
    records = {}
    for index in range(trials):
        _, chosen, _, _, channels, noise, _ = draw_transfer_scene(TRANSFER_SEED, index)
        distinct_slots = [0, 1, chosen]
        distinct = channels[:, distinct_slots] + noise[:, distinct_slots] / np.sqrt(powers)
        variants = [("distinct_third", distinct, powers, False)]
        for user in range(2):
            replica_index = channels.shape[1] - 3 + user  # Last column is the target.
            replica = channels[:, replica_index] + noise[:, replica_index] / np.sqrt(powers[2])
            combined = distinct[:, :2].copy()
            combined[:, user] = coadd(combined[:, user], replica, powers[user], powers[2])
            pooled = powers[:2].copy()
            pooled[user] += powers[2]
            variants.extend([(f"repeat_{user+1}", combined, pooled, False),
                             (f"repeat_spreading_{user+1}", combined, pooled, True)])
        if index % 2:
            variants.reverse()
        for method, slots, fit_powers, spreading in variants:
            fit = measure_fit(fit_slots, slots, fit_powers, spreading=spreading)
            records.setdefault(method, []).append(fit)
    return {name: summarize_fits(fits) for name, fits in records.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument("--repeat-controls", action="store_true", help="time all Table I fitted methods")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    measure = benchmark_repeats if args.repeat_controls else benchmark
    measure(1)  # Warm up the same fit paths before taking measurements.
    print(json.dumps({
        "protocol": "Table I stable phases" if args.repeat_controls else "Fig. 1(b)",
        "trials_per_condition": args.trials,
        "seed": TRANSFER_SEED if args.repeat_controls else SEED,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "thread_settings": {key: os.getenv(key) for key in
                            ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        "cases": measure(args.trials),
    }, indent=2))


if __name__ == "__main__":
    main()
