"""Paired localization trials with equal-slot and calibrated controls."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from comparison_stats import paired_change, wilson
from nearfield import estimate_geometry, normalized_distance, range_from_uv, uv_from_range
from oracle_diagnostic import ANGLE_LIMIT, RANGE_LIMIT, U_MAX, V_BOUNDS
from run_experiments import APERTURE, NOMINAL_R, NOMINAL_U, WAVELENGTH


X = np.linspace(-APERTURE / 2, APERTURE / 2, 129)
Z = X / APERTURE
K_D = 2 * np.pi * APERTURE / WAVELENGTH
RESULTS = Path(__file__).resolve().parents[1] / "results"


def failure(estimate, truth):
    if not np.all(np.isfinite(estimate)):
        return 1, np.nan, np.nan
    angle = np.max(np.rad2deg(np.abs(np.arcsin(estimate[:2, 0]) - np.arcsin(truth[:2, 0]))))
    distance = np.max(np.abs(range_from_uv(estimate[:2], APERTURE) /
                             range_from_uv(truth[:2], APERTURE) - 1))
    return int(angle > ANGLE_LIMIT or distance > RANGE_LIMIT), angle, distance


def combine_repeated(first, repeat):
    """Align two unknown scalar pilot phases and sum the equal-power replicas."""
    rotation = np.exp(1j * np.angle(np.vdot(first, repeat)))
    return (first + repeat / rotation) / 2


class CalibratedMatchedFilter:
    """Known-chain-phase spherical matched search with local off-grid refinement."""

    def __init__(self):
        u, v = np.meshgrid(np.linspace(-U_MAX, U_MAX, 177), np.linspace(*V_BOUNDS, 30), indexing="ij")
        self.grid = np.column_stack([u.ravel(), v.ravel()])
        paths, _ = normalized_distance(Z, self.grid)
        self.adjoint = np.exp(1j * K_D * paths).T.copy()

    def estimate(self, values):
        scores = np.abs(self.adjoint @ values) ** 2
        fits = []
        for col in range(values.shape[1]):
            observed = values[:, col]

            def residual(uv):
                distance, _ = normalized_distance(Z, uv.reshape(1, 2))
                steering = np.exp(-1j * K_D * distance[:, 0])
                projected = observed - steering * np.vdot(steering, observed) / len(steering)
                return np.r_[projected.real, projected.imag]

            best = np.argsort(scores[:, col])[-4:]
            candidates = [
                least_squares(
                    residual, self.grid[i], bounds=([-U_MAX, V_BOUNDS[0]], [U_MAX, V_BOUNDS[1]]),
                    max_nfev=45,
                )
                for i in best
            ]
            fits.append(min(candidates, key=lambda fit: fit.cost).x)
        return np.array(fits)


def condition(arguments):
    name, db, trials, seed = arguments
    print(f"{name}, {db} dB, {trials} paired trials", flush=True)
    rng = np.random.default_rng(seed)
    total = 10 ** (db / 10)
    oracle = CalibratedMatchedFilter() if name == "fixed" and db in (25, 30, 33) else None
    for index in range(trials):
        if name == "fixed":
            u, r = NOMINAL_U, NOMINAL_R
        else:
            u = rng.uniform(-.78, .78, 3)
            r = rng.uniform(1.25, 2.65, 3)
        truth = uv_from_range(u, r, APERTURE)
        distance, _ = normalized_distance(Z, truth[[0, 1, 2, 0, 1]])
        chain = np.exp(1j * rng.uniform(-np.pi, np.pi, (len(X), 1)))
        phases = rng.uniform(-np.pi, np.pi, (1, 5))
        clean = chain * np.exp(1j * (phases - K_D * distance))
        noise = (rng.normal(size=clean.shape) + 1j * rng.normal(size=clean.shape)) / np.sqrt(2)
        pair = clean[:, :2] + noise[:, :2] / np.sqrt(total / 2)
        slots = clean + noise / np.sqrt(total / 3)
        estimates = {
            "two_pilots": estimate_geometry(pair, X, WAVELENGTH, [total / 2] * 2),
            "third_user": estimate_geometry(slots[:, :3], X, WAVELENGTH, [total / 3] * 3),
        }
        if db in (25, 30, 33):
            for repeated_user in (0, 1):
                combined = slots[:, :2].copy()
                combined[:, repeated_user] = combine_repeated(
                    slots[:, repeated_user], slots[:, 3 + repeated_user]
                )
                snr = np.full(2, total / 3)
                snr[repeated_user] *= 2
                estimates[f"repeat_user_{repeated_user + 1}"] = estimate_geometry(
                    combined, X, WAVELENGTH, snr
                )
        if oracle is not None:
            estimates["known_phase_oracle"] = oracle.estimate(pair * chain.conj())
        for method, estimate in estimates.items():
            flag, angle, rel_range = failure(estimate, truth)
            yield {
                "geometry": name, "snr_db": db, "trial": index, "method": method,
                "gross_error": flag, "angle_deg": angle, "relative_range_error": rel_range,
            }


def run_condition(arguments):
    return list(condition(arguments))


def summarize(rows):
    groups = {}
    for row in rows:
        key = f"{row['geometry']}|{row['snr_db']}"
        groups.setdefault(key, {}).setdefault(row["method"], []).append(row)
    result = {}
    rng = np.random.default_rng(51519)
    for condition_name, methods in groups.items():
        summary = {}
        for method, values in methods.items():
            failures = np.array([row["gross_error"] for row in values], dtype=bool)
            errors = np.array([[row["angle_deg"], row["relative_range_error"]] for row in values])
            other = [row["gross_error"] for row in methods["third_user"]]
            summary[method] = {
                "trials": len(failures),
                "gross_errors": int(failures.sum()),
                "gross_rate_wilson_95": wilson(int(failures.sum()), len(failures)),
                "median_worst_angle_deg": float(np.nanmedian(errors[:, 0])),
                "median_worst_relative_range": float(np.nanmedian(errors[:, 1])),
                "gross_error_reduction_when_using_third_user": paired_change(other, failures, rng),
            }
        result[condition_name] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--output", type=Path, default=RESULTS / "validation_large")
    args = parser.parse_args()
    if min(args.trials, args.jobs) < 1:
        parser.error("trials and jobs must be positive")
    specifications = [
        (geometry, db, args.trials, 722303 + 100 * i + db)
        for i, geometry in enumerate(("fixed", "random"))
        for db in ((15, 20, 25, 30, 33) if geometry == "fixed" else (20, 25, 30, 33))
    ]
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        groups = list(executor.map(run_condition, specifications))
    rows = [row for group in groups for row in group]
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".json").write_text(
        json.dumps(summarize(rows), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
