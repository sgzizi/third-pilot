"""Check worst normalized target uncertainty as the reference range grows."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from time import perf_counter
from typing import NamedTuple

import numpy as np

from nearfield import (center_rows, estimate_geometry, normalized_distance, range_from_uv,
                       reference_contrasts, relative_prediction, uv_from_range)
from oracle_diagnostic import U_MAX
from pilot_selection import wavefront_gradients, weak_direction
from run_experiments import NOMINAL_R, NOMINAL_U
from target_transfer import BoundedTargetSearch, chain_estimate, spherical_phase
from validation_suite import APERTURE, RESULTS, WAVELENGTH, X


SEED = 711649
SNR_DB = 70
REFERENCE_RANGES = np.array([1.6, 2.0, 2.4, 2.8, 3.2])
RADIAL_SEARCH = (1.0, 5.5)
BOOTSTRAPS = 3000
METHODS = ("two_pilots", "distinct_third", "known_static_chain")
SEARCH = None


class Geometry(NamedTuple):
    calibrator_u: np.ndarray
    calibrator_ratios: np.ndarray
    target_u: float
    target_ratio: float
    seed: int


GEOMETRIES = {
    "reference": Geometry(NOMINAL_U, NOMINAL_R / 1.6, .12, 1.2, SEED),
    # Use a same-side pair and an opposite-side third at a different range.
    "alt": Geometry(np.array([.25, .35, -.40]), np.array([1., 1.30, 1.15]), -.12, 1.10, SEED + 1),
}


def rank_conditions(geometry):
    radius = REFERENCE_RANGES[0]
    pilots = uv_from_range(geometry.calibrator_u, geometry.calibrator_ratios * radius, APERTURE)
    cubic, quartic = wavefront_gradients(pilots, APERTURE / radius)
    c2, c3 = cubic[1:] - cubic[0]
    q2 = quartic[1] - quartic[0]
    two_rank = float(np.linalg.det(np.stack((c2, q2))))
    three_rank = float(np.linalg.det(np.stack((c2, c3))))
    if min(abs(two_rank), abs(three_rank)) < 1e-8:
        raise ValueError("The scaling layouts must satisfy both rank conditions")
    return dict(
        distinct_sensor_positions=len(np.unique(X)), c2=c2.tolist(), q2=q2.tolist(), c3=c3.tolist(),
        det_c2_q2=two_rank, det_c2_c3=three_rank, ell_3=float(abs(c3 @ weak_direction(cubic))),
    )


def initialize():
    global SEARCH
    SEARCH = BoundedTargetSearch(RADIAL_SEARCH)


def on_boundary(fit):
    ranges = np.atleast_1d(range_from_uv(fit, APERTURE))
    close_to_radial_limits = np.isclose(ranges[:, None], RADIAL_SEARCH, atol=1e-5, rtol=0)
    close_to_angular_limits = np.isclose(np.abs(fit[..., 0]), U_MAX, atol=1e-5, rtol=0)
    return bool(np.any(close_to_radial_limits) or np.any(close_to_angular_limits))


def run_chunk(task):
    geometry, snr_db, first, last = task
    total = 10 ** (snr_db / 10)
    directions = np.r_[geometry.calibrator_u, geometry.target_u]
    ratio = np.r_[geometry.calibrator_ratios, geometry.target_ratio]
    rows = []
    for trial in range(first, last):
        rng = np.random.default_rng(np.random.SeedSequence([geometry.seed, trial]))
        chain = np.exp(1j * rng.uniform(-np.pi, np.pi, (len(X), 1)))
        user_phases = np.exp(1j * rng.uniform(-np.pi, np.pi, (1, len(directions))))
        shape = (len(X), len(directions))
        noise = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)
        for radius in REFERENCE_RANGES:
            epsilon = APERTURE / radius
            truth = uv_from_range(directions, ratio * radius, APERTURE)
            pilots = chain * user_phases * spherical_phase(truth)
            fitted_chains = {}
            calibration_boundary = {"known_static_chain": False}
            for count, method in ((2, "two_pilots"), (3, "distinct_third")):
                snr = np.full(count, total / count)
                calibration = pilots[:, :count] + noise[:, :count] / np.sqrt(snr)
                fitted = estimate_geometry(calibration, X, WAVELENGTH, snr, range_bounds=RADIAL_SEARCH)
                fitted_chains[method] = chain_estimate(calibration, fitted, snr)
                calibration_boundary[method] = on_boundary(fitted)
            fitted_chains["known_static_chain"] = chain[:, 0]
            target = pilots[:, -1] + noise[:, -1] / np.sqrt(total)
            active = {method: alpha for method, alpha in fitted_chains.items() if alpha is not None}
            estimates = SEARCH.estimate(np.column_stack([target * alpha.conj() for alpha in active.values()]))
            errors = {method: np.array([np.nan, np.nan]) for method in METHODS}
            target_boundary = dict.fromkeys(METHODS, False)
            for method, uv in zip(active, estimates):
                errors[method] = (uv - truth[-1]) / [1, epsilon]
                target_boundary[method] = on_boundary(uv)
            for method, (du, dw) in errors.items():
                rows.append(dict(trial=trial, reference_radius_m=float(radius), method=method,
                                 direction_error=float(du), normalized_curvature_error=float(dw),
                                 calibration_boundary=calibration_boundary[method], target_boundary=target_boundary[method]))
    print(f"Scaling trials {first}–{last}", flush=True)
    return rows


def covariance(errors):
    centered = errors - errors.mean(axis=-2, keepdims=True)
    return np.swapaxes(centered, -2, -1) @ centered / (errors.shape[-2] - 1)


def slope(sds):
    centers = np.log(REFERENCE_RANGES)
    centers -= centers.mean()
    return np.log(sds) @ centers / (centers @ centers)


def tangent_covariance(calibrators, target, powers, target_power, epsilon):
    """Propagate exact local phase covariance through the fixed-calibration fit."""
    aperture = np.ptp(X)
    geometry = np.vstack((calibrators, target))
    _, gradient = normalized_distance(X / aperture, geometry)
    gradient = center_rows(gradient) * (-2 * np.pi * aperture / WAVELENGTH)
    gradient[..., 1] *= epsilon
    target_inverse = np.linalg.pinv(gradient[:, -1])
    if len(calibrators) == 0:
        return target_inverse @ target_inverse.T / (2 * target_power)

    _, contrast = relative_prediction(X, WAVELENGTH, calibrators)
    contrast[..., 1] *= epsilon
    whitened = np.einsum("ij,mjkb->mikb", reference_contrasts(powers), contrast)
    common = whitened.sum(axis=2).reshape(-1, 2)
    relative = whitened[:, :, 1:].reshape(len(common), -1)
    relative_inverse = np.linalg.pinv(relative)
    efficient_inverse = np.linalg.pinv(common - relative @ (relative_inverse @ common))
    weights = powers / np.sum(powers)
    depropagation = gradient[:, :len(calibrators)] * weights[:, None]
    mean_gradient = np.sum(depropagation, axis=1)
    noise_map = depropagation[:, 1:].reshape(len(X), -1) @ relative_inverse
    transfer = target_inverse @ (mean_gradient - noise_map @ common)
    common_map = transfer @ efficient_inverse
    residual_map = target_inverse @ noise_map
    independent_power = 1 / (2 * target_power) + 1 / (2 * np.sum(powers))
    return (common_map @ common_map.T + residual_map @ residual_map.T
            + independent_power * (target_inverse @ target_inverse.T))


def exact_prediction(radius, count, geometry, snr_db):
    total = 10 ** (snr_db / 10)
    calibration = uv_from_range(geometry.calibrator_u[:count], geometry.calibrator_ratios[:count] * radius, APERTURE)
    target = uv_from_range(geometry.target_u, geometry.target_ratio * radius, APERTURE)
    return tangent_covariance(calibration, target, np.full(count, total / max(count, 1)),
                              total, APERTURE / radius)


def verify_tangent(geometry):
    """Check the decomposition by directly applying joint LS to raw noise bases."""
    radius = 2.4
    epsilon = APERTURE / radius
    target = uv_from_range(geometry.target_u, geometry.target_ratio * radius, APERTURE)
    target_power = 2.0
    for power_profile in ([1.0, 0.7], [1.0, 0.7, 1.3], [1.0, 0.7, .3 * epsilon**2]):
        powers = np.asarray(power_profile)
        count = len(powers)
        calibration = uv_from_range(geometry.calibrator_u[:count], geometry.calibrator_ratios[:count] * radius, APERTURE)
        joint = np.vstack((calibration, target))
        _, derivative = normalized_distance(X / APERTURE, joint)
        phase = center_rows(derivative) * (-2 * np.pi * APERTURE / WAVELENGTH)
        phase[..., 1] *= epsilon
        basis_size = len(X) * (count + 1)
        raw = np.eye(basis_size).reshape(len(X), count + 1, basis_size)
        raw /= np.sqrt(2 * np.r_[powers, target_power])[None, :, None]
        whitener = reference_contrasts(powers)
        contrasts = center_rows(raw[:, 1:count] - raw[:, :1])
        whitened = np.einsum("ij,mjp->mip", whitener, contrasts).reshape(-1, basis_size)
        _, jac = relative_prediction(X, WAVELENGTH, calibration)
        jac[..., 1] *= epsilon
        model = np.einsum("ij,mjkp->mikp", whitener, jac).reshape(len(whitened), -1)
        fitted = np.linalg.lstsq(model, whitened, rcond=None)[0].reshape(count, 2, basis_size)
        depropagated = raw[:, :count] - np.einsum("mjb,jbp->mjp", phase[:, :count], fitted)
        correction = np.average(depropagated, axis=1, weights=powers)
        propagated = np.linalg.pinv(phase[:, -1]) @ (raw[:, -1] - correction)
        predicted = tangent_covariance(calibration, target, powers, target_power, epsilon)
        np.testing.assert_allclose(predicted, propagated @ propagated.T, rtol=2e-10, atol=1e-12)


def summarize(rows, trials, geometry, snr_db):
    reports = {}
    rng = np.random.default_rng(89126241)
    # Each bootstrap draw carries the same scene index across all ranges.
    draws = rng.integers(trials, size=(BOOTSTRAPS, trials))
    for method, count in zip(METHODS, (2, 3, 0)):
        samples, cal_boundaries, target_boundaries = [], [], []
        for radius in REFERENCE_RANGES:
            selected = [row for row in rows if row["method"] == method and row["reference_radius_m"] == radius]
            by_trial = sorted(selected, key=lambda row: row["trial"])
            samples.append(np.array([[row["direction_error"], row["normalized_curvature_error"]] for row in by_trial]))
            cal_boundaries.append(sum(row["calibration_boundary"] for row in by_trial))
            target_boundaries.append(sum(row["target_boundary"] for row in by_trial))
        errors = np.stack(samples)
        valid = np.isfinite(errors).all(axis=(0, 2))
        observed_count = int(np.count_nonzero(valid))
        if observed_count < 3:
            raise RuntimeError(f"Fewer than three complete paired trials for {method}")
        if observed_count != trials:
            # Retain only paired index groups with every range present.
            errors = errors[:, valid]
            bootstrap_indices = rng.integers(observed_count, size=(BOOTSTRAPS, observed_count))
        else:
            bootstrap_indices = draws
        matrices = covariance(errors)
        values, basis = np.linalg.eigh(matrices)
        sd = np.sqrt(values[:, -1])
        bootstrap_cov = covariance(errors[:, bootstrap_indices])
        bootstrap_sd = np.sqrt(np.linalg.eigvalsh(bootstrap_cov)[..., -1])
        variable = np.all(bootstrap_sd > 0, axis=0)
        predicted = np.stack([exact_prediction(radius, count, geometry, snr_db) for radius in REFERENCE_RANGES])
        predicted_sd = np.sqrt(np.linalg.eigvalsh(predicted)[..., -1])
        reports[method] = {
            "paired_valid_count": observed_count,
            "sd_slope_against_log_range": float(slope(sd)),
            "tangent_sd_slope_against_log_range": float(slope(predicted_sd)),
            "slope_bootstrap_95": np.percentile(slope(bootstrap_sd[:, variable].T), [2.5, 97.5]).tolist(),
            "slope_bootstrap_valid_count": int(np.count_nonzero(variable)),
            "by_range": [dict(
                reference_range_m=float(radius), weak_sd=float(sd[index]),
                weak_sd_bootstrap_95=np.percentile(bootstrap_sd[index], [2.5, 97.5]).tolist(),
                errors_mean=errors[index].mean(axis=0).tolist(),
                covariance=matrices[index].tolist(), weak_unit_direction=basis[index, :, -1].tolist(),
                tangent_covariance=predicted[index].tolist(), tangent_weak_sd=float(predicted_sd[index]),
                calibration_boundary_cases=cal_boundaries[index], target_boundary_cases=target_boundaries[index],
            ) for index, radius in enumerate(REFERENCE_RANGES)],
        }
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=384)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--geometry", choices=GEOMETRIES, default="reference")
    parser.add_argument("--snr-db", type=int, default=SNR_DB, help="Calibration sum SNR and target SNR")
    parser.add_argument("--output", type=type(RESULTS), help="Output stem, without .json or .csv")
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    geometry = GEOMETRIES[args.geometry]
    ranks = rank_conditions(geometry)
    verify_tangent(geometry)
    if args.checks_only:
        return
    if args.trials < 3 or args.jobs < 1:
        parser.error("Use at least three trials and one job")
    started = perf_counter()
    width = 8
    default_stem = "transfer_scaling_alt" if args.geometry == "alt" else "transfer_scaling"
    if args.snr_db != SNR_DB:
        default_stem += f"_{args.snr_db}db"
    output = args.output or RESULTS / default_stem
    tasks = [(geometry, args.snr_db, first, min(first + width, args.trials))
             for first in range(0, args.trials, width)]
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize) as pool:
        rows = [row for batch in pool.map(run_chunk, tasks) for row in batch]
    result = dict(
        seed=geometry.seed, trials_per_geometry=args.trials, bootstrap_replicates=BOOTSTRAPS,
        range_scales_m=REFERENCE_RANGES.tolist(), calibrator_u=geometry.calibrator_u.tolist(),
        calibrator_range_ratios=geometry.calibrator_ratios.tolist(),
        target_u=geometry.target_u, target_range_ratio=geometry.target_ratio,
        calibration_sum_snr_db=args.snr_db, target_snr_db=args.snr_db, radial_search_m=list(RADIAL_SEARCH),
        pairing="Same standardized noise and common phase draws across ranges and pilot numbers. A held-out target has a separate scalar phase and noise from all calibration pilots.",
        normalization="Signed errors in u and w=v/(D/R), centered covariance with denominator n−1. Weak standard deviation is square root of its largest eigenvalue.",
        interpretation="Expected slope +3 in log range for two pilots and +2 for three under high-SNR local spherical scaling. Known static chain receives extra phase information.",
        methods=summarize(rows, args.trials, geometry, args.snr_db), runtime_s=perf_counter() - started,
    )
    if args.geometry == "alt":
        result["geometry_rank_conditions"] = ranks
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    output.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
