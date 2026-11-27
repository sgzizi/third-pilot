"""Validate the weak-pilot crossover constant and test prospective selection."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binomtest

from nearfield import estimate_geometry, normalized_distance, range_from_uv, uv_from_range
from run_experiments import APERTURE, NOMINAL_R, NOMINAL_U, WAVELENGTH, exact_information


RESULTS = Path(__file__).resolve().parents[1] / "results"
X = np.linspace(-APERTURE / 2, APERTURE / 2, 129)


def wavefront_gradients(uv, epsilon):
    u, w = np.moveaxis(uv, -1, 0).copy()
    w /= epsilon
    denominator = 1 - u**2
    cubic = np.stack(
        [2 * (1 + u**2) * w**2 / denominator**2, 4 * u * w / denominator], axis=-1
    )
    quartic = np.stack(
        [
            2 * u * (3 + 5 * u**2) * w**3 / denominator**3,
            3 * (5 * u**2 - 1) * w**2 / denominator**2,
        ],
        axis=-1,
    )
    return cubic, quartic


def weak_direction(cubic):
    contrast = cubic[1] - cubic[0]
    return np.array([-contrast[1], contrast[0]]) / np.linalg.norm(contrast)


def polynomial_constants():
    design = np.polynomial.polynomial.polyvander(X / APERTURE, 4)
    _, upper = np.linalg.qr(design)
    return upper[3, 3] ** 2, upper[4, 4] ** 2


def crossover_rows():
    b3, b4 = polynomial_constants()
    for name, third_u, third_r in [("reference", .60, 1.60), ("low leverage", -.10, 1.95),
                                   ("high leverage", .75, 1.50)]:
        for epsilon in [.025, .05, .10, .15, .20, .25]:
            u = np.r_[NOMINAL_U[:2], third_u]
            r = np.r_[NOMINAL_R[:2], third_r] * .20 / epsilon
            uv = uv_from_range(u, r, APERTURE)
            cubic, quartic = wavefront_gradients(uv, epsilon)
            s0 = weak_direction(cubic)
            c0 = b4 * ((quartic[1] - quartic[0]) @ s0) ** 2
            c1 = 2 * b3 * ((cubic[2] - cubic[0]) @ s0) ** 2
            ratio = (c0 / c1) * epsilon**2
            approximation = ratio / (2 + ratio)
            two = exact_information(X, uv[:2], [1.5, 1.5], epsilon)

            def gain(fraction):
                snr = [1.5 * (1 - fraction)] * 2 + [3 * fraction]
                return exact_information(X, uv, snr, epsilon) / two

            cap = next((p for p in np.geomspace(1e-8, .45, 121) if gain(p) >= 2), None)
            actual = np.nan if cap is None else brentq(lambda p: gain(p) - 2, 1e-12, cap)
            yield dict(
                geometry=name, epsilon=epsilon, c0=c0, c1=c1,
                predicted_fraction=approximation, exact_fraction=actual,
                gain_at_prediction=gain(approximation),
            )


def measure(errors, truth):
    if not np.all(np.isfinite(errors)):
        return np.nan, np.nan, 1
    angle = np.max(np.rad2deg(np.abs(np.arcsin(errors[:2, 0]) - np.arcsin(truth[:2, 0]))))
    distance = np.max(np.abs(range_from_uv(errors[:2], APERTURE) /
                             range_from_uv(truth[:2], APERTURE) - 1))
    return angle, distance, int(angle > 10 or distance > .5)


def draw_geometry(rng, candidates):
    u = np.r_[
        rng.uniform(-.55, -.15), rng.uniform(.15, .55), rng.uniform(-.8, .8, candidates)
    ]
    r = np.r_[rng.uniform(1.60, 2.35, 2), rng.uniform(1.6, 3.2, candidates)]
    return u, r


def choose_users(u, r, standard_u, standard_logrange, epsilon, preliminary_snr, impairments):
    sigma_u, sigma_logrange = impairments
    coarse_u = np.clip(u + sigma_u * standard_u, -.85, .85)
    coarse_r = r * np.exp(sigma_logrange * standard_logrange)
    coarse = uv_from_range(coarse_u, coarse_r, APERTURE)
    cubic, _ = wavefront_gradients(coarse, epsilon)
    s0 = weak_direction(cubic)
    transverse = np.abs((cubic[2:] - cubic[0]) @ s0)
    angle = np.min(np.abs(coarse_u[2:, None] - coarse_u[:2]), axis=1)
    exact = [
        exact_information(X, coarse[[0, 1, i]], preliminary_snr, epsilon)
        for i in range(2, len(coarse))
    ]
    return dict(angular=2 + int(np.argmax(angle)), cubic=2 + int(np.argmax(transverse)),
                exact_coarse=2 + int(np.argmax(exact)))


def selection_trials(n_trials, n_candidates, snr_db, pilot_fraction, seed):
    rng = np.random.default_rng(seed)
    epsilon = APERTURE / 1.8
    impairments = dict(coarse=(.035, .12), imprecise=(.08, .25))
    print(f"Selection test at {snr_db} dB and third fraction {pilot_fraction:g}", flush=True)
    total = 10 ** (snr_db / 10)
    pilot_snr = np.array([(1 - pilot_fraction) / 2] * 2 + [pilot_fraction]) * total
    for trial in range(n_trials):
        u, r = draw_geometry(rng, n_candidates)
        standard_u = rng.standard_normal(len(u))
        standard_logrange = rng.standard_normal(len(u))
        truth = uv_from_range(u, r, APERTURE)
        distance, _ = normalized_distance(X / APERTURE, truth)
        phase = -2 * np.pi * APERTURE / WAVELENGTH * distance
        phase += rng.uniform(-np.pi, np.pi, size=(len(X), 1))
        phase += rng.uniform(-np.pi, np.pi, size=(1, len(u)))
        signal = np.exp(1j * phase)
        noise = (rng.standard_normal(phase.shape) + 1j * rng.standard_normal(phase.shape)) / np.sqrt(2)
        pair_snr = [total / 2] * 2
        pair_info = exact_information(X, truth[:2], pair_snr, epsilon)
        pair_fit = estimate_geometry(signal[:, :2] + noise[:, :2] / np.sqrt(pair_snr),
                                     X, WAVELENGTH, pair_snr)
        pair_errors = measure(pair_fit, truth[:2])
        candidate_results = {}
        rindex = rng.integers(2, len(u))
        for prior, sigma in impairments.items():
            choices = choose_users(u, r, standard_u, standard_logrange, epsilon, pilot_snr, sigma)
            for rule, idx in dict(pair=-1, random=rindex, **choices).items():
                if idx == -1:
                    gain, errors = 1.0, pair_errors
                else:
                    if idx not in candidate_results:
                        ids = [0, 1, idx]
                        observation = signal[:, ids] + noise[:, ids] / np.sqrt(pilot_snr)
                        estimate = estimate_geometry(observation, X, WAVELENGTH, pilot_snr)
                        information = exact_information(X, truth[ids], pilot_snr, epsilon)
                        candidate_results[idx] = (information / pair_info, measure(estimate, truth[ids]))
                    gain, errors = candidate_results[idx]
                yield dict(
                    snr_db=snr_db, third_fraction=pilot_fraction, trial=trial, prior=prior,
                    rule=rule, third_index=idx, information_gain=gain,
                    angle_deg=errors[0], relative_range_error=errors[1], failed=errors[2],
                )


def selection_condition(arguments):
    return list(selection_trials(*arguments))


def write_csv(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=first)
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def selection_summary(input_path):
    groups = {}
    for row in csv.DictReader(input_path.open()):
        key = f"{row['snr_db']}|{row['third_fraction']}|{row['prior']}"
        groups.setdefault(key, {}).setdefault(row["rule"], []).append(row)
    rng = np.random.default_rng(4442)
    summary = {}
    for key, rule_groups in groups.items():
        ref = np.array([float(row["failed"]) for row in rule_groups["angular"]])
        samples = rng.integers(0, len(ref), size=(2500, len(ref)))
        subgroup = {}
        for rule, rows in rule_groups.items():
            fail = np.array([float(row["failed"]) for row in rows])
            difference = (fail - ref)[samples].mean(axis=1)
            improves = int(np.sum(fail < ref))
            worsens = int(np.sum(fail > ref))
            discordant = improves + worsens
            subgroup[rule] = dict(
                trials=len(rows),
                fails=int(fail.sum()),
                median_angle=float(np.nanmedian([float(row["angle_deg"]) for row in rows])),
                median_range=float(np.nanmedian([float(row["relative_range_error"]) for row in rows])),
                median_information_gain_db=float(np.median(
                    10 * np.log10([float(row["information_gain"]) for row in rows])
                )),
                failure_difference_vs_angular=float(np.mean(fail - ref)),
                paired_bootstrap_95=np.percentile(difference, [2.5, 97.5]).tolist(),
                improves_vs_angular=improves,
                worsens_vs_angular=worsens,
                exact_p_vs_angular=float(binomtest(improves, discordant).pvalue) if discordant else 1.0,
            )
        summary[key] = subgroup
    for subgroup in summary.values():
        cubic = subgroup["cubic"]
        cubic["bonferroni_p_over_conditions"] = min(1.0, len(summary) * cubic["exact_p_vs_angular"])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=480)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--crossover-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.trials < 1 or args.candidates < 2 or args.jobs < 1:
        parser.error("require at least one trial, two candidates, and one process")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "pilot_crossover.csv", crossover_rows())
    if not args.crossover_only:
        path = args.output_dir / "pilot_selection.csv"
        conditions = [
            (args.trials, args.candidates, db, fraction, seed)
            for db, fraction, seed in [(25, .08, 1227), (30, .04, 2127), (30, .12, 2712)]
        ]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            write_csv(path, (row for group in pool.map(selection_condition, conditions) for row in group))
        output = selection_summary(path)
        (args.output_dir / "pilot_selection.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
