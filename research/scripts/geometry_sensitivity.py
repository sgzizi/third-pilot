"""Test a third pilot near cubic degeneracy in fixed, paired geometries."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from localization_budget import coadd, fit_slots, physical_error, paired_p90
from nearfield import fisher_common, range_from_uv, uv_from_range
from pilot_selection import wavefront_gradients, weak_direction
from run_experiments import raw_observation
from target_transfer import BoundedTargetSearch, chain_estimate, localization_error
from validation_suite import APERTURE, K_D, RESULTS, WAVELENGTH, X


SEED = 8824741
RADIUS = 1.6
CALIBRATION_DB = 42
TARGET_DB = 25
EPSILON = APERTURE / RADIUS
OFFSETS = (0., .005, .02, .06, .13, .26, .46)
TRACKS = ("broadside", "oblique")
TARGET_SEARCH = None


def initialize():
    global TARGET_SEARCH
    TARGET_SEARCH = BoundedTargetSearch()


def cubic_rows(normalized_uv):
    gradients, _ = wavefront_gradients(normalized_uv, 1.)
    return gradients[1:] - gradients[:1], weak_direction(gradients)


@lru_cache(maxsize=None)
def layout(track, offset):
    if track == "broadside":
        return np.array([[0, .50], [0, .35], [offset, .43]])

    def cubic_projection(u3):
        positions = np.array([[-.4, .42], [.4, .30], [u3, .34]])
        rows, weak = cubic_rows(positions)
        return rows[-1] @ weak

    center = brentq(cubic_projection, .2, .4, xtol=1e-15)
    return np.array([[-.4, .42], [.4, .30], [center - offset, .34]])


def information(normalized_uv, epsilon, powers):
    uv = normalized_uv * [1., epsilon]
    jac = fisher_common(X, WAVELENGTH, uv, powers, epsilon)
    return np.linalg.svd(jac, compute_uv=False)[-1] ** 2


def geometry_metrics(track, offset):
    positions = layout(track, offset)
    rows, weak = cubic_rows(positions)
    leverage = abs(rows[-1] @ weak)
    condition = np.linalg.cond(rows) if offset else None
    pair = information(positions[:2], EPSILON, [.5, .5])
    third = information(positions, EPSILON, [1/3] * 3)
    ratios = {}
    for count in (2, 3):
        powers = np.full(count, 1 / count)
        values = [information(positions[:count], e, powers) / K_D**2 for e in (.04, .02, .01, .005)]
        ratios[f"pilot_{count}"] = dict(
            normalized_information=values, last_dyadic_exponent=np.log2(values[-2] / values[-1]))
    return dict(track=track, offset=offset, u3=positions[2, 0],
                r3_m=range_from_uv(positions[2] * [1, EPSILON], APERTURE),
                cubic_condition_number=condition, cubic_leverage=leverage,
                information_ratio=third / pair, range_scaling=ratios)


def replay_repeats(slots, noise, powers):
    estimates = {}
    first_two = slots[:, :2] + noise[:, :2] / np.sqrt(powers[:2])
    for user in (0, 1):
        third = slots[:, 3 + user] + noise[:, 3 + user] / np.sqrt(powers[2])
        combined = first_two.copy()
        combined[:, user] = coadd(first_two[:, user], third, powers[user], powers[2])
        combined_powers = powers[:2].copy()
        combined_powers[user] += powers[2]
        geometry = fit_slots(combined, combined_powers)
        raw = np.column_stack((first_two, third))
        correction = chain_estimate(raw, geometry[[0, 1, user]], powers)
        estimates[f"repeat_{user + 1}"] = geometry, correction
    return estimates, first_two


def run_batch(task):
    track, first, count = task
    rows = []
    powers = np.full(3, 10 ** (CALIBRATION_DB / 10) / 3)
    target_scale = 10 ** (-TARGET_DB / 20)
    for trial in range(first, first + count):
        target_rng = np.random.default_rng(np.random.SeedSequence([SEED, trial, 0]))
        target = uv_from_range(target_rng.uniform(-.65, .65), target_rng.uniform(1.45, 3.0), APERTURE)
        target_pilot = None
        estimates = {}
        for offset in OFFSETS:
            calibration = layout(track, offset) * [1., EPSILON]
            all_users = np.vstack((calibration[[0, 1, 2, 0, 1]], target))
            paired_rng = np.random.default_rng(np.random.SeedSequence([SEED, trial, 1]))
            slots, noise = raw_observation(paired_rng, X, all_users)
            if target_pilot is None:
                repeats, first_two = replay_repeats(slots, noise, powers)
                estimates.update({(name, None): entry for name, entry in repeats.items()})
                target_pilot = slots[:, -1] + target_scale * noise[:, -1]
            third = slots[:, 2] + noise[:, 2] / np.sqrt(powers[2])
            data = np.column_stack((first_two, third))
            geometry = fit_slots(data, powers)
            estimates["distinct", offset] = geometry, chain_estimate(data, geometry, powers)
        valid = [key for key, (_, chain) in estimates.items() if chain is not None]
        corrected = np.column_stack([target_pilot * estimates[key][1].conj() for key in valid])
        target_fits = dict(zip(valid, TARGET_SEARCH.estimate(corrected)))
        for (method, offset), (geometry, _) in estimates.items():
            calibration = layout(track, offset or 0.) * [1., EPSILON]
            first_pair = physical_error(geometry, calibration)[0]
            fit = target_fits.get((method, offset))
            pos = localization_error(fit, target)[0] if fit is not None else np.inf
            rows.append(dict(track=track, trial=trial, offset=offset, method=method,
                             first_pair_worst_m=first_pair, target_error_m=pos))
    print(f"{track}: completed scenes {first}–{first + count}", flush=True)
    return rows


def summaries(rows):
    results = {}
    rng = np.random.default_rng(SEED + 1)
    for track in TRACKS:
        subset = [row for row in rows if row["track"] == track]
        groups = []
        repeat = [[row for row in subset if row["method"] == f"repeat_{user}"] for user in (1, 2)]
        for offset in OFFSETS:
            distinct = [row for row in subset if row["offset"] == offset]
            comparison = geometry_metrics(track, offset)
            for metric in ("first_pair_worst_m", "target_error_m"):
                paired = sorted(distinct, key=lambda row: row["trial"])
                values = np.array([row[metric] for row in paired])
                same = [np.array([row[metric] for row in sorted(group, key=lambda row: row["trial"])])
                        for group in repeat]
                if not np.all(np.isfinite(np.r_[values, *same])):
                    raise RuntimeError("Unexpected non-finite geometry or position estimate")
                comparison[metric] = dict(
                    distinct_p50_p90=np.quantile(values, [.5, .9]).tolist(),
                    repeats_p90=[float(np.quantile(a, .9)) for a in same],
                    paired_reductions=[paired_p90(a, values, rng) for a in same],
                )
            groups.append(comparison)
        results[track] = groups
    return results


def verify():
    for track in TRACKS:
        assert geometry_metrics(track, 0.)["cubic_leverage"] < 1e-12
        slopes = [geometry_metrics(track, offset)["range_scaling"]["pilot_3"]["last_dyadic_exponent"]
                  for offset in (0., .26)]
        np.testing.assert_allclose(slopes, [6., 4.], atol=.015)
        for angle_order, power_order in ((.5, 0), (1, 0), (.5, 1)):
            values = [information(layout(track, .22 * e**angle_order), e, [1., .7, .8 * e**power_order])
                      for e in (.005, .0025)]
            exponent = min(6., 4. + 2. * angle_order + power_order)
            np.testing.assert_allclose(np.log2(values[0] / values[1]), exponent, atol=.03)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=256)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output", type=Path, default=RESULTS / "geometry_sensitivity")
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    verify()
    if args.checks_only:
        return
    if args.trials < 8 or args.jobs < 1:
        parser.error("At least eight trials and one worker are required")
    width = max(1, min(32, args.trials // 4))
    tasks = [(track, start, min(width, args.trials - start))
             for track in TRACKS for start in range(0, args.trials, width)]
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize) as pool:
        rows = [row for batch in pool.map(run_batch, tasks) for row in batch]
    result = dict(
        paired_scenes_each_track=args.trials, reference_radius_m=RADIUS, total_calibration_db=CALIBRATION_DB,
        held_out_target_db=TARGET_DB, calibration_slot_powers="equal thirds for each method",
        rng_seed=SEED, epsilon_for_empirical_runs=EPSILON, epsilon_for_scaling=[.04, .02, .01, .005],
        normalized_coordinates={track: layout(track, 0.).tolist() for track in TRACKS},
        conditions=summaries(rows),
    )
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
