"""Compare the practical near-field solver with truth-seeded, true-winding GLS."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from nearfield import (
    center_rows,
    estimate_geometry,
    range_from_uv,
    reference_contrasts,
    relative_prediction,
    uv_from_range,
)
from run_experiments import APERTURE, NOMINAL_R, NOMINAL_U, WAVELENGTH, raw_observation


SEED = 261125
ELEMENTS = 129
SNR_DB = (15, 20, 25, 30, 33)
ANGLE_LIMIT = 10.0
RANGE_LIMIT = 0.5
U_MAX = 0.88
V_BOUNDS = (0.012, 0.23)
OUTPUT = Path(__file__).resolve().parents[1] / "results" / "oracle_diagnostic.json"


def true_winding(pilot, clean, prediction):
    # The oracle uses the noiseless contrast only to assign integer windings.
    observed_phase = np.angle(pilot[:, 1:] * pilot[:, :1].conj())
    clean_phase = clean[:, 1:] * clean[:, :1].conj()
    offset = np.angle(np.mean(clean_phase * np.exp(-1j * prediction), axis=0))
    winding = np.rint((prediction + offset - observed_phase) / (2 * np.pi))
    return observed_phase + (2 * np.pi) * winding


def estimate_with_oracle(pilot, clean, x, truth, snr):
    count = len(truth)
    prediction, _ = relative_prediction(x, WAVELENGTH, truth)
    whiten = reference_contrasts(snr)
    target = center_rows(true_winding(pilot, clean, prediction)) @ whiten.T

    def residual(uv):
        modeled, _ = relative_prediction(x, WAVELENGTH, uv.reshape(count, 2))
        return (modeled @ whiten.T - target).ravel()

    def derivative(uv):
        _, jac = relative_prediction(x, WAVELENGTH, uv.reshape(count, 2))
        return np.einsum("ij,mjkb->mikb", whiten, jac).reshape(-1, 2 * count)

    result = least_squares(
        residual,
        truth.ravel(),
        jac=derivative,
        bounds=(np.tile([-U_MAX, V_BOUNDS[0]], count), np.tile([U_MAX, V_BOUNDS[1]], count)),
        max_nfev=70,
        ftol=1e-8,
    )
    return result.x.reshape(count, 2)


def score(estimate):
    if not np.all(np.isfinite(estimate)):
        return False, None, None
    angle = np.rad2deg(np.arcsin(estimate[:2, 0]) - np.arcsin(NOMINAL_U[:2]))
    relative_range = range_from_uv(estimate[:2], APERTURE) / NOMINAL_R[:2] - 1
    worst_angle = float(np.max(np.abs(angle)))
    worst_range = float(np.max(np.abs(relative_range)))
    return worst_angle <= ANGLE_LIMIT and worst_range <= RANGE_LIMIT, worst_angle, worst_range


def summarise(scores):
    valid = [values[1:] for values in scores if values[1] is not None]
    median = np.median(valid, axis=0).tolist() if valid else [None, None]
    successes = sum(values[0] for values in scores)
    return {
        "successes": successes,
        "failures": len(scores) - successes,
        "valid": len(valid),
        "median_worst_angle_deg": median[0],
        "median_worst_relative_range_error": median[1],
    }


def run(trials):
    x = np.linspace(-APERTURE / 2, APERTURE / 2, ELEMENTS)
    uv = uv_from_range(NOMINAL_U, NOMINAL_R, APERTURE)
    rng = np.random.default_rng(SEED)
    conditions = []
    for db in SNR_DB:
        total_snr = 10 ** (db / 10)
        scores = {count: ([], []) for count in (2, 3)}
        for _ in range(trials):
            signal, noise = raw_observation(rng, x, uv)
            for count, (practical_scores, oracle_scores) in scores.items():
                snr = np.full(count, total_snr / count)
                clean = signal[:, :count]
                pilot = clean + noise[:, :count] / np.sqrt(snr)
                practical = estimate_geometry(pilot, x, WAVELENGTH, snr, u_max=U_MAX, v_bounds=V_BOUNDS)
                oracle = estimate_with_oracle(pilot, clean, x, uv[:count], snr)
                practical_scores.append(score(practical))
                oracle_scores.append(score(oracle))
        for count, (practical_scores, oracle_scores) in scores.items():
            conditions.append({
                "total_snr_db": db,
                "users": count,
                "practical": summarise(practical_scores),
                "oracle": summarise(oracle_scores),
                "oracle_only_success": sum(not p[0] and o[0] for p, o in zip(practical_scores, oracle_scores)),
                "practical_only_success": sum(p[0] and not o[0] for p, o in zip(practical_scores, oracle_scores)),
            })
    return {
        "seed": SEED,
        "trials_per_condition": trials,
        "elements": ELEMENTS,
        "aperture_m": APERTURE,
        "wavelength_m": WAVELENGTH,
        "truth_u": NOMINAL_U.tolist(),
        "truth_range_m": NOMINAL_R.tolist(),
        "u_max": U_MAX,
        "v_bounds": list(V_BOUNDS),
        "success_limits": {"angle_deg": ANGLE_LIMIT, "relative_range_error": RANGE_LIMIT},
        "scored_users": [1, 2],
        "median_population": "finite estimates",
        "oracle_scope": (
            "Known geometry initializes exact GLS and, together with the noiseless pilot phase, selects "
            "integer windings for the original noisy phases. Both methods apply the same centering, "
            "whitening, parameter bounds and least-squares tolerances."
        ),
        "conditions": conditions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=65)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    result = run(args.trials)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
