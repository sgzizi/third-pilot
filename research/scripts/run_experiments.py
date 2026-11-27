"""Reproduce phase-only information and paired Monte Carlo experiments."""

import argparse
import csv
from pathlib import Path

import numpy as np

from nearfield import (
    estimate_geometry,
    fisher_common,
    normalized_distance,
    range_from_uv,
    reference_contrasts,
    relative_prediction,
    uv_from_range,
)


RESULTS = Path(__file__).resolve().parents[1] / "results"
WAVELENGTH = 0.005
APERTURE = 0.32
NOMINAL_U = np.array([-0.4, 0.4, 0.6])
NOMINAL_R = np.array([1.6, 2.24, 1.6])


def geometry_leverage(uv, epsilon):
    """Determinant of the two common-shift cubic gradients."""
    u, v = uv.T
    w = v / epsilon
    gradient = np.column_stack(
        [2 * (1 + u**2) * w**2 / (1 - u**2) ** 2, 4 * u * w / (1 - u**2)]
    )
    return abs(np.linalg.det(gradient[1:] - gradient[0]))


def exact_information(x, uv, snr, epsilon):
    jacobian = fisher_common(x, WAVELENGTH, uv, snr, epsilon)
    singular = np.linalg.svd(jacobian, compute_uv=False)[-1]
    k_d = 2 * np.pi * np.ptp(x) / WAVELENGTH
    return (singular / k_d) ** 2


def information_cases():
    x = np.linspace(-APERTURE / 2, APERTURE / 2, 129)
    exponents = [0, 1, 2, 3]
    for epsilon in np.geomspace(0.004, 0.25, 28):
        uv = uv_from_range(NOMINAL_U, NOMINAL_R * (0.2 / epsilon), APERTURE)
        yield dict(
            experiment="range",
            epsilon=epsilon,
            curve="two users",
            value=exact_information(x, uv[:2], [1, 1], epsilon),
        )
        for exponent in exponents:
            yield dict(
                experiment="range",
                epsilon=epsilon,
                curve=f"third SNR = epsilon^{exponent}",
                value=exact_information(x, uv, [1, 1, epsilon**exponent], epsilon),
            )
    for epsilon in [0.05, 0.10, 0.20]:
        uv = uv_from_range(NOMINAL_U, NOMINAL_R * (0.2 / epsilon), APERTURE)
        base = exact_information(x, uv[:2], [1.5, 1.5], epsilon)
        for fraction in np.geomspace(0.00005, 1 / 3, 32):
            snr = [1.5 * (1 - fraction)] * 2 + [3 * fraction]
            yield dict(
                experiment="power",
                epsilon=epsilon,
                curve=f"{epsilon:g}",
                pilot_fraction=fraction,
                value=exact_information(x, uv, snr, epsilon) / base,
            )
    for u in np.linspace(-0.82, 0.82, 39):
        for r in np.linspace(1.15, 3.2, 31):
            uv = uv_from_range([*NOMINAL_U[:2], u], [*NOMINAL_R[:2], r], APERTURE)
            value = exact_information(x, uv, [1, 1, 1], 0.20)
            yield dict(
                experiment="geometry",
                epsilon=0.20,
                curve="third geometry",
                third_u=u,
                third_range=r,
                cubic_leverage=geometry_leverage(uv, .20),
                value=value,
            )


def verify_invariants():
    rng = np.random.default_rng(140)
    uv = uv_from_range(NOMINAL_U, NOMINAL_R, APERTURE)
    for elements in [129, 257]:
        x = np.linspace(-APERTURE / 2, APERTURE / 2, elements)
        dist, derivative = normalized_distance(x / APERTURE, uv)
        r = range_from_uv(uv, APERTURE)
        exact = np.sqrt(r**2 - 2 * r * NOMINAL_U * x[:, None] + x[:, None] ** 2)
        np.testing.assert_allclose(dist, (exact - r) / APERTURE, atol=3e-15)
        for column in range(2):
            step = np.zeros_like(uv)
            step[:, column] = 1e-6
            left = normalized_distance(x / APERTURE, uv - step)[0]
            right = normalized_distance(x / APERTURE, uv + step)[0]
            np.testing.assert_allclose(derivative[..., column], (right - left) / 2e-6, atol=1e-9)
        chain = rng.uniform(-np.pi, np.pi, (elements, 1))
        user = rng.uniform(-np.pi, np.pi, (1, 3))
        pilot = np.exp(1j * (-2 * np.pi * APERTURE * dist / WAVELENGTH + chain + user))
        for count in [2, 3]:
            estimate = estimate_geometry(pilot[:, :count], x, WAVELENGTH, [100] * count)
            np.testing.assert_allclose(estimate, uv[:count], atol=1e-7)
    verify_fisher_projection()


def verify_fisher_projection():
    """Compare explicit Gaussian score profiling with the contrast information."""
    rng = np.random.default_rng(7182)
    m, k = 17, 3
    x = np.linspace(-APERTURE / 2, APERTURE / 2, m)
    snr = np.array([3., 4., .3])
    uv = uv_from_range(NOMINAL_U, NOMINAL_R, APERTURE)
    _, derivative = normalized_distance(x / APERTURE, uv)
    mu = np.exp(1j * rng.uniform(-np.pi, np.pi, m * k))
    score = (1j * mu * np.sqrt(2 * np.tile(snr, m)))[:, None]
    sensor = np.repeat(np.arange(m), k)
    users = np.tile(np.arange(k), m)
    incidence = np.column_stack([np.eye(m)[sensor], np.eye(k)[users, 1:]])
    phase_derivative = np.zeros((m * k, 2 * k))
    for user in range(k):
        phase_derivative[users == user, 2 * user:2 * user + 2] = derivative[:, user]
    phase_derivative *= -(2 * np.pi * APERTURE / WAVELENGTH)
    cartesian = lambda matrix: np.concatenate([matrix.real, matrix.imag], axis=0)
    radial = (mu * np.sqrt(2 * np.tile(snr, m)))[:, None] * np.eye(m * k)
    nuisance = cartesian(np.column_stack([score * incidence, radial]))
    q, _ = np.linalg.qr(nuisance, mode="reduced")
    raw = cartesian(score * phase_derivative)
    raw -= q @ (q.T @ raw)
    jacobian = relative_prediction(x, WAVELENGTH, uv)[1]
    whitened = np.einsum("ij,mjkb->mikb", reference_contrasts(snr), jacobian)
    contrast = whitened.reshape(-1, 2 * k)
    np.testing.assert_allclose(raw.T @ raw, contrast.T @ contrast, rtol=1e-11, atol=1e-9)

    for u, exponent, three in [(NOMINAL_U, 6, False), (NOMINAL_U, 4, True),
                               (np.zeros(3), 6, True)]:
        info = []
        for epsilon in [.015, .0075]:
            geometry = uv_from_range(u, NOMINAL_R * (.2 / epsilon), APERTURE)
            count = 3 if three else 2
            info.append(exact_information(x, geometry[:count], [1] * count, epsilon))
        np.testing.assert_allclose(np.log2(info[0] / info[1]), exponent, atol=.02)


def raw_observation(rng, x, uv):
    dist, _ = normalized_distance(x / APERTURE, uv)
    phase = -2 * np.pi * APERTURE * dist / WAVELENGTH
    phase += rng.uniform(-np.pi, np.pi, (len(x), 1))
    phase += rng.uniform(-np.pi, np.pi, (1, len(uv)))
    noise = (rng.standard_normal(phase.shape) + 1j * rng.standard_normal(phase.shape)) / np.sqrt(2)
    return np.exp(1j * phase), noise


def monte_carlo(trials):
    rng = np.random.default_rng(261125)
    cases = [
        ("snr", elements, db, (1 / 3,)) for elements in (129, 257) for db in (15, 20, 25, 30, 33)
    ]
    cases += [("power", 129, 30, (0.001, 0.005, 0.025, 0.10, 1 / 3))]
    cases += [("random geometry", 129, db, (1 / 3,)) for db in (25, 30, 33)]
    for axis, elements, db, fractions in cases:
        total_snr = 10 ** (db / 10)
        x = np.linspace(-APERTURE / 2, APERTURE / 2, elements)
        print(f"{axis}: {elements} elements and {db} dB", flush=True)
        for trial in range(trials):
            u, r = NOMINAL_U.copy(), NOMINAL_R.copy()
            if axis == "random geometry":
                u = rng.uniform(-.78, .78, 3)
                r = rng.uniform(1.25, 2.65, 3)
            uv = uv_from_range(u, r, APERTURE)
            signal, noise = raw_observation(rng, x, uv)
            leverage = geometry_leverage(uv, 0.20)
            for fraction in (0.0, *fractions):
                count = 3 if fraction else 2
                snr = np.array([(1 - fraction) / 2] * 2 + ([fraction] if fraction else [])) * total_snr
                pilot = signal[:, :count] + noise[:, :count] / np.sqrt(snr)
                uv_est = estimate_geometry(pilot, x, WAVELENGTH, snr)
                angle_err = np.rad2deg(np.arcsin(uv_est[:2, 0]) - np.arcsin(u[:2]))
                range_err = range_from_uv(uv_est[:2], APERTURE) / r[:2] - 1
                failure = (
                    not np.all(np.isfinite(uv_est))
                    or np.max(abs(angle_err)) > 10
                    or np.max(abs(range_err)) > 0.5
                )
                yield dict(
                    experiment=axis,
                    elements=elements,
                    snr_db=db,
                    trial=trial,
                    pilot_fraction=fraction,
                    cubic_leverage=leverage,
                    u1=u[0], u2=u[1], u3=u[2],
                    r1=r[0], r2=r[1], r3=r[2],
                    angle_error1=angle_err[0], angle_error2=angle_err[1],
                    relative_range_error1=range_err[0], relative_range_error2=range_err[1],
                    failed=int(failure),
                )


def save_rows(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=65)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    if args.trials <= 0:
        parser.error("--trials must be positive")
    verify_invariants()
    if args.checks_only:
        return
    RESULTS.mkdir(exist_ok=True)
    save_rows(
        RESULTS / "information.csv", information_cases(),
        ["experiment", "epsilon", "curve", "pilot_fraction", "third_u", "third_range",
         "cubic_leverage", "value"],
    )
    save_rows(
        RESULTS / "monte_carlo.csv", monte_carlo(args.trials),
        ["experiment", "elements", "snr_db", "trial", "pilot_fraction", "cubic_leverage",
         "u1", "u2", "u3", "r1", "r2", "r3", "angle_error1", "angle_error2",
         "relative_range_error1", "relative_range_error2", "failed"],
    )


if __name__ == "__main__":
    main()
