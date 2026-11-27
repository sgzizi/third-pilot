"""Phase-only spherical-wave geometry and calibration-invariant estimation."""

from itertools import product

import numpy as np
from scipy.optimize import least_squares


def range_from_uv(uv, aperture):
    """Convert [u, v] coordinates to distances from the array center."""
    uv = np.asarray(uv)
    return aperture * (1 - uv[..., 0] ** 2) / (2 * uv[..., 1])


def uv_from_range(u, r, aperture):
    u, r = np.asarray(u), np.asarray(r)
    return np.stack([u, aperture * (1 - u**2) / (2 * r)], axis=-1)


def normalized_distance(z, uv):
    """Return (range at each element - center range)/D and its [u, v] Jacobian."""
    u, v = np.asarray(uv).T
    inverse_range = 2 * v / (1 - u**2)
    derivative_s = np.stack(
        [2 * u * inverse_range / (1 - u**2), 2 / (1 - u**2)], axis=-1
    )
    z = np.asarray(z)[:, None]
    numerator = inverse_range * z**2 - 2 * u * z
    root = np.sqrt(1 + inverse_range * numerator)
    distance = numerator / (root + 1)
    d_numerator = z[..., None] ** 2 * derivative_s
    d_numerator[..., 0] -= 2 * z
    d_root = (
        d_numerator * inverse_range[:, None] + numerator[..., None] * derivative_s
    ) / (2 * root[..., None])
    derivative = (d_numerator - distance[..., None] * d_root) / (root + 1)[..., None]
    return distance, derivative


def reference_contrasts(snr):
    """Whiten reference-pilot phase differences, accounting for shared noise."""
    snr = np.asarray(snr)
    cov = np.diag(1 / (2 * snr[1:])) + 1 / (2 * snr[0])
    return np.linalg.solve(np.linalg.cholesky(cov), np.eye(len(snr) - 1))


def center_rows(values):
    return values - values.mean(axis=0)


def contrast_jacobian(jac):
    block = np.zeros((jac.shape[0], jac.shape[1] - 1, jac.shape[1], 2))
    block[:, :, 0] = -jac[:, :1]
    for j in range(1, jac.shape[1]):
        block[:, j - 1, j] = jac[:, j]
    return center_rows(block)


def relative_prediction(x, wavelength, uv):
    aperture = np.ptp(x)
    scale = -(2 * np.pi / wavelength) * aperture
    distance, jac = normalized_distance(x / aperture, uv)
    phase = center_rows(distances_to_contrasts(distance)) * scale
    return phase, contrast_jacobian(jac) * scale


def spreading_prediction(z, uv):
    """Centered log-magnitude ratios for spherical 1/d propagation."""
    distance, derivative = normalized_distance(z, uv)
    u, v = uv.T
    inverse_range = 2 * v / (1 - u**2)
    inverse_derivative = np.column_stack((2 * u * inverse_range / (1 - u**2), 2 / (1 - u**2)))
    offset = inverse_range * distance
    log_amplitude = -np.log1p(offset)
    log_derivative = -(inverse_range[:, None] * derivative + distance[..., None] * inverse_derivative)
    log_derivative /= (1 + offset)[..., None]
    return center_rows(distances_to_contrasts(log_amplitude)), contrast_jacobian(log_derivative)


def distances_to_contrasts(distance):
    return distance[:, 1:] - distance[:, :1]


def fisher_common(x, wavelength, uv, snr, epsilon):
    """Return the efficient Jacobian for a common shift in [u, w=v/epsilon]."""
    _, jac = relative_prediction(x, wavelength, uv)
    jac[..., 1] *= epsilon
    whiten = reference_contrasts(snr)
    jac = np.einsum("ij,mjkb->mikb", whiten, jac)
    common = jac.sum(axis=2).reshape(-1, 2)
    relative = jac[:, :, 1:].reshape(len(common), -1)
    q, _ = np.linalg.qr(relative, mode="reduced")
    return common - q @ (q.T @ common)


def observe_los(rng, x, wavelength, uv, snr):
    """Simulate unit-magnitude spherical phases with unknown chain/user phases."""
    channels, _ = normalized_distance(x / np.ptp(x), uv)
    phase = -(2 * np.pi / wavelength) * np.ptp(x) * channels
    phase += rng.uniform(-np.pi, np.pi, size=(len(x), 1))
    phase += rng.uniform(-np.pi, np.pi, size=(1, len(uv)))
    noise = rng.standard_normal(phase.shape) + 1j * rng.standard_normal(phase.shape)
    return np.exp(1j * phase) + noise / np.sqrt(2 * np.asarray(snr))


def estimate_geometry(
    pilots, x, wavelength, snr, *, u_max=0.88, v_bounds=(0.012, 0.23), range_bounds=None,
    spreading=False, unwrapped_contrasts=None
):
    """Estimate [u, v] on a ULA, allowing externally fixed windings for diagnostics."""
    count = pilots.shape[1]
    aperture = np.ptp(x)
    k_d = (2 * np.pi / wavelength) * aperture
    sensor = np.arange(len(x), dtype=float)
    sensor -= sensor.mean()
    products = pilots[:, 1:] * pilots[:, :1].conj()
    unit = np.exp(1j * np.angle(products))
    if unwrapped_contrasts is None:
        lag = np.angle(np.sum(unit[1:] * unit[:-1].conj(), axis=0))
        demodulated = np.angle(unit * np.exp(-1j * sensor[:, None] * lag))
        phase = np.unwrap(demodulated, axis=0) + sensor[:, None] * lag
    else:
        phase = np.asarray(unwrapped_contrasts)
        if phase.shape != products.shape or not np.all(np.isfinite(phase)):
            raise ValueError("Unwrapped contrasts must be finite and match the pilot contrasts")
    design = np.polynomial.polynomial.polyvander(x / aperture, min(5, len(x) - 1))
    coef = np.linalg.lstsq(design, phase, rcond=None)[0]
    relative_u = coef[1] / k_d
    relative_v = np.r_[0.0, -coef[2] / k_d]
    period = wavelength / np.mean(np.diff(x))
    whiten = reference_contrasts(snr)
    if spreading:
        log_amplitude = np.log(np.maximum(np.abs(pilots), np.finfo(float).tiny))
        amplitude_target = center_rows(distances_to_contrasts(log_amplitude)) @ whiten.T
    search_bounds = v_bounds if range_bounds is None else np.log(range_bounds)
    lower = np.tile([-u_max, search_bounds[0]], count)
    upper = np.tile([u_max, search_bounds[1]], count)
    if unwrapped_contrasts is None:
        feasible_aliases = [
            [n for n in range(-2, 3) if abs(value + period * n) <= 2 * u_max + 0.09]
            for value in relative_u
        ]
    else:
        feasible_aliases = [(0,)] * (count - 1)
    best = None

    def coordinates(parameters):
        points = parameters.reshape(count, 2)
        if range_bounds is None:
            return points
        return uv_from_range(points[:, 0], np.exp(points[:, 1]), aperture)

    for shifts in product(*feasible_aliases):
        du = np.r_[0.0, relative_u + period * np.asarray(shifts)]
        if np.ptp(du) > 2 * u_max + 0.09:
            continue
        target = center_rows(phase + (2 * np.pi) * sensor[:, None] * shifts)
        target = target @ whiten.T

        def residual(parameters):
            positions = coordinates(parameters)
            prediction, _ = relative_prediction(x, wavelength, positions)
            error = (prediction @ whiten.T - target).ravel()
            if spreading:
                amplitude, _ = spreading_prediction(x / aperture, positions)
                return np.r_[error, (amplitude @ whiten.T - amplitude_target).ravel()]
            return error

        def derivative(parameters):
            positions = coordinates(parameters)
            _, jac = relative_prediction(x, wavelength, positions)
            if spreading:
                _, amplitude_jac = spreading_prediction(x / aperture, positions)
                jac = np.concatenate((jac, amplitude_jac))
            if range_bounds is not None:
                u, v = positions.T
                jac[..., 0] -= jac[..., 1] * (2 * u * v / (1 - u**2))
                jac[..., 1] *= -v
            return np.einsum("ij,mjkb->mikb", whiten, jac).reshape(-1, 2 * count)

        lo_u, hi_u = -u_max - min(du), u_max - max(du)
        lo_v, hi_v = v_bounds[0] - min(relative_v), v_bounds[1] - max(relative_v)
        u_starts = np.linspace(lo_u, hi_u, 5)[1:-1] if lo_u <= hi_u else [(lo_u + hi_u) / 2]
        v_starts = np.linspace(lo_v, hi_v, 5)[1:-1] if lo_v <= hi_v else [(lo_v + hi_v) / 2]
        for u_start, v_start in product(u_starts, v_starts):
            start = np.column_stack([u_start + du, v_start + relative_v])
            if range_bounds is not None:
                start[:, 0] = np.clip(start[:, 0], -u_max, u_max)
                start[:, 1] = np.clip(start[:, 1], *v_bounds)
                start[:, 1] = np.log(range_from_uv(start, aperture))
            start = start.ravel()
            start = np.clip(start, lower + 1e-8, upper - 1e-8)
            sol = least_squares(
                residual,
                start,
                jac=derivative,
                bounds=(lower, upper),
                max_nfev=70,
                ftol=1e-8,
            )
            positions = coordinates(sol.x)
            fitted, _ = relative_prediction(x, wavelength, positions)
            agreement = np.abs(np.mean(unit * np.exp(-1j * fitted), axis=0))
            score = np.average(1 - agreement, weights=snr[1:])
            if spreading:
                # Branches are ranked with the same phase and amplitude weights as the fit.
                amplitude, _ = spreading_prediction(x / aperture, positions)
                score = (2 * np.dot(1 - agreement, np.sum(whiten**2, axis=0))
                         + np.mean(np.sum((amplitude @ whiten.T - amplitude_target)**2, axis=1)))
            if best is None or score < best[0]:
                best = (score, positions)
    if best is None:
        return np.full((count, 2), np.nan)
    return best[1]
