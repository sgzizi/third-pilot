"""Summarize the experiment CSVs and generate two-column manuscript figures."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import offset_copy
import numpy as np


RESEARCH = Path(__file__).resolve().parents[1]
COLORS = ["#242424", "#0072B2", "#D55E00", "#009E73", "#6A51A3"]


def load(name, results_dir=RESEARCH / "results"):
    with (results_dir / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.linewidth": 0.65,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "figure.dpi": 160,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def save(figure, name, folder=RESEARCH / "figures", *, preview=False):
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / f"{name}.pdf")
    if preview:
        figure.savefig(folder / f"{name}.png", dpi=300)
    plt.close(figure)


def three_axes(figsize=(7.05, 1.92)):
    fig, axs = plt.subplots(1, 3, figsize=figsize, layout="constrained")
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axs


def paper_panels(titles):
    """A vector-figure layout sized for the letter's 6.5-inch text area."""
    style()
    plt.rcParams.update({
        "axes.labelsize": 7.6, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
        "legend.fontsize": 6.5, "axes.labelcolor": "#20262d",
        "xtick.color": "#343b44", "ytick.color": "#343b44",
        "mathtext.fontset": "stix",
    })
    figure, axes = plt.subplots(1, 3, figsize=(6.52, 1.98))
    figure.subplots_adjust(left=.076, right=.995, bottom=.23, top=.75, wspace=.37)
    for letter, title, axis in zip("abc", titles, axes):
        axis.set_title(f"({letter})  {title}", loc="left", fontsize=7.6, pad=26,
                       color="#20262d", fontweight="semibold")
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#64707a")
        axis.tick_params(direction="out", length=2.6, width=.6)
        axis.grid(axis="y", color="#dce2e8", linewidth=.45)
        axis.set_axisbelow(True)
    return figure, axes


def panel_legend(axis, *, columns, handles=None):
    """Place a compact legend between the panel title and the plotting area."""
    legend_position = offset_copy(axis.transAxes, fig=axis.figure, y=19, units="points")
    return axis.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 1),
                       bbox_transform=legend_position, labelspacing=.22,
                       ncols=columns, borderaxespad=0, borderpad=0,
                       handlelength=1.3, handletextpad=.36, columnspacing=.62)


def info_figures(rows):
    fig, (scale, energy, geometry) = three_axes()
    scales = [row for row in rows if row["experiment"] == "range"]
    curves = list(dict.fromkeys(row["curve"] for row in scales))
    labels = [r"Two users", r"Third, $\rho_3/\rho=1$", r"Third, $\rho_3/\rho=\epsilon$",
              r"Third, $\rho_3/\rho=\epsilon^2$", r"Third, $\rho_3/\rho=\epsilon^3$"]
    styles = ["-", "-", "--", "-.", ":"]
    slopes = {}
    for curve, label, color, linestyle in zip(curves, labels, COLORS, styles):
        xy = np.array([
            [float(r["epsilon"]), float(r["value"])] for r in scales if r["curve"] == curve
        ])
        slopes[curve] = float(np.polyfit(np.log(xy[:8, 0]), np.log(xy[:8, 1]), 1)[0])
        scale.loglog(*xy.T, linestyle=linestyle, color=color, linewidth=1.3, label=label)
    scale.set(xlabel=r"Distance ratio $\epsilon=D/R$", ylabel=r"$\lambda_{\min}(J_{\rm eff})/(kD)^2$")
    scale.legend(loc="upper left")

    powers = [row for row in rows if row["experiment"] == "power"]
    for epsilon, color in zip(list(dict.fromkeys(r["epsilon"] for r in powers)), COLORS[1:]):
        xy = np.array([
            [float(r["pilot_fraction"]), float(r["value"])] for r in powers if r["epsilon"] == epsilon
        ])
        energy.loglog(*xy.T, color=color, label=fr"$D/R={float(epsilon):g}$", linewidth=1.35)
    energy.axhline(1, color="#919191", lw=0.6)
    energy.set(xlabel="Fraction of energy on third pilot", ylabel="Information gain over two pilots")
    energy.legend(loc="upper left")

    points = [row for row in rows if row["experiment"] == "geometry"]
    best_pair, pair_references, all_three = nominal_information()
    two_info = pair_references["1,2"]
    u = np.array(sorted({float(r["third_u"]) for r in points}))
    ranges = np.array(sorted({float(r["third_range"]) for r in points}))
    information = np.array([float(r["value"]) for r in points]).reshape(len(u), len(ranges))
    gain = 10 * np.log10(information.T / two_info)
    heat = geometry.pcolormesh(u, ranges, gain, cmap="cividis", shading="nearest")
    geometry.scatter([0.6], [1.6], marker="x", color="white", s=18)
    geometry.set(xlabel=r"Third-user direction $u_3$", ylabel=r"Third-user range $r_3$ (m)")
    bar = fig.colorbar(heat, ax=geometry, label="Gain (dB)", pad=0.02)
    bar.outline.set_linewidth(0.5)
    for ax, mark in zip((scale, energy, geometry), ("(a)", "(b)", "(c)")):
        ax.set_title(mark, loc="left", fontsize=8)
    save(fig, "information")
    return {
        "scaling_slopes": slopes,
        "geometry_grid_gain_db_percentiles": np.percentile(gain, [0, 10, 50, 90, 100]).tolist(),
        "nominal_efim_gain_db_over_each_pair": {
            pair: float(10 * np.log10(all_three / value))
            for pair, value in pair_references.items()
        },
        "nominal_best_two_pilot_pair": best_pair,
    }


def nominal_information():
    from itertools import combinations

    from run_experiments import APERTURE, NOMINAL_R, NOMINAL_U, exact_information, uv_from_range

    x = np.linspace(-APERTURE / 2, APERTURE / 2, 129)
    uv = uv_from_range(NOMINAL_U, NOMINAL_R, APERTURE)
    by_pair = {
        f"{i + 1},{j + 1}": exact_information(x, uv[[i, j]], [1.5, 1.5], 0.20)
        for i, j in combinations(range(3), 2)
    }
    return max(by_pair, key=by_pair.get), by_pair, exact_information(x, uv, [1, 1, 1], 0.20)


def group_summary(group):
    angle = [[float(r["angle_error1"]), float(r["angle_error2"])] for r in group]
    ranges = [[float(r["relative_range_error1"]), float(r["relative_range_error2"])] for r in group]
    return {
        "trials": len(group),
        "valid": int(np.sum(np.all(np.isfinite(angle), axis=1))),
        "angle_rmse_deg": np.sqrt(np.nanmean(np.square(angle), axis=0)).tolist(),
        "angle_median_max_abs_deg": float(np.nanmedian(np.max(np.abs(angle), axis=1))),
        "relative_range_rmse": np.sqrt(np.nanmean(np.square(ranges), axis=0)).tolist(),
        "relative_range_median_max_abs": float(np.nanmedian(np.max(np.abs(ranges), axis=1))),
        "gross_error_fraction": float(np.mean([float(row["failed"]) for row in group])),
    }


def monte_carlo_figures(rows):
    fig, (angular, failure, power) = three_axes()
    reports = {}
    for experiment, elements, snr, fraction in set(
        (r["experiment"], r["elements"], r["snr_db"], r["pilot_fraction"]) for r in rows
    ):
        group = [
            r for r in rows if (r["experiment"], r["elements"], r["snr_db"], r["pilot_fraction"])
            == (experiment, elements, snr, fraction)
        ]
        reports[f"{experiment}|{elements}|{snr}|{fraction}"] = group_summary(group)

    for fraction, color, label in zip(
        ["0.0", str(1 / 3)], COLORS[:2], ["Two users", "Three users"]
    ):
        for scenario, axis_style, marker in zip(
            ["snr", "random geometry"], ["-", "--"], ["o", "^"]
        ):
            snrs = [15, 20, 25, 30, 33] if scenario == "snr" else [25, 30, 33]
            group = [reports[f"{scenario}|129|{snr}|{fraction}"] for snr in snrs]
            if scenario == "snr":
                angular.semilogy(
                    snrs, [r["angle_median_max_abs_deg"] for r in group],
                    axis_style, marker=marker, color=color, markersize=3, label=label,
                )
            failure.plot(
                snrs, [100 * r["gross_error_fraction"] for r in group],
                axis_style, marker=marker, color=color, markersize=3,
            )
    angular.set(xlabel="Total pilot SNR (dB)", ylabel="Median max angle error (deg)")
    angular.legend()
    failure.set(xlabel="Total pilot SNR (dB)", ylabel="Gross errors (%)", ylim=(-3, 103))
    failure.plot([], [], "-", color="#555555", marker="o", markersize=3, label="Fixed geometry")
    failure.plot([], [], "--", color="#555555", marker="^", markersize=3, label="Random geometry")
    failure.legend(loc="lower left")

    fractions = [0.001, 0.005, 0.025, 0.1, 1 / 3]
    keys = [f"power|129|30|{f}" for f in [0.0, *fractions]]
    ys = [reports[key]["angle_median_max_abs_deg"] for key in keys]
    power.semilogx(fractions, ys[1:], "-o", color=COLORS[1], markersize=3, label="Three users")
    power.axhline(ys[0], color=COLORS[0], linestyle="--", lw=1, label="Two users")
    power.set(xlabel="Fraction of energy on third pilot", ylabel="Median max angle error (deg)")
    power.legend()
    for ax, mark in zip((angular, failure, power), ("(a)", "(b)", "(c)")):
        ax.set_title(mark, loc="left", fontsize=8)
    save(fig, "localization")
    return reports


def calibration_summary(rows):
    summary = {}
    for db in (25, 33, 40, 45, 50):
        for count in (2, 3):
            selected = [r for r in rows if r["snr_db"] == str(db) and r["pilots"] == str(count)]
            summary[f"{db}|{count}"] = {
                "trials": len(selected),
                "median_phase_rms_deg": float(np.nanmedian(
                    [float(r["phase_rms_deg"]) for r in selected]
                )),
                "median_normalized_coherent_gain": float(np.nanmedian(
                    [float(r["coherent_gain"]) for r in selected]
                )),
            }
    return summary


def main():
    style()
    summary = {
        **info_figures(load("information.csv")),
        "monte_carlo": monte_carlo_figures(load("monte_carlo.csv")),
        "phase_recovery": calibration_summary(load("calibration.csv")),
    }
    (RESEARCH / "results" / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
