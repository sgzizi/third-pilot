"""Build the Letter's mechanism and localization figures and baseline table."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, PercentFormatter
from matplotlib.transforms import blended_transform_factory

from plot_results import RESEARCH, load, plt, save, style


INK = "#172d3a"
BLUE = "#0072b2"
SLATE = "#566777"
VERMILION = "#d55e00"
GRID = "#dde5e9"


def manuscript_style():
    style()
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8.0,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.labelsize": 8.6,
        "axes.labelpad": 3.8,
        "xtick.labelsize": 7.7,
        "ytick.labelsize": 7.7,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.fontsize": 7.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.unicode_minus": True,
        "savefig.dpi": 300,
    })


def report(name, results_dir):
    return json.loads((results_dir / f"{name}.json").read_text())


def finish_axis(axis, grid="y"):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#83939d")
    axis.spines[["left", "bottom"]].set_linewidth(.55)
    axis.tick_params(length=2.5, width=.55, color="#83939d", pad=3)
    axis.xaxis.set_minor_locator(NullLocator())
    axis.yaxis.set_minor_locator(NullLocator())
    axis.grid(axis=grid, color=GRID, linewidth=.46)
    axis.set_axisbelow(True)


def top_key(axis, handles=None, start=0):
    return axis.legend(handles=handles, loc="lower left", bbox_to_anchor=(start, 1.065),
                       borderaxespad=0, borderpad=0, ncols=2, handlelength=1.75,
                       handletextpad=.55, columnspacing=1.2)


def range_panel(axis, reference, alternate):
    for report, pattern, open_markers in (
        (reference, "-", False),
        (alternate, (0, (3.2, 2.0)), True),
    ):
        ranges = report["range_scales_m"]
        for method, color, marker in (
            ("two_pilots", SLATE, "s"),
            ("distinct_third", BLUE, "o"),
        ):
            entries = report["methods"][method]["by_range"]
            fitted = 1e3 * np.array([entry["weak_sd"] for entry in entries])
            predicted = 1e3 * np.array([entry["tangent_weak_sd"] for entry in entries])
            low, high = 1e3 * np.array([entry["weak_sd_bootstrap_95"] for entry in entries]).T
            axis.plot(ranges, predicted, linestyle=pattern, color=color, linewidth=1.1)
            axis.errorbar(
                ranges, fitted, yerr=[fitted - low, high - fitted],
                fmt=marker, markersize=3.25, color=color,
                markerfacecolor="white" if open_markers else color,
                markeredgewidth=0.85, elinewidth=0.72, capsize=2.25, capthick=.68, zorder=4,
            )

    axis.set(xscale="log", yscale="log", xlim=(1.51, 3.38), ylim=(.27, 83),
             xlabel=r"Reference range $R$ (m)", ylabel=r"Weak-mode SD ($10^{-3}$)")
    axis.set_xticks(reference["range_scales_m"], [f"{r:g}" for r in reference["range_scales_m"]])
    axis.set_yticks([.3, 1, 3, 10, 30, 80], ["0.3", "1", "3", "10", "30", "80"])
    return [
        Line2D([], [], color=SLATE, marker="s", lw=0, ms=3.65, label="2 pilots"),
        Line2D([], [], color=BLUE, marker="o", lw=0, ms=3.65, label="3 pilots"),
        Line2D([], [], color=INK, marker="o", lw=1.05, ms=3.25, label="Layout A"),
        Line2D([], [], color=INK, marker="o", mfc="white", lw=1.05, ms=3.25,
               linestyle=(0, (3.2, 2.0)), label="Layout B"),
    ]


def snr_panel(axis, table):
    rows = sorted(
        (row for row in table if row["method"] == "practical"),
        key=lambda row: float(row["snr_db"]),
    )
    keys = ("snr_db", "paired_ratio", "paired_ci_low", "paired_ci_high")
    snr, ratio, low, high = np.array([[float(row[key]) for key in keys] for row in rows]).T
    local = float(rows[0]["local_ratio"])

    prediction = axis.axhline(
        local, color=SLATE, linestyle=(0, (4, 2.5)), linewidth=1.1,
        label="Local prediction", zorder=2,
    )
    measured = axis.errorbar(
        snr, ratio, yerr=[ratio - low, high - ratio], color=BLUE,
        fmt="o-", ms=3.7, mfc="white", mew=0.9, elinewidth=0.75,
        lw=1.35, capsize=1.45, label="Blind fit", zorder=4,
    )
    axis.set(yscale="log", xlim=(27.5, 72.5), ylim=(.028, .56),
             xlabel="Summed pilot SNR (dB)", ylabel="3-to-2 RMSE ratio")
    axis.set_xticks(snr)
    axis.set_yticks([.04, .1, .2, .4], ["0.04", "0.1", "0.2", "0.4"])
    return [measured, prediction]


def mechanism_figure(reference, alternate, snr_table, figure_dir):
    # These fixed slots keep titles, keys and axes separate at the print size.
    figure = plt.figure(figsize=(3.19, 3.39))
    left, span = .19, .785
    upper = figure.add_axes((left, .61, span, .272))
    lower = figure.add_axes((left, .123, span, .264))
    range_key = range_panel(upper, reference, alternate)
    snr_key = snr_panel(lower, snr_table)

    for axis, text, key, title_y, key_y in (
        (upper, "(a)  Range scaling", range_key, .981, .925),
        (lower, "(b)  Finite-SNR fit", snr_key, .485, .432),
    ):
        figure.text(left, title_y, text, va="top", fontsize=8.8,
                    fontweight="semibold", color=INK)
        figure.legend(
            handles=key, loc="center left", bbox_to_anchor=(left, key_y),
            borderaxespad=0, borderpad=0, ncols=len(key),
            fontsize=7.0, handlelength=1.35, handletextpad=.44,
            columnspacing=.76, frameon=False, labelcolor=INK,
        )
        finish_axis(axis)
    save_positioning_panel(figure, "mechanism_validation", figure_dir)


def positioning_panel(height=1.39):
    figure, axis = plt.subplots(figsize=(3.19, height))
    figure.subplots_adjust(left=.194, right=.972, bottom=.27, top=.77)
    return figure, axis


def save_positioning_panel(figure, name, figure_dir):
    # Preserve the artboard width so axis and legend type retain their print size.
    with plt.rc_context({"savefig.bbox": None}):
        save(figure, name, figure_dir, preview=True)


def power_figure(sweep, figure_dir):
    figure, axis = positioning_panel(height=1.46)
    figure.subplots_adjust(left=.195, right=.97, bottom=.285, top=.82)
    shares = sweep["shares"]
    comparisons = [sweep["conditions"][f"{share:.8g}"]["best_amplitude_repeat"]
                   for share in shares]
    gain = np.array([item["p90_reduction_m"] for item in comparisons])
    lower, upper = np.array([item["p90_reduction_bootstrap_95_m"]
                            for item in comparisons]).T
    rows = np.arange(len(shares))
    axis.axvline(0, color=SLATE, linestyle=(0, (3, 2)), linewidth=.9, zorder=2)
    axis.hlines(rows, lower, upper, color=BLUE, linewidth=1.02, zorder=3)
    for endpoints in (lower, upper):
        axis.vlines(endpoints, rows - .105, rows + .105, color=BLUE, linewidth=.8, zorder=3)
    spans_zero = (lower <= 0) & (upper >= 0)
    axis.scatter(gain, rows, s=17, linewidths=.95, edgecolors=BLUE,
                 facecolors=np.where(spans_zero, "white", BLUE), zorder=4)
    span = max(1.55, upper.max() - lower.min())
    axis.set(xlim=(min(-.5, lower.min()) - .065 * span, max(1., upper.max()) + .055 * span),
             ylim=(len(shares) - .55, -.62), xlabel="P90 reduction (m)")
    axis.set_yticks(rows, labels=[f"{100 * share:.3g}%" for share in shares])
    axis.set_xticks([tick for tick in (-.5, 0, .5, 1.) if axis.get_xlim()[0] < tick < axis.get_xlim()[1]])
    finish_axis(axis, grid="x")
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0, pad=5)
    figure.text(.027, .954, "Third-slot share", fontsize=8.1, fontweight="medium", va="top")
    text_coordinates = blended_transform_factory(axis.transData, figure.transFigure)
    axis.text(0, .954, "Equal P90", transform=text_coordinates, clip_on=False,
              ha="center", va="top", fontsize=7.7, color=SLATE)
    save_positioning_panel(figure, "target_power_allocation", figure_dir)


def accuracy_figure(table, figure_dir):
    figure, axis = positioning_panel()
    x_min, x_max = .0035, 6.3
    for method, color, width in (("repeat_spreading_1", VERMILION, 1.12),
                                 ("distinct_third", BLUE, 1.25)):
        for condition, line in (("clean", "-"), ("calibration_and_target_drift_1deg", "--")):
            errors = sorted(float(r["position_m"]) for r in table
                            if r["condition"] == condition and r["method"] == method)
            fraction = np.arange(1, len(errors) + 1) / len(errors)
            axis.step([x_min, *errors, x_max], [0., *fraction, 1.], where="post",
                      color=color, linestyle=line, lw=width)
    axis.axvline(.1, color="#88939b", linestyle=":", lw=.8, zorder=1)
    axis.set(xscale="log", xlim=(x_min, x_max), ylim=(0, 1.04),
             xlabel="Position-error threshold (m)", ylabel="Within threshold")
    axis.set_xticks([.01, .03, .1, .3, 1., 3.], labels=["0.01", "0.03", "0.1", "0.3", "1", "3"])
    axis.set_yticks([0, .25, .5, .75, 1])
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    top_key(axis, handles=[Line2D([], [], color=BLUE, lw=1.4, label="Distinct third"),
                           Line2D([], [], color=VERMILION, lw=1.3, label="Amp. repeat")])
    finish_axis(axis)
    save_positioning_panel(figure, "target_error_distribution", figure_dir)


def phase_sensitivity_figure(sweep, coherence, figure_dir):
    figure, axes = plt.subplots(2, 1, figsize=(3.19, 3.62), sharey=True)
    figure.subplots_adjust(left=.168, right=.978, bottom=.116, top=.866, hspace=.56)
    figure.text(.035, .485, "New-user P90 error (m)", rotation=90,
                va="center", ha="center", fontsize=8.6)

    total_rms = np.asarray(sweep["phase_rms_levels_deg"], dtype=float)
    independent_keys = ["clean" if rms == 0 else f"grouped|{rms:g}" for rms in total_rms]
    repeat_by_drift = sweep["cross_condition_p90_differences"]["best_amplitude_repeat_by_condition"]

    correlations = np.asarray(coherence["calibration_phase_correlation"], dtype=float)
    # At fixed total RMS, the pilot-specific component is sigma * sqrt(1 - gamma).
    # Plot it in ascending order so both panels use comparable scales in degrees.
    pilot_rms = coherence["phase_rms_deg"] * np.sqrt(1 - correlations)
    order = np.argsort(pilot_rms)
    pilot_rms = pilot_rms[order]
    coherence_keys = [f"{correlations[index]:g}" for index in order]
    repeat_by_coherence = coherence["paired_contrasts"]

    styles = (
        ("Third user", BLUE, "o", "-", BLUE, 1.35),
        ("Amp. repeat", VERMILION, "s", (0, (3.4, 2.1)), "white", 1.10),
        ("Known phase", SLATE, "^", (0, (1.0, 1.7)), SLATE, .90),
    )

    def panel(axis, x, conditions, keys, reference, repeat_key, repeat_fields):
        def position(method, key):
            return conditions[key]["methods"][method]["quantiles"]["position_m"]

        series = (
            [position("distinct_third", key) for key in keys],
            [{"p90": repeat_key[key][repeat_fields[0]],
              "p90_bootstrap_95": repeat_key[key][repeat_fields[1]]} for key in keys],
            [position(reference, key) for key in keys],
        )
        for zorder, (estimates, (_, color, marker, line, fill, width)) in enumerate(zip(series, styles), 3):
            p90 = np.array([item["p90"] for item in estimates])
            low, high = np.array([item["p90_bootstrap_95"] for item in estimates]).T
            axis.errorbar(x, p90, yerr=[p90 - low, high - p90], color=color,
                          fmt=marker, linestyle=line, linewidth=width,
                          mfc=fill, mec=color, ms=3.7, mew=.8,
                          elinewidth=.72, capsize=1.35, zorder=zorder)
        axis.set_xticks(x, labels=[f"{value:g}" for value in x])
        axis.set_xlim(-.23, max(total_rms.max(), pilot_rms.max()) + .23)
        finish_axis(axis)
        axis.get_ygridlines()[0].set_visible(False)

    y_ticks = np.arange(0, 2.6, .5)
    axes[0].set_yticks(y_ticks, labels=[f"{value:g}" for value in y_ticks])
    axes[0].set_ylim(-.075, 2.68)

    panel(axes[0], total_rms, sweep["conditions"], independent_keys,
          "known_static_chain", repeat_by_drift, ("p90_m", "p90_bootstrap_95_m"))
    panel(axes[1], pilot_rms, coherence["conditions"], coherence_keys,
          "known_block_phase", repeat_by_coherence,
          ("better_amplitude_repeat_p90_m", "better_amplitude_repeat_p90_95_m"))

    for axis, heading, label in zip(
        axes,
        ("(a) Independent pilot drift", "(b) Calibration coherence"),
        ("Per-slot phase RMS (°)", "Pilot-specific calibration RMS (°)"),
    ):
        axis.set_title(heading, loc="left", fontsize=8.5, fontweight="semibold", pad=4.2)
        axis.set_xlabel(label)
        axis.tick_params(labelleft=True)

    handles = [
        Line2D([], [], color=color, marker=marker, linestyle=line, mfc=fill,
               ms=3.8, mew=.8, lw=width, label=label)
        for label, color, marker, line, fill, width in styles
    ]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .989),
                  ncols=3, borderaxespad=0, borderpad=0, handlelength=1.35,
                  columnspacing=.95, handletextpad=.44)

    save_positioning_panel(figure, "target_phase_sensitivity", figure_dir)


def comparison_table(transfer, table_path):
    stable_target = transfer["conditions"]["clean"]["methods"]
    drift_target = transfer["conditions"]["calibration_and_target_drift_1deg"]["methods"]
    configurations = (
        ("Repeat user 1", "repeat_1"),
        ("Repeat user 2", "repeat_2"),
        ("Repeat user 1 + amplitude", "repeat_spreading_1"),
        ("Repeat user 2 + amplitude", "repeat_spreading_2"),
        (r"\textbf{Distinct third user}", "distinct_third"),
        (r"\emph{Known static phases}", "known_static_chain"),
    )
    rows = []
    for label, method in configurations:
        if method == "known_static_chain":
            rows.append(r"\addlinespace[2pt]")
        positions = [study[method]["quantiles"]["position_m"]
                     for study in (stable_target, drift_target)]
        quantiles = [f"{entry[key]:.3f}" for entry in positions for key in ("p50", "p90")]
        rows.append(" & ".join([label, *quantiles]) + r"\\")

    caption = f"Position error (m), {transfer['scenes']} paired scenes. Phase fits use equal"
    settings = (f"slots at {transfer['total_calibration_snr_db']:g} dB total SNR. "
                f"Target SNR is {transfer['target_snr_db']:g} dB.")
    content = r"""% Generated by research/scripts/plot_practical_validation.py.
\begin{table}[!hb]
\centering
\caption{""" + caption + "\n" + settings + r"""}
\label{tab:baselines}
\small
\setlength{\tabcolsep}{4.7pt}
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}
\toprule
 & \multicolumn{2}{c}{Stable phases} & \multicolumn{2}{c}{\(1^\circ\) RMS drift}\\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Calibration & P50 & P90 & P50 & P90\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}
\end{table}
"""
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESEARCH / "results")
    parser.add_argument("--figure-dir", type=Path, default=RESEARCH / "figures")
    parser.add_argument("--table", type=Path, default=RESEARCH / "paper" / "baseline_comparison.tex")
    args = parser.parse_args()

    manuscript_style()
    results, figures = args.results_dir, args.figure_dir
    mechanism_figure(report("transfer_scaling", results), report("transfer_scaling_alt", results),
                     load("finite_snr_gap.csv", results), figures)
    power_figure(report("target_power_sweep", results), figures)
    accuracy_figure(load("target_transfer.csv", results), figures)
    phase_sensitivity_figure(report("target_drift_engineering", results),
                             report("target_phase_coherence", results), figures)
    comparison_table(report("target_transfer", results), args.table)


if __name__ == "__main__":
    main()
