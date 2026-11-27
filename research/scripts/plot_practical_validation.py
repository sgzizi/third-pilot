"""Build the Letter's mechanism and localization figures and baseline table."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, NullLocator, PercentFormatter

from plot_results import RESEARCH, load, plt, save, style


NAVY = "#146881"
SLATE = "#485663"
COPPER = "#a56939"


def manuscript_style():
    style()
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "axes.labelsize": 9.6, "xtick.labelsize": 9.0, "ytick.labelsize": 9.0,
        "legend.fontsize": 9.0, "axes.labelcolor": "#16232b",
        "xtick.color": "#25343d", "ytick.color": "#25343d",
        "savefig.pad_inches": .038,
    })


def report(name, results_dir):
    return json.loads((results_dir / f"{name}.json").read_text())


def finish_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#35454e")
    axis.tick_params(length=3.0, width=.65, pad=2.5)
    axis.xaxis.set_minor_locator(NullLocator())
    axis.yaxis.set_minor_locator(NullLocator())
    axis.grid(axis="y", color="#dce3e7", linewidth=.46)
    axis.set_axisbelow(True)


def top_key(axis, handles=None, start=0):
    return axis.legend(handles=handles, loc="lower left", bbox_to_anchor=(start, 1.065),
                       borderaxespad=0, borderpad=0, ncols=2, handlelength=1.75,
                       handletextpad=.55, columnspacing=1.2)


def range_panel(axis, reference, alternate):
    for width, linestyle, marker, filled, scaling in (
        (1.2, "-", "o", True, reference),
        (1.1, "--", "s", False, alternate),
    ):
        ranges = scaling["range_scales_m"]
        for method, color in (("two_pilots", SLATE), ("distinct_third", NAVY)):
            entries = scaling["methods"][method]["by_range"]
            fitted = np.array([row["weak_sd"] for row in entries]) * 1e3
            predicted = np.array([row["tangent_weak_sd"] for row in entries]) * 1e3
            lower, upper = np.array([row["weak_sd_bootstrap_95"] for row in entries]).T * 1e3
            axis.plot(ranges, predicted, linestyle, color=color, lw=width)
            axis.errorbar(ranges, fitted, yerr=[fitted - lower, upper - fitted], color=color,
                          fmt=marker, mfc=color if filled else "white", ms=3.7,
                          mew=.9, elinewidth=.8, capsize=1.5)

    axis.set(xscale="log", yscale="log", xlim=(1.51, 3.39), ylim=(.28, 88),
             xlabel=r"Reference range $R$ (m)", ylabel=r"Weak-mode SD ($10^{-3}$)")
    axis.set_xticks(reference["range_scales_m"], labels=[f"{radius:g}" for radius in reference["range_scales_m"]])
    axis.set_yticks([.4, 1, 3, 10, 30, 80], labels=["0.4", "1", "3", "10", "30", "80"])
    return [Line2D([], [], color=color, lw=1.3, label=label) for color, label in
            ((SLATE, "Two pilots"), (NAVY, "Three pilots"))]


def snr_panel(axis, table):
    rows = [r for r in table if r["method"] == "practical"]
    keys = ("snr_db", "paired_ratio", "paired_ci_low", "paired_ci_high")
    snr, ratio, lower, upper = np.array([[float(r[k]) for k in keys] for r in rows]).T
    prediction = float(rows[0]["local_ratio"])
    predicted = axis.axhline(prediction, color=SLATE, linestyle="--", lw=1.1,
                            label="Local prediction")
    measured = axis.errorbar(snr, ratio, yerr=[ratio - lower, upper - ratio],
                             color=NAVY, fmt="o-", mfc="white", ms=4, mew=.9,
                             elinewidth=.8, lw=1.15, capsize=1.65, label="Blind fit")
    axis.set(yscale="log", xlim=(27.5, 72.5), ylim=(.028, .57),
             xlabel="Summed pilot SNR (dB)", ylabel="Weak RMSE ratio")
    axis.set_xticks(snr)
    axis.set_yticks([.04, .1, .2, .4], labels=["0.04", "0.1", "0.2", "0.4"])
    return [measured, predicted]


def mechanism_figure(reference, alternate, snr_table, figure_dir):
    figure, axes = plt.subplots(2, 1, figsize=(3.19, 3.39))
    figure.subplots_adjust(left=.177, right=.977, bottom=.109, top=.923, hspace=.70)
    range_key = range_panel(axes[0], reference, alternate)
    snr_key = snr_panel(axes[1], snr_table)
    top_key(axes[0], handles=range_key, start=.14)
    top_key(axes[1], handles=snr_key, start=.14)
    for label, axis in zip(("(a)", "(b)"), axes):
        axis.text(0, 1.085, label, transform=axis.transAxes, clip_on=False,
                  fontsize=10.2, fontweight="bold")
        finish_axis(axis)
    save_positioning_panel(figure, "mechanism_validation", figure_dir)


def positioning_panel(height=1.39):
    figure, axis = plt.subplots(figsize=(3.19, height))
    figure.subplots_adjust(left=.178, right=.972, bottom=.27, top=.77)
    return figure, axis


def save_positioning_panel(figure, name, figure_dir):
    # Preserve the artboard width so axis and legend type retain their print size.
    with plt.rc_context({"savefig.bbox": None}):
        save(figure, name, figure_dir)


def power_figure(sweep, figure_dir):
    figure, axis = positioning_panel(height=1.46)
    figure.subplots_adjust(bottom=.26, top=.766)
    shares = sweep["shares"]
    percent = np.array(shares) * 100
    comparisons = [sweep["conditions"][f"{share:.8g}"]["best_amplitude_repeat"]
                   for share in shares]
    gain = [item["p90_reduction_m"] for item in comparisons]
    lower, upper = np.array([item["p90_reduction_bootstrap_95_m"]
                            for item in comparisons]).T
    parity = axis.axhline(0, color=SLATE, linestyle="--", linewidth=.95, zorder=2,
                          label="Equal P90")
    axis.vlines(percent, lower, upper, color=NAVY, linewidth=.9, zorder=3)
    for endpoints in (lower, upper):
        axis.plot(percent, endpoints, linestyle="none", marker="_", color=NAVY,
                  markersize=3.8, zorder=3)
    measured, = axis.plot(percent, gain, color=NAVY, marker="o", markersize=4.1,
                          markerfacecolor="white", mew=1, linewidth=1.2,
                          zorder=4, label="Paired gain")
    axis.set(xscale="log", xlabel="Third-slot energy share (%)",
             ylabel="P90 reduction (m)")
    axis.set_xlim(percent[0] / 1.24, percent[-1] * 1.24)
    axis.set_xticks(percent, labels=[f"{value:.3g}" for value in percent])
    axis.yaxis.set_major_locator(MultipleLocator(.5))
    axis.margins(y=.10)
    top_key(axis, handles=[measured, parity])
    finish_axis(axis)
    save_positioning_panel(figure, "target_power_allocation", figure_dir)


def accuracy_figure(table, figure_dir):
    figure, axis = positioning_panel()
    x_min, x_max = .0035, 6.3
    for method, color, width in (("repeat_spreading_1", COPPER, 1.12),
                                 ("distinct_third", NAVY, 1.25)):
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
    top_key(axis, handles=[Line2D([], [], color=NAVY, lw=1.4, label="Distinct third"),
                           Line2D([], [], color=COPPER, lw=1.3, label="Amplitude-aided repeat")])
    finish_axis(axis)
    save_positioning_panel(figure, "target_error_distribution", figure_dir)


def phase_sensitivity_figure(sweep, coherence, figure_dir):
    figure, axes = plt.subplots(2, 1, figsize=(3.19, 3.62))
    figure.subplots_adjust(left=.177, right=.977, bottom=.103, top=.884, hspace=.66)
    levels = sweep["phase_rms_levels_deg"]
    labels = ["clean" if level == 0 else f"grouped|{level:g}" for level in levels]
    conditions = sweep["conditions"]
    repeat = sweep["cross_condition_p90_differences"]["best_amplitude_repeat_by_condition"]
    independent_repeat = [
        {"p90": repeat[key]["p90_m"], "p90_bootstrap_95": repeat[key]["p90_bootstrap_95_m"]}
        for key in labels
    ]
    fractions = coherence["calibration_phase_correlation"]
    comparison = [coherence["paired_contrasts"][f"{value:g}"] for value in fractions]
    coherent_repeat = [{"p90": item["better_amplitude_repeat_p90_m"],
                        "p90_bootstrap_95": item["better_amplitude_repeat_p90_95_m"]}
                       for item in comparison]

    def panel(axis, x, results, keys, repeated, reference):
        series = (
            ("Third user", "distinct_third", NAVY, "o", "-"),
            ("Amp. repeat", None, COPPER, "s", "--"),
            ("Known phase", reference, SLATE, "^", ":"),
        )
        for name, method, color, marker, line in series:
            estimates = repeated if method is None else [
                results[key]["methods"][method]["quantiles"]["position_m"] for key in keys
            ]
            p90 = [item["p90"] for item in estimates]
            low, high = np.array([item["p90_bootstrap_95"] for item in estimates]).T
            axis.errorbar(x, p90, yerr=[p90 - low, high - p90], linestyle=line,
                          color=color, marker=marker, ms=3.7, mfc="white" if marker == "s" else color,
                          mew=.85, lw=1.18, elinewidth=.72, capsize=1.45, label=name)
        axis.set(ylim=(-.12, 2.68), yticks=np.arange(0, 2.6, .5), ylabel="New-user P90 (m)")
        finish_axis(axis)

    panel(axes[0], levels, conditions, labels, independent_repeat, "known_static_chain")
    panel(axes[1], fractions, coherence["conditions"], [f"{value:g}" for value in fractions],
          coherent_repeat, "known_block_phase")
    axes[0].set(xlim=(-.24, 5.23), xlabel="Phase RMS (deg)")
    axes[0].set_xticks(levels, labels=[f"{value:g}" for value in levels])
    axes[1].set(xlim=(-.048, 1.067), xlabel="Calibration-pilot phase correlation")
    axes[1].set_xticks([0, .25, .5, .75, 1], labels=["0", "0.25", "0.5", "0.75", "1"])
    for label, axis in zip(("(a)", "(b)"), axes):
        axis.text(0, 1.04, label, transform=axis.transAxes, clip_on=False,
                  fontsize=10.2, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(.573, 1.009),
                  ncols=3, fontsize=8.9, handlelength=1.45, handletextpad=.38, columnspacing=.85)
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
