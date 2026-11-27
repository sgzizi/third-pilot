"""Check, rerender, or regenerate the near-field calibration experiments."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "research" / "scripts"
REFERENCE = ROOT / "research" / "results"
CHECKS = (
    ("run_experiments",),
    ("transfer_scaling",),
    ("transfer_scaling", "--geometry", "alt"),
    ("geometry_sensitivity",),
    ("weak_pilot_diagnostic",),
    ("target_selection",),
)
MAIN = (
    ("transfer_scaling", "transfer_scaling", 384),
    ("transfer_scaling", "transfer_scaling_alt", 384, "--geometry", "alt"),
    ("transfer_scaling", "transfer_scaling_alt_80db", 384, "--geometry", "alt", "--snr-db", "80"),
    ("finite_snr_gap", "finite_snr_gap", 320),
    ("target_transfer", "target_transfer", 384),
    ("target_power_sweep", "target_power_sweep", 384),
    ("target_drift_sensitivity", "target_drift_engineering", 384, "--engineering"),
    ("target_phase_coherence", "target_phase_coherence", 384),
)
DIAGNOSTICS = (
    ("target_selection", "target_selection", 384),
    ("geometry_sensitivity", "geometry_sensitivity", 256),
    ("weak_pilot_diagnostic", "weak_pilot_diagnostic", 480),
)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def run(module, *args):
    command = [sys.executable, str(SCRIPTS / f"{module}.py"), *(str(arg) for arg in args)]
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    print("+", shlex.join(command), flush=True)
    subprocess.run(command, check=True, env=env, cwd=ROOT)


def simulate(args, parser):
    output = args.output.resolve()
    if output.is_relative_to(REFERENCE):
        parser.error("choose an output directory outside the bundled reference results")
    output.mkdir(parents=True, exist_ok=True)
    if args.study in ("main", "crossover"):
        run("pilot_selection", "--crossover-only", "--output-dir", output)
    if args.study == "main":
        studies = MAIN
    elif args.study == "diagnostics":
        studies = DIAGNOSTICS
    else:
        studies = [entry for entry in MAIN + DIAGNOSTICS if entry[1] == args.study]
    for module, stem, trials, *extra in studies:
        output_flag = "--output-prefix" if module == "finite_snr_gap" else "--output"
        run(module, "--trials", args.trials or trials, "--jobs", args.jobs,
            output_flag, output / stem, *extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="run the numerical identity and rank checks")

    plot = commands.add_parser("render", help="redraw figures and the table from saved results")
    plot.add_argument("--results-dir", type=Path, default=REFERENCE)
    plot.add_argument("--output", type=Path, default=ROOT / "build" / "reference")

    simulate_parser = commands.add_parser("simulate", help="run Monte Carlo studies")
    simulate_parser.add_argument(
        "study",
        choices=["main", "diagnostics", "crossover", *(entry[1] for entry in MAIN + DIAGNOSTICS)],
    )
    simulate_parser.add_argument("--jobs", type=positive_int, default=4)
    simulate_parser.add_argument("--trials", type=positive_int, help="override the published trial count")
    simulate_parser.add_argument("--output", type=Path, default=ROOT / "build" / "simulation")
    args = parser.parse_args()

    if args.command == "check":
        for module, *extra in CHECKS:
            run(module, "--checks-only", *extra)
    elif args.command == "render":
        output = args.output.resolve()
        run("plot_practical_validation", "--results-dir", args.results_dir.resolve(),
            "--figure-dir", output / "figures", "--table", output / "baseline_comparison.tex")
    else:
        simulate(args, parser)


if __name__ == "__main__":
    main()
