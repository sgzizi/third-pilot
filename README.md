# Third-Pilot Near-Field Calibration

[![Reproducibility checks](https://github.com/sgzizi/third-pilot/actions/workflows/reproduce.yml/badge.svg)](https://github.com/sgzizi/third-pilot/actions/workflows/reproduce.yml)

Reproduction code and simulation results for *How a Third Pilot Changes the Range Scaling of Near-Field Phase Self-Calibration*.

**Zijun Wang, Jiahua Xiang, Ruining Guo, and Yuchen Miao**

Sydney Smart Technology College, Northeastern University, Qinhuangdao, China

With unknown receiver-chain phases, a regular pair of pilots has weakest local Fisher information of order $\varepsilon^6$, where $\varepsilon=D/R$ is the aperture-to-range ratio. A third pilot with an independent cubic response changes the order to $\varepsilon^4$ at comparable received powers and fixed electrical aperture. The simulations track how this gain affects an independent user localized with the estimated receiver phases held fixed.

In **384 paired 60 GHz line-of-sight simulations** with stable receiver phases and equal total received calibration energy, the independent user's 90th-percentile position error fell from **1.412 m to 0.515 m**, a **64% reduction**. The baseline repeats one of the first two users, pools the energy of its two slots, and uses the spherical $1/d$ amplitude cue. The paired P90 reduction was 0.897 m with a 95% bootstrap interval of [0.682, 1.077] m.

<p>
  <a href="research/figures/mechanism_validation.pdf"><img src="research/figures/mechanism_validation.png" width="380" alt="Figure 1 showing range scaling and the effect of summed pilot SNR"></a>
  <a href="research/figures/target_phase_sensitivity.pdf"><img src="research/figures/target_phase_sensitivity.png" width="380" alt="Figure 3 showing position error under receiver phase variation"></a>
</p>

## Quick start

Use Python 3.12 or 3.13. The figures can be redrawn immediately from the bundled simulation results.

~~~sh
git clone https://github.com/sgzizi/third-pilot.git
cd third-pilot
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py check
python reproduce.py render
~~~

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. The quick check covers the spherical-wave derivatives, Fisher-information identities, rank conditions, and target covariance. Rendering writes vector PDFs, PNG previews, and the LaTeX table into `build/reference/`. GitHub Actions runs these checks and a small blind-localization simulation on both Python versions.

## Figures and data

| Display | What it tests | Figure or table | Reference data |
| --- | --- | --- | --- |
| Fig. 1 | Range scaling in two geometries and how the blind fit approaches the local prediction as SNR rises | [PDF](research/figures/mechanism_validation.pdf) | [Layout A](research/results/transfer_scaling.json), [layout B](research/results/transfer_scaling_alt.json), [SNR sweep](research/results/finite_snr_gap.csv) |
| Fig. 2 | Independent-user P90 gain as the third slot's share of the fixed calibration energy changes | [PDF](research/figures/target_power_allocation.pdf) | [Paired power sweep](research/results/target_power_sweep.json) |
| Fig. 3 | Independent-user position error under receiver-phase variation and across-slot phase correlation | [PDF](research/figures/target_phase_sensitivity.pdf) | [RMS sweep](research/results/target_drift_engineering.json), [correlation sweep](research/results/target_phase_coherence.json) |
| Table I | Same-energy comparison against phase-only and amplitude-aided repeats | [LaTeX table](research/figures/baseline_comparison.tex) | [Summary](research/results/target_transfer.json), [per-trial outcomes](research/results/target_transfer.csv) |

Fig. 1 measures direction-cosine and normalized-curvature errors in a local model and in blind fits. Figs. 2–3 and Table I report absolute Cartesian error in meters from blind fits. The predicted local information-doubling share and the simulated P90 gain answer different design questions. [Experiment protocols](docs/reproduction.md) · [One-page reproducibility sheet](docs/reproducibility.pdf)

## Rerun the simulations

~~~sh
# A short end-to-end trial
python reproduce.py simulate target_transfer --trials 4 --jobs 2 --output build/smoke

# Full paper experiment suite, including the local power-doubling calculation
python reproduce.py simulate main --jobs 4
python reproduce.py render --results-dir build/simulation --output build/regenerated

# Candidate selection, cubic rank loss, and weak-slot diagnostics
python reproduce.py simulate diagnostics --jobs 4
~~~

The full runs use fixed seeds and take tens of minutes on a multicore CPU. New simulations write to `build/simulation/` by default. Reduce `--jobs` to match the available cores. The studies need no external datasets. [Individual commands and output files](docs/reproduction.md) · [Citation metadata](CITATION.cff)
