# Experiment protocols

The reference simulations use a 129-element half-wavelength uniform linear array at 60 GHz with aperture $D=0.32$ m. Each run records its seeds and settings in its result files. The simulation driver uses one BLAS thread per worker. Wall time and last-digit differences in fitted results may vary across platforms.

## Commands and outputs

Run from the repository root after installing [the pinned dependencies](../requirements.txt). Each command appends CSV, JSON, or both to `build/simulation/`. Add `--output path` to use a separate directory.

| Experiment | Command after `python reproduce.py simulate` | Output stem |
| --- | --- | --- |
| Fig. 1(a), layout A | `transfer_scaling` | `transfer_scaling` |
| Fig. 1(a), layout B | `transfer_scaling_alt` | `transfer_scaling_alt` |
| Layout B at 80 dB | `transfer_scaling_alt_80db` | `transfer_scaling_alt_80db` |
| Fig. 1(b) | `finite_snr_gap` | `finite_snr_gap` |
| Local doubling share | `crossover` | `pilot_crossover` |
| Fig. 2 | `target_power_sweep` | `target_power_sweep` |
| Fig. 3(a) | `target_drift_engineering` | `target_drift_engineering` |
| Fig. 3(b) | `target_phase_coherence` | `target_phase_coherence` |
| Table I | `target_transfer` | `target_transfer` |
| Pilot selection | `target_selection` | `target_selection` |
| Cubic rank loss | `geometry_sensitivity` | `geometry_sensitivity` |
| Weak-slot diagnostics | `weak_pilot_diagnostic` | `weak_pilot_diagnostic` |

The [reference outputs](../research/results/) include per-trial data where emitted by the corresponding script. `python reproduce.py render --results-dir build/simulation --output build/regenerated` rebuilds the figures after all their inputs are present.

## Range scaling and the finite-SNR gap

| Layout | Calibration direction cosines | Calibration ranges divided by $R$ | Target $(u_*,r_*/R)$ |
| --- | --- | --- | --- |
| A | $(-0.40,0.40,0.60)$ | $(1,1.40,1)$ | $(0.12,1.20)$ |
| B | $(0.25,0.35,-0.40)$ | $(1,1.30,1.15)$ | $(-0.12,1.10)$ |

Fig. 1(a) uses $R=\{1.6,2.0,2.4,2.8,3.2\}$ m at 70 dB summed calibration and target SNR. Each of 384 draws per layout is shared across ranges and pilot counts. Layout B's 80 dB run reuses its 70 dB draws. Fig. 1(b) uses 320 paired fits per SNR in layout A at $R=3.2$ m. Fits given noiseless winding counts or true starts serve as diagnostics. The plotted blind fit uses the noisy pilots.

The local doubling calculation holds total received calibration energy fixed and changes the share assigned to the third slot. At $R=1.6$ m in layout A, the asymptotic and exact Fisher calculations give 0.0693% and 0.0687%, respectively. The first tested share with a positive paired P90 interval in Fig. 2 was 1%. [Local crossover data](../research/results/pilot_crossover.csv)

## Independent-target studies

Table I and Fig. 2 share the same 384 scenes, with 96 scenes per pair type and range scale. In spread pairs, $u_1$ is uniform on $[-.55,-.15]$, $u_2$ on $[.15,.55]$, and both ranges on $[1.50,2.40]$ m. Clustered pairs use a random sign times a center uniform on $[.27,.64]$ and independent direction offsets on $[-.06,.06]$. Their ranges are uniform on $[1.45,1.85]$ and $[2.00,2.65]$ m. Each scene has eight candidates with directions uniform on $[-.78,.78]$ and ranges on $[1.45,2.85]$ m. The far layout scales calibration ranges by 1.4. The independent target is uniform in direction cosine on $[-.76,.76]$ and in range on $[1.45,4.00]$ m.

Calibration uses 35 dB summed received SNR. The independent target has 25 dB received SNR and uses the same observations across methods. In Fig. 2, the first two slots split the energy left by the third slot equally. Each paired bootstrap draw recomputes which amplitude-aided repeat has the lower P90. The reported intervals are pointwise 95% intervals.

Fig. 3 uses separate scene draws from the same distribution. In panel (a), phase perturbations are independent across slots. In panel (b), the total calibration RMS stays at $\sigma=5^\circ$ and the horizontal axis gives the pilot-specific component $\sigma\sqrt{1-\gamma}$. Values of $0^\circ$, $1^\circ$, $2.5^\circ$, and $5^\circ$ correspond to calibration correlations $\gamma=1$, $0.96$, $0.75$, and $0$. Target observations stay fixed during this sweep. Each Gaussian phase field shares 35% of its variance within 16-chain groups. The known-phase reference in panel (b) includes the shared calibration phase.

## Calibration fitting and timing

Normalize the complex reference-pilot products to unit magnitude, remove their circular mean adjacent increments, unwrap along the array, and restore the ramps. Quintic fits in normalized sensor position initialize the relative slopes and curvatures. Enumerate feasible slope aliases and up to nine common-coordinate starts per alias. Use bounded spherical contrast least squares with an analytic Jacobian, then select the best returned solution by circular agreement. The amplitude-aided comparison also uses centered log-magnitude residuals from spherical spreading for fitting and scoring. For repeats, align and coadd the replica before fitting two positions.

Retain the original slots for 12 rounds of alternating user and receiver circular means. Freeze the receiver phases for the target dictionary scan and refine the three leading grid points. The timing script measures the calibration geometry fit after coadding.

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python research/scripts/benchmark_phase_calibration.py --trials 64 --repeat-controls
~~~

The archived run uses the first 64 Table I stable-phase scenes on a single-thread Apple M5 Pro. Median geometry-fitting times were 61.6 ms for the third user and 87.3 and 89.4 ms for the amplitude-aided repeats. Wall times are machine- and workload-dependent. [Timing results](../research/results/target_calibration_runtime.json)
