# Obliquity attribution on a magnetised SNR–cloud setup (2026-12-02)

**Question:** with obliquity-dependent DSA switched on, where does the γ-ray signal of the cloud (and of the rest of
the remnant) come from? How sensitive is it to the obliquity law's parameters? How does the answer change with
the field direction and with field-aligned CR diffusion?

All numbers are from `data/`. Figures and tables are built by `figs_obl.py` from the stored npz files, with no reruns.

## Setup

- **Base run:** the paper's SNR–cloud run (`paper_sensitivity/sens.py` geometry and constants) with `mhd=True`:
  - 20 pc box, E_SN as in item 15;
  - cloud of 1 pc radius, contrast 100, 3 pc from the SN in direction (1, 0.3, 0.2), tanh edge 0.3 pc;
  - two ISM clumps;
  - ζ = 0.1, fp32, t_end = 2 kyr.
- **Magnetic field:** uniform, B0 = 3.24 μG (plasma β = 3.31).
  - **par:** B ∥ x, so the cloud lies 18° off B (it is hit by a quasi-parallel shock).
  - **perp:** B ∥ z, so the cloud lies 79° off B (quasi-perpendicular).
- **Obliquity law** (`dsa_obliquity_dependence`, Pais+18):
  - g(θ) = ½[tanh((θ_crit − θ)/w) + 1], with θ_crit = 45° and w = 10°;
  - θ is the local shock obliquity from the finder normal;
  - θ_crit and ln w are traced, so their derivatives come out of the same reverse pass.
- **CR transport:**
  - `adv`: advective, v_red = 0;
  - `aniso`: field-aligned diffusion, κ_∥ = 1e27 cm²/s, κ_⊥ = 0, v_red = 2e4 km/s, monotonicity guard off (as in the paper's diffusive runs).
- **Observables:**
  - O_cloud: 1–10 GeV pion-decay luminosity within 1.5 R_cloud of the cloud centre;
  - O_rest: everything else.
- **Attribution:** a(x) = ζ ∂O/∂ζ(x) / O, from reverse-mode AD through MHD + CR + finder + DSA.
- **Checks:**
  - θ_crit and ln w derivatives against central FD (ε = 0.03/0.01 and 0.1/0.03);
  - region sums of a against FD of a ±10 % ζ change in each region (cloud r < R, rim R–1.5R, outside).
- **Resolution:** adv at 104³ and aniso at 96³ (R_cloud/dx = 5.2 and 4.8).
  - On the 11 GB cards the reverse pass ran out of memory at 112³ (adv, 9.2 GiB allocation) and at 104³ (aniso, 8.4 GiB).
  - At 64³ the finder misses the cloud shock (O_cloud 0.0035 vs 0.347), so 64³ is not usable for O_cloud.
- **Reference runs:** `OBL=0` gives the same magnetised run with g ≡ 1.

## Results

### 1. Advective transport: the cloud's γ-rays reflect the shock obliquity at the cloud

| | O_cloud on | off | on/off | O_rest on/off |
|---|---|---|---|---|
| adv, B∥x (cloud 18° off B) | 0.347 | 0.500 | **0.69** | 0.30 |
| adv, B∥z (cloud 79° off B) | 0.055 | 0.500 | **0.11** | 0.32 |
| aniso, B∥x | 0.104 | 0.162 | **0.64** | 0.33 |
| aniso, B∥z | 0.076 | 0.114 | **0.66** | 0.34 |

- **The field does not change the dynamics at β = 3.3.** With the switch off, both orientations give the same O_cloud to six digits (0.500069 vs 0.500070) and the same O_rest. Every on/off difference is therefore the obliquity law itself.
- **The obliquity law cuts the remnant's emission by about 70 % for either orientation.** Only the two caps along B stay bright (`obl_images_adv`).
- **For the cloud, the field direction sets the signal.** Turning B by 90° changes O_cloud by a factor of 6.3. 93 % of O_cloud is still attributed to injection inside the cloud in both orientations, so the cloud's own shock makes the signal, and the law decides how strongly.
- **The perpendicular cloud is much more sensitive to the law's parameters.** dlnO_cloud/dθ_crit is +4.16 per rad for B∥z against +1.34 for B∥x, and dlnO_cloud/dln w is +0.42 against −0.05. The quasi-perpendicular cloud shock sits on the steep tail of g, so the cloud flux there measures θ_crit and w, not ζ alone.

### 2. Field-aligned diffusion removes most of the geometric contrast

- **With κ_∥ = 1e27, the cloud's CRs come from outside.** Only 4–5 % of O_cloud comes from injection inside the cloud; 84–88 % (AD) or 91–93 % (FD) comes from the outside shell, mainly the quasi-parallel caps, whose CRs reach the cloud along the field lines (`obl_attribution_maps`, top right).
- **The obliquity effect on the cloud no longer depends on the orientation.** On/off is 0.64 for B∥x and 0.66 for B∥z, against 0.69 and 0.11 without diffusion. The cloud sees the average injection of the caps whose field lines reach it.
- **The orientation still matters through transport.** Even with g ≡ 1, O_cloud is 0.162 for B∥x and 0.114 for B∥z, because field lines connect the cloud to different parts of the shell.
- **Diffusion also spreads emission off the shell.** With diffusion the on/off emission per ψ bin no longer follows g. It flattens to a floor of about 0.25 at ψ > 45° (`obl_psi_dependence`a). Inside the shell, field lines through quasi-perpendicular cells cross the bright caps. CRs also leave the remnant along B (the bands in `obl_images_aniso`).
- **The reverse pass still finds g where CRs are injected.** The attribution of O_rest per unit solid angle follows g(ψ)/⟨g⟩ in all four runs, advective or diffusive (`obl_psi_dependence`b). The forward images mix injection and transport; the attribution separates them.

### 3. AD vs FD

| | dlnO/dθ_crit AD vs FD | dlnO/dln w AD vs FD | outside-region a: AD vs FD |
|---|---|---|---|
| adv, O_cloud | 0.2–0.6 % | 0–3.5 % | 0.031/0.041 (par), 0.036/0.035 (perp) |
| adv, O_rest | 0.7–0.8 % | AD 0.066/0.046 vs FD 0.058/0.038 (absolute 0.008) | 0.990 vs 1.008 |
| aniso, O_cloud | AD **6–10 % low** | 0–9 % | AD 5–8 % low |
| aniso, O_rest | AD **4.6 % low** | AD 0.060/0.045 vs FD 0.052/0.037 | AD 6 % low |

- **FD has converged:** the two step sizes agree to ≤ 0.4 % for θ_crit and ≤ 2 % for ln w.
- **Advective runs:** AD matches FD to ≤ 1 % for every sizeable derivative. The cloud-region sums agree to ≤ 0.6 % in all four runs.
- **Diffusive runs:** AD is low by 5–10 % exactly in the outside → cloud diffusive pathway; the in-cloud term is exact. This is the same diffusion-related AD bias the paper reports for κ (Sect. res_attribution; sensitivity_maps memory). With the monotonicity guard off, the likely cause is the derivative of the limiter or of the anisotropic flux. Not investigated further.
- **The ln w derivative of O_rest** is small (≈ 0.05) and AD is off by an absolute 0.008 in all runs. This is not relevant for the conclusions.

### 4. Resolution cross-check (aniso, B∥x, forward + FD only)

| | 104³ | 96³ |
|---|---|---|
| O_cloud | 0.1115 | 0.1044 |
| O_rest | 0.340 | 0.335 |
| dlnO_cloud/dθ_crit | +1.152 | +1.169 |
| dlnO_rest/dθ_crit | +2.407 | +2.449 |
| region split of O_cloud (cloud / outside) | 0.054 / 0.906 | 0.045 / 0.926 |

- Going from 96³ to 104³ changes the conclusions by a few percent at most.
- O_cloud itself is not converged (7 % between the two). This is the same cloud-shock resolution limit the paper already discusses.


## Resolution ladder (forward + finite differences, 2080 Ti, 2026-12-02)

Runs: `paper_adbias/queue.txt` (`L_fwd_*`). Logs: `paper_adbias/logs/L_fwd_*_N{128,160,192}.log`. Data:
`data/*/fwd_N{128,160,192}.npz`. Table printed by `paper/cr_paper1/figure_scripts/fig_convergence.py`.

| quantity | 96/104 | 128 | 160 | 192 |
|---|---|---|---|---|
| adv B∥x: O_cloud on/off | 0.694 | 0.749 | 0.785 | 0.793 |
| adv B∥z: O_cloud on/off | 0.110 | 0.093 | 0.082 | 0.079 |
| adv contrast x/z | 6.3 | 8.1 | 9.6 | 10.0 |
| adv B∥x: dlnO_cloud/dθ_crit (FD) | 1.35 | 1.07 | 0.90 | 0.81 |
| adv B∥z: dlnO_cloud/dθ_crit (FD) | 4.15 | 4.20 | 4.01 | 3.75 |
| adv in-cloud share (FD), x / z | 0.925 / 0.934 | 0.934 / 0.941 | 0.934 / 0.935 | 0.934 / 0.851 |
| aniso B∥x: O_cloud on/off | 0.643 | 0.578 | 0.513 | – |
| aniso B∥z: O_cloud on/off | 0.661 | 0.754 | 0.879 | – |
| aniso O_cloud with g≡1, x / z | 0.162 / 0.114 | 0.220 / 0.101 | 0.305 / 0.088 | – |
| O_rest on/off (all) | 0.30–0.34 | 0.30–0.34 | 0.30–0.36 | 0.30–0.32 |

Findings:

- **The field is dynamically irrelevant:** with g≡1 at 192^3, O_cloud is 1.34025 / 1.34024, equal to the hydro
  run at 192^3 (paper_sensitivity, 1.340).
- **Converged without diffusion:**
  - the in-cloud share (92–94 %; B∥z drops to 85 % at 192^3);
  - the B∥x on/off ratio (0.79 at 160 and 192);
  - the B∥z on/off ratio (0.08);
  - the contrast (≈ 10).
- **Still drifting without diffusion:** dθ for the parallel cloud (1.35 → 0.81) and, less, for the perpendicular cloud
  (4.2 → 3.75 at 192^3).
- **Diffusive on/off ratios do NOT converge up to 160^3.** They diverge with N (x: 0.64 → 0.51; z: 0.66 → 0.88).
  With κ_perp = 0 the cloud only receives CRs along the field lines through it. Numerical cross-field transport,
  which falls with N, is the likely reason (not tested).
- **Paper:** the res_obliquity text was rewritten accordingly; new Fig. `f20_convergence`.
- **Superseded claim:** the statement above in "Results 2" that diffusion makes the obliquity effect on the cloud
  orientation-independent (0.64 / 0.66) holds only at 96^3.

## Caveats

- **ψ is only a proxy for the local obliquity.** ψ is the geometric blast obliquity angle(x − x_SN, B), but the DSA uses the local finder normal. Near the cloud the shock wraps around it, which is the likely cause of the dip to 0.72 at ψ < 15° in adv B∥x (the cloud's direction is 18°). Not checked directly.
- **The field is uniform and the run stops at 2 kyr.** No turbulence and no field amplification.
- **The CR model has no hadronic or Coulomb losses** (as in the rest of Paper 1).
- **adv and aniso differ in resolution** (104³ vs 96³) because of the reverse-pass memory limit.

## Library fixes needed for this (uncommitted, values unchanged)

- **The NaN:** every MHD forward- or reverse-mode derivative was NaN, even for the zero tangent and with `OBL=0`. Runs with DSA off looked finite only because of JAX symbolic zeros. The cause is the √0 derivative of `jnp.linalg.norm(velocity)` at v = 0 in `_finite_volume/_magnetic_update/_magnetic_field_update.py`, which is the Strang-split `magnetic_update`.
  - **Fix:** `_safe_speed` with a double-`where`.
  - **Same guard elsewhere:** the shock-normal normalisation in `_modules/_cosmic_rays_grey/cr_grey_injection.py::shock_obliquity`.
  - **Check:** O_cloud at 64³ is bit-identical before and after the fix (3.53903e-3).
  - **Regression:** MHD and anisotropic-CR tests all pass after the fix (scratch `mhd_regression/`).
- **How it was found:** custom_jvp identity probes that print non-finite tangent counts at stage boundaries (`obl.py` `PROBE=1`). `debug_nans` stops at the while loop.

## Files

- `obl.py`: runs (`fwd|jvp|vjp|nan|piece N par|perp adv|aniso`, env `OBL`).
- Chains: `chain_adv.sh`, `chain_aniso96.sh`; `run_when_free.sh` takes only free GPUs and pins them by UUID.
- `data/{adv,aniso}_{par,perp}_B3.24[_obloff]/{fwd,vjp,state}_N{104,96}.npz`, plus the 64³ smoke runs and a 104³ aniso B∥x forward run.
- `pics/`:
  - `obl_attribution_maps`: a(x) summed along y, for O_cloud and O_rest in all 4 configurations;
  - `obl_psi_dependence`: (a) on/off emission per ψ bin vs g; (b) attribution per unit solid angle vs g/⟨g⟩;
  - `obl_images_adv`, `obl_images_aniso`: projected 1–10 GeV maps, off / on / ratio;
  - `obl_tables.md`: all tables.
- Logs in `logs/`.
