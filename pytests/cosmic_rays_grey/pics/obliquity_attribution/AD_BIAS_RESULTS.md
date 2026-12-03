# AD-vs-FD bias with CR diffusion: diagnosis (2026-12-02)

**Question:** why is AD 6 % low for d ln O / d ln zeta in the diffusive SNR-cloud run? The paper had
attributed it to "shifted shock cells" without isolating it. The same error shows up in the obliquity
runs (aniso), and the κ derivative is off by 29–43 %.

**Method:** `diag_bias.py` is `paper_item2/validity.py` plus env switches. It compares the forward-mode
tangent of O_cloud and O_rest with respect to a global ln zeta (one JVP) against central FD of the
adaptive code. Common settings:

- 112^3, fp32, 20 pc box, guard off, t = 2 kyr;
- one config switch per run;
- 2080 Ti, only free GPUs (`dispatch.py`, compile lock shared with `paper_obliquity`).

Table: `python summary_bias.py` (from `data/b*.json`).

| run | AD/FD-1 O_cloud | O_rest | note |
|---|---|---|---|
| b00 fiducial (eps 0.03/0.01/0.003/0.001) | -6.4/-6.4/-6.3/-6.1 % | -5.7/-5.6/-5.5/-5.2 % | FD stable in eps -> smooth response, AD misses part of it |
| b01 no cloud, no clumps | (-6.1, cloud region empty) | -5.6 % | **cloud not the cause** |
| b02 zeta = 1e-3 | -0.06 % | -0.04 % | needs CR back-reaction |
| b03 advective | +1.0 % | +1.2 % | needs diffusion |
| b10 kappa 3e26 | -2.4 % | -1.7 % | grows with kappa |
| b11 kappa 3e27 | -12.9 % | -12.3 % | grows with kappa |
| b04 cr_entropy off | -4.0 % | -3.7 % | |
| b05 dsa_mach_cr_aware off | -6.2 % | -5.6 % | |
| b06 stagewise relaxation | -6.5 % | -5.9 % | |
| b07 flux_realizability_cap off | -6.4 % | -5.7 % | cap never active (same O) |
| b08 cr_limiter MINMOD | -7.9 % | -7.8 % | |
| b09 dsa_area_weighting off | -5.7 % | -5.0 % | |
| b13 dsa_sampling_at_shock off | -5.2 % | -4.8 % | |
| b14 dsa_continuous_normal_surface off | -6.3 % | -5.7 % | |
| **b12 dsa_adaptive_shock_sampling off** | **+0.5 %** | **+1.3 %** | **removes it** (but O_cloud 0.60 vs 1.30) |

## Cause

The adaptive pre-shock walk is `shock_finder3D/_shock_zones.get_post_pre_shock_values_adaptive`, with
`extend_monotone` (on in DSA) and `pre_extension_drop_ratio` 0.7.

1. It leaves the shock zone and continues while the pressure still falls by more than 2 % per step, within the convex foot.
2. It stops at an integer step.
3. With diffusion, the CR precursor makes the upstream pressure fall over several cells.
4. So the stopping cell moves with zeta, and with it the sampled pre-shock state and Mach number.
5. AD treats the stop as fixed.
6. Over the shock surface the many small jumps add up to a smooth response, which FD sees down to eps = 1e-3 and AD never does.

The error scales with the precursor width (kappa). Fixed-distance sampling is not a remedy: it samples
inside the precursor and halves O_cloud.

Possible fix (not implemented): a differentiable stopping point. Interpolate the walk end linearly
between the last two steps where the criterion is crossed, or use a straight-through soft weight over
the steps.

**Pending:** b15 tests whether the kappa AD error (29–43 % in the paper) has the same cause
(adaptive off, PARAMS=zeta,kappa, eps 0.03).

## Paper (2026-12-02)

- Sect. res_attribution:
  - new paragraph "Cause of the diffusive error" + Table `tab:bias`;
  - validity paragraph corrected (the clumps are not the cause);
  - "What carries over" updated.
- Sect. res_gradients remark updated.
- res_obliquity accuracy todo replaced.
- Conclusions: gradients bullet and a new limitation.
