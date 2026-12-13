# Adaptive integration and disposal constraints in T2 fitting

December 13, 2026 · Orion for Astra · [Previous two-start investigation](2026-12-13-orion-revision-feasibility.md)

**Keep D-32, D-33 and D-35 available for prediction comparisons. Flag their fast insulin rates as unresolved.** Both starts pass the numerical checks on each equation. Increasing the maximum resolvable rate from 2 to 32 per minute made little difference to forecasts, and every optimizer followed that limit all the way up. The excessive early insulin peak on the 150 g meal survived.

## Where the disposal constraints came from

The T2-easy public description defines total disposal \(U\), supplies its insulin-independent contribution \(U_{ii}\), and requires delayed insulin action on the dependent part. The task asks for consistent declared domains and signs. It gives no numerical intervals for the four or five disposal coefficients.

1. [Construction](../../src/autoformalism/research/discovery_systems.py) forms \(U=U_{ii}+c+s(a+|b_0|M+\sum_j b_j z_j)\) in these cases. The insulin memory \(M\) and covariates \(z_j\) are standardized. The memory gain is nonnegative. The intercept and other slopes are signed. A positive memory gain alone cannot ensure a positive component.
2. [Public domain interpretation](../../scripts/public_target_bounds.py) treats absolute insulin concentration and one-way total disposal as nonnegative. [Replay](../../src/autoformalism/research/discovery_checks.py) also checks \(U-U_{ii}\ge0\) at recorded samples. The [meal removal audit](../../src/autoformalism/research/staged_fitted_direction.py) checks total \(U\ge0\), records the minimum component and checks the glucose response. This audit holds tissue glucose, endogenous production and other supplied histories fixed while removing the meal. The resulting combination has no observed counterpart.
3. [Fitting](../../src/autoformalism/research/revision_feasibility.py) already enforces these sign and output restrictions in the conditional readout solve. For each proposed state trajectory the readout is affine in the free magnitudes and signed coefficients. Each lower bound on the curve becomes a linear inequality on those coefficients. The 0.001 training SD margin is a numerical precaution. No artificial trajectory contributes a target error.

### What if nonnegative dependent disposal is required on meal removal too?

I froze all dynamics and re-solved only the disposal coefficients for the seven previous fits with a negative dependent component. The stronger control applies the same \(U\ge U_{ii}\) floor plus the margin to both sets of schedules. All seven passed the original checks and the stronger floor on both replay grids. The glucose and insulin predictions were identical sample for sample, including with the meal removed.

| Model | Minimum no-meal dependent disposal before → after | Training disposal NMSE before → after |
|---|---:|---:|
| A-14 | −0.998 → 0.00204 | 0.00623 → 0.01065 |
| A-16 | −0.998 → 0.00204 | 0.00674 → 0.01072 |
| A-28 | −0.998 → 0.00204 | 0.00655 → 0.00979 |
| A-29 | −0.998 → 0.00204 | 0.00792 → 0.01146 |
| D-27 | −0.729 → 0.00193 | 0.01302 → 0.01380 |
| D-28 | −0.998 → 0.00193 | 0.00642 → 0.00910 |
| D-29 | −0.998 → 0.00193 | 0.00878 → 0.01192 |

Median relative changes across the seven fits were +44.7% for disposal NMSE and +3.89% for overall training NMSE. This isolates the cost with fixed dynamics. A full joint refit could have a different trade-off. These are sampled checks. Keep the stronger floor explicit when the contract declares a one-way component on such schedules. Keep this control distinct from the original scoring rule. No new default or benchmark requirement was added.

## Adaptive numerical resolution

D-32, D-33 and D-35 were the only three previous fits with a binding numerical rate limit. The new experiment used the two saved branch endpoints for each, including the D-33 restart. The protected fitting loss, expressions, input knots and twelve fitting events remained fixed. There were two matched policies.

* **Fixed ceiling.** Refine the integrator and resume optimization with the maximum insulin relaxation rate held at 2 per minute.
* **Adaptive ceiling.** Refine the integrator and let the rate grow to \(m/\max\Delta t\) at \(m\) RK4 substeps per sampling interval. This keeps the diagonal relaxation term within \(hk\le1\). Coupled stability still requires independent checks.

Both use gain/rate coordinates for the incoming insulin terms. Keeping those ratios fixed initially preserves the approximate fast response. Each optimizer stage uses a fixed grid, with up to 1,500 calls including finite differences. After a successful stop, the runtime doubles the substeps only if the endpoint passes the independent checks and the rate is within 0.001% of its ceiling. A failed stage or a different retained checkpoint withholds a stronger conclusion. An interior rate ends refinement. At the compute limit of 32 substeps, a binding rate is recorded as unresolved. In a synthetic triangular-pulse control with a known rate of 5 per minute, the fit hit 4, then recovered 5 within 0.1% and stopped at 8 substeps.

The fitted resolution is preserved through terminal replay, the meal and infusion removal checks, and forecasting. I rescored the old and new endpoints on a common 32/64 grid. Both starts met the previous two-start and matched-response rules in both arms. The largest discrepancy across the six adaptive fitting replays was below \(1.8\times10^{-7}\) training SD, with the acceptance threshold unchanged at 0.01. The no-meal dependent disposal minimum exceeded 0.35 in all six adaptive fits.

| Model | Training NMSE fixed → adaptive | Omitted NMSE fixed → adaptive | Paired insulin RMSE fixed → adaptive | 150 g insulin peak error fixed → adaptive |
|---|---:|---:|---:|---:|
| D-32 | .036044 → .035800 | .025724 → .025512 | .490 → .422 | −21 → −21 min |
| D-33 | .036059 → .035804 | .025714 → .025505 | .390 → .395 | −21 → −21 min |
| D-35 | .034283 → .034076 | .025958 → .026022 | .564 → .517 | −20 → −21 min |

The comparison uses the refitted fixed-ceiling control. For D-35, its own continuation had already lowered omitted NMSE from .026291 to .025958. Using yesterday's checkpoint as the only comparison would have overstated the benefit of releasing the rate. All three share the same four previously examined training omissions (000, 004, 008, 014). None contains external insulin. Training choices were sealed before scoring omissions. Official validation and test remained closed.

## What the rate limit tells us

For \(\dot I=k(S-I)+\sum_j g_j u_j\), a very fast relaxation can resemble \(I\approx S+\sum_j(g_j/k)u_j\) away from sharp transitions. At 32 per minute the time constant is 1.875 seconds. Observations here are a minute apart.

I doubled each retained adaptive rate again to 64 per minute with all other parameters frozen, then repeated the check with its input gains doubled too. The 64/128-grid results below use training rows only and measure **change in predicted insulin relative to the original fit**. These probes are diagnostic and cannot replace the fitted model.

| Model | Maximum change with rate alone | Maximum change with rate and gains | Relative protected loss improvement with both |
|---|---:|---:|---:|
| D-32 | 7.60 pmol/L | 0.279 pmol/L | 0.047% |
| D-33 | 7.67 pmol/L | 0.279 pmol/L | 0.019% |
| D-35 | 7.64 pmol/L | 0.267 pmol/L | 0.050% |

The data put much stronger pressure on the effective input response than on these individual fast rates. The small remaining descent means a finite unconstrained optimum has yet to be demonstrated. A global nonidentifiability claim would require further evidence.

The adaptive arm used 2,414 residual calls compared with 2,712 for the fixed ceiling. Accounting for trajectories and substeps, its scheduled integration work was about 1.60 times as large. The final 16 → 32 refinement alone consumed 47% of its integration work and reduced protected loss by 0.040–0.102%. These counts exclude verification and do not measure wall time. For a general fitter, retain the reliable coarser checkpoint when the prediction change and attainable gain are small on independently verified grids. Separately mark the rate as weakly constrained and retain the original equations. We have yet to calibrate a general stopping threshold.

## Reproduce or resume

Use the frozen fitting receipts prepared at `de3f81e`. The new scripts check the old input and per-branch identities, and record new solver hashes and mesh choices. Historical launchers remain pinned to their own source versions. The default fitting grid for other requests remains 2/4. All generated results stay local.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.assess_adaptive_revision --workers 6
.venv/bin/python -m scripts.check_revision_rate_support
.venv/bin/python -m scripts.check_disposal_floor
```

[Matched comparison](../../output/orion-adaptive-revision-20261213-v2/summary.json) · [Rate probes](../../output/orion-adaptive-revision-20261213-v2/rate-support/summary.json) · [Stricter disposal control](../../output/orion-disposal-floor-20261213/faac8632f479/summary.json)
