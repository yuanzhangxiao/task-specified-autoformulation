# When do two fitted oscillators warrant a forecast warning?

## Finding

**The equations reveal a change in extrapolation risk. They do not establish which forecast is more accurate.** On fitting fold 1 the [cubic oscillator](PHASE_C_ORION_STABILITY.md) had a lower training criterion than the [bounded cycle](PHASE_C_ORION_CYCLES.md), 0.01808 versus 0.04229. The criterion included waveform loss, a small input-rescaling check and a penalty for output-range excursions on sustained commands. It did not measure uncertainty in the timing of a new cycle.

On that fold the two models were within 0.340 fitting standard deviations of each other in RMS on **every fitting schedule**. They differed by 1.156 to 1.724 SD on **all four synthetic sustained commands**. Both fits also had parameter directions with large effects on these commands relative to their effects on the fitting curves. A warning and both conditional forecasts are warranted. Reversing the ranking or asserting that one family is the right mechanism would need further evidence.

The earlier scores and the fact that this fold posed a selection problem were already known. The calculation was specified before running the probes. There is no new selection policy, forecast submission or accuracy assessment here. It is a retrospective diagnostic on existing development fits.

## Information boundary and probes

Use only the two primary models saved in each decision, the public fitting design and the prescribed synthetic inputs. The loader checks the original decision digests and uses the common complement reader. That reader parses the public training packet to recover the fitting rows and verify their receipt. It passes only the time grids, commands, measured starts and empty auxiliary and covariate mappings to the diagnostic. Future observations are excluded by schema. No omitted-event schedule, prediction or error enters the computation. No new fit, official validation, test or simulator access is involved.

For each fitting subset use its median duration, grid count and measured start. Begin at zero in scaled command coordinates. At one quarter of the duration apply either sign of 0.5 or 1.0, ramping over one interval. Maintain it to the end, or return to zero after one eighth of the full duration, also over one interval. These eight artificial schedules are identical across the two laws. They are scenarios, with no assigned probabilities.

## Local amplification

Let $J_i$ be the Jacobian of the standardized output after initialization on fitting event $i$, with $m_i$ samples. Scale each parameter by the width of its allowed interval. Include shared initial values. Hold the output decay fixed when estimated separately from a matched-start contrast. Treat the rest of the law's parameters as variable, including any provisionally fixed gains at a retained checkpoint. Use free time integration throughout.

With $n$ fitting events and probe Jacobian $J_*$ define

$$
 A = \frac{1}{\sqrt n}
 \begin{bmatrix}J_1/\sqrt{m_1}\\ \vdots \\ J_n/\sqrt{m_n}\end{bmatrix},
 \quad B=J_*/\sqrt{m_*},\quad
 G_* = \sup_{d:\|Ad\|>0}\frac{\|Bd\|_2}{\|Ad\|_2}.
$$

This answers a concrete question. How much can an infinitesimal coefficient change move one synthetic waveform per unit movement of all fitting waveforms? It compares changes in predicted curves. It does not use the observed residuals or assume a noise distribution.

For each fitting event $i$, $\|Ad\|^2\ge\|J_i d\|^2/(n m_i)$ by construction. Hence its own gain cannot exceed $\sqrt{n}$. A larger synthetic gain means some direction has a larger amplification than is possible for any one of the fitting events. This is an exact local comparison for the fitted equations and chosen grids. It gives no confidence level or guarantee that a lower gain predicts lower error.

Compute the thin singular value decomposition $A=U\Sigma V^\top$. For full column rank the gain is $\|BV\Sigma^{-1}\|_2$. Directions smaller than $10^{-8}$ of the largest singular value are treated as numerically unresolved. If their contribution to the probe exceeds $10^{-8}$ in relative Frobenius norm, the code withholds a finite claim. A supplementary calculation replaces $\sigma_i$ by $\sqrt{\sigma_i^2+(10^{-4}\sigma_1)^2}$. The full-rank unconstrained ratio is invariant to invertible linear parameter changes. The numerical rank and the regularized calculation can depend on scaling.

### Bound-aware supplement

The first pass allowed changes in every coefficient direction and, separately, fixed every coefficient touching a bound. These choices reversed the ordering of the largest sustained gains in fold 1. The second pass therefore allowed inward movement at bounds. This was a follow-up to the first diagnostic. A coordinate was treated as active if recorded active by the fitter or within $10^{-7}$ of its box width from a limit.

For each subset of active coordinates set the corresponding displacements to zero. On that face compute the leading ratio and check whether the maximizing direction, or its negative, points inward at the remaining active coordinates. This covers the full-rank case with simple leading singular values. The maximizer lies in the relative interior of some face, where it is a local maximum of the generalized Rayleigh quotient on that linear subspace. Such a maximum attains the largest generalized eigenvalue. The implementation withholds a result on unresolved degeneracy, deficient rank or more than six active constraints. These limits keep the diagnostic small.

## Results

Entries below report maximum RMS differences in output SD and maximum feasible local gains. Both wording variants produced identical results. The first four rows use 12 fitting events each, giving the envelope 3.464. The full design has 16 events and envelope 4.

| Fitting subset | Model difference on fitting events | Largest sustained difference | Holds exceeding fitting maximum | Sustained gain v3 / v4 | Pulse gain v3 / v4 |
|---|---:|---:|---:|---:|---:|
| Fold 0 | 0.478 | 0.380 | 0/4 | 5.39 / 5.88 | 4.00 / 4.92 |
| Fold 1 | 0.340 | 1.724 | 4/4 | 13.98 / 15.75 | 6.54 / 5.46 |
| Fold 2 | 0.571 | 1.080 | 2/4 | 10.22 / 16.34 | 3.99 / 11.99 |
| Fold 3 | 0.700 | 0.961 | 1/4 | 5.70 / 19.13 | 4.01 / 4.74 |
| Full | 0.627 | 0.423 | 0/4 | 5.21 / 4.86 | 3.10 / 3.52 |

The sustained comparison in fold 1 is particularly informative.

| Scaled command | Difference in SD | Feasible gain v3 | Feasible gain v4 |
|---:|---:|---:|---:|
| −1.0 | 1.724 | 13.98 | 13.73 |
| −0.5 | 1.598 | 13.31 | 15.75 |
| +0.5 | 1.333 | 4.36 | 4.24 |
| +1.0 | 1.156 | 3.24 | 5.82 |

The two signs produce different sensitivity. The strongest gains occur on negative sustained inputs in both families. With bounds ignored, their maxima were 13.98 and 16.71. With active coefficients fixed, they were 11.94 and 10.02. A one-sided check matters. The estimate over inward directions is slightly higher for the bounded cycle in the worst case, and the ordering switches with the waveform. Neither the gain nor small command-rescaling errors measure structural bias. Even a full-rank local Jacobian can coexist with substantial disagreement.

On all fitting configurations the numerical Jacobians had full column rank. Repeating the relaxed and fixed-bound calculations at doubled resolution changed the reported gains by less than 0.12% relative. For the strongest inward sustained direction of every model and subset, a separate free simulation with a feasible perturbation targeting at most $10^{-5}$ fitted-waveform RMS reproduced the linearized ratio within 0.025% relative. This checks the derivatives locally. It does not verify finite extrapolation accuracy.

## Reproduction

Run one local worker. Set `P1` and `P2` as in the [bounded cycle study](PHASE_C_ORION_CYCLES.md). Each source directory must contain its original decisions and plan. The diagnostic reads no prediction or score file. The analysis and inward supplement checkpoint each comparison under independent identities.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
A=output/orion-stability-20261220/panel
B=output/orion-cycles-20261220/panel
D=output/orion-pressure-20261220
.venv/bin/python -m scripts.orion_pressure --first "$A" --second "$B" --root "$D/analysis" "$P1" "$P2"
.venv/bin/python -m scripts.orion_pressure_faces --first "$A" --second "$B" --root "$D/faces" "$P1" "$P2"
```

Single-worker wall time was about 17 seconds for the two-grid probe bank and 21 seconds for the inward supplement across both panels. Each reproduced its original digest on cached resume.

| Local artifact | Content digest |
|---|---|
| Initial diagnostic plan file | `e599a02e7bbb3e079a4902820ce8984440a0864e2f3f2a042c3ed09e9aaadce9` |
| `analysis/pressure.json` | `936ba8349b9fc0619c8ede3d79ef97125273b5f4f5f786b8efbc0c605edcda79` |
| `faces/faces.json` | `5a7ccb2ae9c1db1ce323d8ce8014e0743c4350251faafbfcb3763a9bf9007505` |
