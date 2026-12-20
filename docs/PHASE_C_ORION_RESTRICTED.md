# Preserving the unforced trajectory during a timing revision

20 December 2026 · Secondary explanatory control

The [first clock comparison](PHASE_C_ORION_REENTRY.md) improved one pulse but worsened the zero-command trajectory in the same omitted group. The new multiplier was identically one at rest. This prompted the following final, bounded development control. Its design uses the previous result. It is not an independent replication.

## Frozen design

Start from the exact original, unpolished parent used at each assignment in the first comparison. Keep the same two omission schemes, full fit and separate synthetic control. Use the same training-only eligibility, grids, free-rollout objective, optimizer, 320-evaluation cap per arm, same nominal starting point, numerical checks and scientific abstention. Only the set of free parameters changes. Never use a later result as a start. Train both the unchanged and nested clock graphs. No retries, post-score changes, task switches or request-dependent model choices.

Require the raw command origin to be exactly zero, so an all-zero supplied command remains zero in normalized coordinates. Keep every normalization constant fixed. Verify that the filtered signal is initially zero and its derivative vanishes identically at zero command and zero memory. Input-shape bounds must exclude zero. Substitute this invariant subspace into the entire evaluated right-hand side with all other states and coefficients symbolic. Stack the result with the shared initialization map. Freeze every coefficient with a structural dependence in this stack. The remaining coordinates can be adjusted simultaneously because none occurs in the restricted expression graph. Include the new multiplier coefficient only for the edited fit, and preserve any other fixed coordinates. Do not make this decision by comparing small numerical derivatives to a threshold.

For a zero command the memory remains zero. The two models therefore solve identical differential equations with identical initial values for every measured start. Uniqueness implies equality at all times. This statement covers a command held at zero from initialization. It does not cover the post-pulse tail, a constant nonzero command, or alternative normalizations. As independent implementation checks require exact equality of all four replayed state histories for zero commands on all distinct fitting grids and measured starts. Require all held zero-command forecasts to match their originals after locking. Abort if invariance cannot be verified.

Compare the new gain tangent to the **full** original nuisance space as before. Preserve both the original 1% and 0.001 SD local separation requirements, 0.01 SD deletion effect, training NMSE and risk margins, and protection of already-good events. Report raw refit and edit including failures, protected unchanged and automatic policies. Reuse the same coverage, post-start NMSE and extremum timing summaries. Lock all decisions and all forecasts before scoring. Do not inspect new outcomes for selection, read a private model or use official data.

## What the restriction proves

The implementation uses the existing analytic fields. CasADi traces their dependencies with every coefficient and the three remaining states symbolic. It first checks that a zero command at the external interface is also zero after normalization and that the command filter has zero initial state and zero derivative there. For the two supported smooth graphs, all denominators in this substitution are well defined over the recorded coefficient boxes. The filter equation reduces to a stable homogeneous linear ODE. Its unique trajectory is zero. Structural dependencies of the remaining field and start map therefore determine a sufficient set of coefficients to freeze. No ranking by fitted magnitude enters this mask.

For the cubic loop 10 of 22 original coordinates were available. For the bounded loop 9 of 22 were available. The new gain adds one free coordinate in either. For example, command filtering rate can move because it multiplies an identically zero mismatch at rest. Output decay and shared initial conditions remain fixed. In the revised graph the clock equals exactly one along the zero-command trajectory. These statements concern the model's own predictions. An error in the original resting trajectory will also be preserved.

The argument applies to the two analytic fields and the shared initialization contract implemented here. Extending it to other fields requires identifying an invariant subspace and checking valid symbolic simplifications and domains again. A numerical derivative of zero at a particular optimum would be insufficient.

## Outcome

**The resting trajectory was preserved exactly. The earlier gain on the pulse disappeared.** In the previously affected group the three resting trajectories had mean NMSE 0.04879 originally and after both restricted fits. With an unrestricted timing edit the earlier mean was 0.08624. For the pulse, the corresponding errors were 0.06005 originally, 0.03600 after unrestricted editing, 0.06177 for the restricted edit and 0.06005 for the restricted unchanged-graph fit actually retained. The [paired trajectory plot](../output/orion-restricted-20261220/comparison.pdf) compares the two raw timing edits to the parent at the same measured start.

Here the restricted edit reduced fitting NMSE from 0.06127 to 0.06034 and training risk from 0.06171 to 0.06081. These reductions missed the 5% margins. The unrestricted fit required a substantially different set of shared coefficients to achieve its earlier pulse prediction. One optimization from the parent cannot prove that every other parameter combination faces this trade-off.

Across all assignments the automatic policy admitted **zero** timing edits. It accepted an unchanged-graph refit in all four event folds and in three grouped folds. For the full fitting set the policy chose a numerical refit with effectively unchanged training NMSE, 0.06204. The full edit reached 0.06183. The separate synthetic control kept the original. All scientific assessments remain unresolved.

### Forecasts

All NMSEs use the fitting subset's variance, with time zero excluded from error. The timing column averages the absolute timing errors of the post-start maximum and minimum as a fraction of trajectory duration. Statistics other than mean use the available forecasts. The protected unchanged model and automatic model coincide on every request.

| Split | Arm | Coverage | Mean | Median | Worst | Timing |
|---|---|---:|---:|---:|---:|---:|
| Event | Original | 16/16 | 0.415169 | 0.138971 | 2.551094 | 0.212240 |
| Event | Restricted refit | 16/16 | 0.403182 | 0.138971 | 2.550940 | 0.212396 |
| Event | Restricted edit | 12/16 | — | 0.138971 | 0.722489 | 0.182917 |
| Event | Automatic | 16/16 | 0.403182 | 0.138971 | 2.550940 | 0.212396 |
| Command | Original | 16/16 | 0.641401 | 0.264092 | 2.856238 | 0.178385 |
| Command | Restricted refit | 16/16 | 0.640148 | 0.255145 | 2.853698 | 0.179167 |
| Command | Restricted edit | 16/16 | 0.657837 | 0.261014 | 2.851013 | 0.178750 |
| Command | Automatic | 16/16 | 0.641139 | 0.257022 | 2.853698 | 0.179323 |
| Synthetic | Original | 4/4 | 0.991901 | 0.700156 | 2.259574 | 0.286875 |
| Synthetic | Restricted refit | 4/4 | 0.991907 | 0.700158 | 2.259590 | 0.286875 |
| Synthetic | Restricted edit | 4/4 | 0.995147 | 0.682430 | 2.329786 | 0.285625 |
| Synthetic | Automatic | 4/4 | 0.991901 | 0.700156 | 2.259574 | 0.286875 |

### All omitted fitting subsets

| Omitted fold | Original | Restricted refit | Restricted edit | Automatic | Why the edit was rejected |
|---|---:|---:|---:|---:|---|
| Event 0 | 0.288947 | 0.285309 | 0.287696 | 0.285309 | Weak local separation at both endpoints and both margins missed |
| Event 1 | 0.960425 | 0.960137 | — | 0.960137 | Fitting rollout disagreed with the refined grid |
| Event 2 | 0.226921 | 0.217790 | 0.292585 | 0.217790 | Both margins missed |
| Event 3 | 0.184382 | 0.149494 | 0.154202 | 0.149494 | Both margins missed |
| Command 0 | 0.051605 | 0.051605 | 0.052034 | 0.051605 | Both margins missed |
| Command 1 | 1.142224 | 1.147772 | 1.128752 | 1.147772 | Both margins missed |
| Command 2 | 1.110933 | 1.104337 | 1.206261 | 1.104337 | Weak final separation, higher risk and one protected event harmed |
| Command 3 | 0.260842 | 0.256880 | 0.244302 | 0.260842 | Weak initial separation and training NMSE margin missed |

The event mean improved by 2.9%, with eight wins, five losses and three ties. The command mean changed by just 0.04%, with three wins, six losses and seven ties. Both designs reuse the same events. Neither showed a clear improvement in global extremum timing. The worst event remained difficult. The intervention restriction is useful as an exact preservation guarantee, with insufficient evidence to add the timing term to the primary pipeline. This concludes the control without changing any decisions.

## Verification and reproduction

- Compared 62 pairs of full four-state histories on zeroed commands from the distinct grids and measured starts of each fitting subset. Hashes matched for each trial, including the subsequently rejected numerical fit.
- Compared the two restricted arms to the original on all six zero-command requests across the two designs. All 12 comparisons matched exactly. They cover three distinct original events.
- The 36 original forecasts matched the preceding comparison. Independent arithmetic reproduced 176 available arm-event NMSEs to 8.89e-16 and every timing score exactly. Four raw edit forecasts were unavailable. The maximum DOP853 discrepancy was 4.32e-6 fitting SD or less.
- The restricted control and edit used 390 and 677 optimizer evaluations respectively across ten paired fits. Only the command 3 edit reached its 320-evaluation ceiling. The initial three-worker fitting stage took about 59 seconds, excluding parent construction and later prediction and scoring. One-worker resume and repeat scoring returned identical digests.

Use the same original source paths and thread settings as [the paired comparison](PHASE_C_ORION_REENTRY.md). The only new root is the restricted experiment. The driver regenerates the assignment and reads the original parent fit receipts. It does not use earlier forecast scores in its training or acceptance rule.

```bash
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
X=output/automatic-construction-20261220
set -- --root output/orion-restricted-20261220/run --public "$PUBLIC" \
  --nested output/orion-nested-20261220 --grouped output/orion-grouped-20261220 \
  --v3 output/orion-stability-20261220/panel --v4 output/orion-cycles-20261220/panel \
  --parent "$X/schedule-extrapolation" --supplement "$X/plateau-supplement" \
  --synthetic output/orion-probe-20261220/locked/public \
  --interval "$X/probe-fixed/add/interval-review"
python -m scripts.orion_restricted.panel --workers 3 --stage fit "$@"
python -m scripts.orion_restricted.panel --stage freeze "$@"
python -m scripts.orion_restricted.panel --stage score "$@"
```

The package also exports `fit(text, rows, checkpoint=..., prior=...)`, `verify`, `selected` and `predict` with the paired comparison's interface. It requires the same public role contract. A nonzero centering offset causes abstention.

| Record | SHA-256 identifier |
|---|---|
| Preregistered text in local protocol.md | `4194e23cc4e2dcc8695ba54edb3e4b9bad946d6ac407381293bcf07b33d1c84d` |
| Decisions | `598b1139f38c8c929c71a96236b4e027393073f1751eb95e7e9a783784bbb917` |
| Forecasts | `b40d764c6f4a42c6c4f03791faf145fb3453c281c35f0cdc98c8327f84f059e0` |
| Zero-command checks | `9fd236bba6e283c9b4e73f1d683f15c9db21ffd45b2aab9fc70b2d65258a099f` |
| Scores | `fff1863387dc081df9a0152a55c22bbe94b38d4b7c851a1479934b0675635e93` |
