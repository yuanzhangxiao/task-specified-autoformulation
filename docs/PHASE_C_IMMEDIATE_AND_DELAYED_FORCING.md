# Testing an immediate and a delayed effect in the same equation

**Using the existing memory state made the CSTR-hard temperature reversal possible. Nine constrained fits reproduced it, and all nine failed an earlier fitting requirement. The scalar parent remains the selected forecast on the original training split.** The experiment compared the same three input features and the same rate pairs in each nonlinear policy. [Equations, trajectories and individual decisions](../output/witness-memory-paths-20261205/cstr-hard/REPORT.html)

## What the algorithm changed

Let \(L\) be the scalar temperature rate inherited from the previous fit, \(u\) the previously selected driver, and \(\phi\) one automatically nominated centered square or product of supplied inputs. The algorithm added one coefficient to the equation for the existing memory state:
\[
\dot T=L+z+\beta\phi,\qquad
\dot z=g(u-\bar u)-dz+\eta\phi,\qquad
T(0)=T_{\rm observed}(0),\quad z(0)=\zeta .
\]
The direct-only equation has \(\eta=0\). The affine-memory control has \(\eta=\beta=0\). All coefficients, the positive memory decay and the hidden initial value are shared across interventions. The scalar starting structure and feed-temperature driver came from earlier training work. The experiment supplies the two possible placements of a feature. The data determine which features, bounds and rates to try. No proposer calls or private simulator information enter this revision. A lag that improves a forecast still needs a physical interpretation to establish the public reactor mechanism. [Previous experiment and scalar equation](PHASE_C_WITNESS_NONLINEAR_FORCING.md)

1. Split the 16 public training interventions as before. Fit on eight even- or odd-indexed events. For each fitting group use four of the remaining events for selection and four for confirmation, then swap their roles. The rotations reuse interventions.
2. On fitting data, reproduce the four-event test for affine equations. Enumerate all squares and pairwise products of supplied inputs. Activate this revision when the observed weighted target difference changes sign and the entire vocabulary of direct terms is proven incapable of that reversal at any rates. Reuse the fitting-only list of terms that break the original zero-difference prediction. On CSTR-hard the even group supplied feed-temperature squared, jacket-feed-temperature squared and their product. The odd group supplied no such case.
3. Start each feature at the best previously eligible affine-memory rate pair on the same eight fitting events. If none qualified, start at the common fitting pilot. The direct-only and both-path policies spend the same 48 rate pairs, divided equally across the nominated terms. Each cell fits all remaining coefficients jointly. Earlier affine and direct-only fits were replayed from their fitting receipts. They cost the same number of rate slots in the policy comparison. Finding the common starting rate originally required the 48-cell affine control and the shared pilots.
4. Compare standard whole-event fitting with a second, equally budgeted fit of the same both-path equation. The second fit adds linear inequalities requiring the correct signs and at least half the observed magnitudes at the two fitting extrema of the weighted temperature difference. Half is an experimental setting. Both fits protect the quiet-event envelope and four previously identified signed temperature changes. The measured target is used as an initial condition during forecasting. Subsequent predictions depend only on the model and supplied input histories.
5. Keep the previous promotion criteria. A fit must stay under the mean fitting NMSE limit of 0.10, preserve earlier passing shapes, and meet the selection requirements. Seal every decision before scoring the four confirmation events. Record the weighted reversal independently for every verified fit. Failure of a numerical solve at a fixed rate remains unresolved.

## Forecast decisions

| Policy on the eight fitting events with the reversal | Rate pairs | Verified fits | Correct signs at both measured extrema | Eligible for selection |
|---|---:|---:|---:|---:|
| Affine memory | 48 | 20 | 0 | 1 |
| Direct quadratic term only | 48 | 22 | 0 | 3 |
| Immediate and delayed quadratic term | 48 | 21 | 0 | 6 |
| Same two paths, with signed fitting constraints | 48 | 9 | 9 | 0 |

Reusing the previously qualifying rates gave the direct-only search three fitting-screen survivors on its 48-slot budget. The earlier equal-breadth search had zero because it missed that rate pair. The unconstrained two-path fits produced six survivors and missed the measured reversal in every verified fit. The nine sign-constrained fits preserved the explicitly enforced turns and quiet envelope. Seven exceeded the fitting NMSE ceiling. The other two lost previously passing shapes. The remaining 39 guided cells comprised 27 fixed-rate numerical infeasibility results and 12 unresolved solves.

For example, the guided feed-temperature-square model predicted **+0.675 K at 25.7 and −0.166 K at 27.0**, against +1.351 K and −0.333 K observed. Its fitting NMSE was **0.09023**. It lost seven previously passing shape checks across fitting events 006 and 008, including late recovery on both and terminal temperature on 008. The guided cross-product example had fitting NMSE 0.08441 and lost eight checks.

| Confirmation NMSE of the returned forecast | Scalar policy | Affine memory | Direct-only | Both paths | Both paths, signed fit |
|---|---:|---:|---:|---:|---:|
| Original split | scalar .00409 | scalar .00409 | scalar .00409 | scalar .00409 | scalar .00409 |
| Same fits, swapped selection and confirmation | scalar .01731 | memory .02935 | direct .02603 | both .02740 | scalar .01731 |
| Odd fitting events, first selection | scalar .12697 | memory .12057 | memory .12057 | memory .12057 | memory .12057 |
| Odd fitting events, swapped selection | abstained | abstained | abstained | abstained | abstained |

On the odd fitting group all three nonlinear policies reused the affine-memory choices because the revision trigger was absent. Those rotations evaluate the fallback. The alien-device control had no qualifying starting structure and performed zero fits. The repeated training splits provide a development comparison conditional on the earlier choice of structure. Official validation and test stayed sealed. [Alien-device decision](../output/witness-memory-paths-20261205/alien-hard/REPORT.html)

## Why recovering two signs can hurt the forecast

For fixed feedback and decay, the weighted temperature difference across the four interventions is a linear combination of two known response curves, one immediate and one delayed. The other terms cancel. This permits a small linear program before fitting the rest of the ODE. Minimize the largest discrepancy at any of the 301 fitting times over the two gains. An independent bound from the dual problem checks the attainable error on the numerically evaluated response curves.

At the inherited rates, the smallest maximum error in this **weighted difference** is **0.9444 K** with a direct term and **0.5404 K** with both paths. The fit attaining 0.5404 K predicts +0.860 K at 25.7 and +0.179 K at 27.0. Requiring at least half of both observed magnitudes raises the smallest maximum error to **195.18 K**. The numerical certificate uses the two signed requirements and one earlier time, 6.2. At that time at least one of the four individual temperature trajectories must miss by **57.4 K** at these rates. This calculation allows free gains before adding the other fitting and shape requirements. The same bound applies to all three nominated terms because their weighted forcing profiles are exactly proportional on these events. [Fitting diagnostics](../output/witness-memory-paths-20261205/cstr-hard/even/capacity.json)

### A rule for avoiding a fit

Write \(B\) for a verified lower bound on the maximum weighted temperature error, \(w\) for the contrast weights, \(n\) for the number of samples per event contributing to the contrast, \(N_F\) for the number of fitting events and \(s_F\) for the training temperature scale. At a time where the weighted error is at least \(B\), Cauchy–Schwarz implies \(\sum_e e_e(t)^2\ge B^2/\|w\|_2^2\). All other contributions to the fitting loss are nonnegative. Consequently
\[
\mathrm{NMSE}_{F}\;\ge\;\frac{B^2}{N_F\,n\,s_F^2\,\|w\|_2^2}.
\]
With \(B=195.18\) K, \(N_F=8\), \(n=301\), \(s_F=6.2240\) K and \(\|w\|_2^2\simeq 2.98\), even one time point implies **fitting NMSE of at least 0.1370**, above the registered 0.10 acceptance ceiling. This rule applies to the tabulated response at the given rates, with the signed fitting requirements in force. An inconclusive bound leaves the fit eligible to try.

An exploratory audit repeated the contrast calculation on the 16 rate pairs actually used per feature. Across this grid the best attainable maximum error in the contrast was **0.5404 K** for a free fit and **1.7825 K** with the half-amplitude constraints. The latter minimum occurred at zero target feedback and decay 0.85660, with its worst error at time 6.6. These values also bound the best result across cells where the optimizer was unresolved, using separately checked three-time inequalities on the numerical response matrix. They do not cover rates between the grid points. At the best signed-contrast rates, all three full models were reported infeasible under the quiet and turn constraints, even with their signed constraints removed.

The single-time NMSE bound alone excluded one of the sixteen rates for the guided fit and none for the free fit. The three proportional input features share that exclusion, so it could have avoided **three of 48 guided fits**. The audit was run after the decisions and contributed no selection evidence. It measures the count of avoidable fits; elapsed-time savings remain unmeasured. [All rates and numerical statuses](../output/witness-memory-paths-20261205/cstr-hard/even/contrast-rate-audit/summary.json)

**Next decision.** Keep the scalar forecast. For a further revision, make the fraction of the observed rise and fall a quantity to measure. At each retained rate, ask how much of both signs the model can reproduce while preserving the previously successful behavior and staying within the NMSE budget. Start with the quiet and turn constraints that are already linear at fixed rates. Use whole-event replay to check the remaining shapes. This would distinguish an overambitious half-amplitude target from a family that cannot achieve even a small meaningful reversal, before increasing model complexity.

## Reproduce

From the project root, with the [previous training receipts](PHASE_C_WITNESS_NONLINEAR_FORCING.md#reproduce):

~~~bash
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
packet=artifacts/phase-c-development-final-v2/public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_hard_reset_v1
args=(--public "$packet" --source output/witness-nonlinear-training-v1/cstr-hard --root output/witness-memory-paths-20261205/cstr-hard)
.venv/bin/python -m scripts.run_witness_memory_paths "${args[@]}" --report
.venv/bin/python -m scripts.run_witness_memory_paths "${args[@]}" --replay
.venv/bin/python -m scripts.audit_memory_path_rates --public "$packet" --root output/witness-memory-paths-20261205/cstr-hard --group even
~~~

The runner checks the public training artifact and prior code, rates, fitting receipts and event membership. It checkpoints each family and fitting-only capacity calculation. Strict replay reuses those fits and recomputes their forecasts and decisions. The implementation and the ODE solver are independently runnable and tested. [Experiment](../scripts/run_witness_memory_paths.py) · [Solver](../src/autoformalism/research/witness_memory_product.py) · [Contrast diagnosis](../src/autoformalism/research/witness_path_capacity.py)
