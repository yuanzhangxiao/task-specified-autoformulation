# Can one new term improve a locked fit?

[Training curves](../output/orion-neutral-edits-20261218/REPORT.html) · [Comparisons](../output/orion-neutral-edits-20261218/aligned/summary.json) · [Five-task screen](../output/orion-neutral-edits-20261218/levels/summary.json) · [Previous sensitivity study](PHASE_C_EQUATION_SENSITIVITY.md) · [Locked rehearsal](PHASE_C_PROTECTED_REHEARSAL.md)

## Decision on December 18

Keep the five-task rehearsal as the comparator. An automatic interaction improved the T2-easy training fit a little in all three eligible comparisons. All three passed the same replay checks after the optimizer was given the acceptance limits. The gain was small, the edit coefficient hit its local search boundary, and peak timing did not improve. These are overlapping development examples. They establish neither better forecasts nor a reason to replace the current selector. Locked decisions are unchanged.

## From a graph to an equation change

For a chosen equation, an upstream node has a directed path **into** that equation. A downstream node is reachable **from** it. In this model meal rate feeds a meal memory, which feeds insulin. Glucose also feeds insulin. Insulin feeds its own delayed state, which affects disposal and feeds back into insulin. A node in a feedback loop can be both upstream and downstream. These are paths in a proposed model, with no guarantee of a large effect or a correct causal explanation.

The other graph links adjustable blocks to specific errors. A training event, output and measurement operator identify the row. A final-window error and a matched difference need different rows. For identical samples, weights and fixed normalization, RMSE and NMSE have the same ordering. A new term may change the absolute level on two schedules equally, leaving the difference nearly unchanged.

1. Inherit the selected output, events, editable parent coefficients and frozen constraints from the prior sensitivity screen. The paired experiment takes **all** previously nominated blocks with two confirmed starts and insufficient improvement after the extra window protections. This set contains three cases. The earlier original full fit had no such nomination. Its locked forecasts still serve as a comparator.
2. Read the varying active inputs of the receiving equation. Center each signal on its median training initial value, divide by its maximum absolute excursion and set \(s(x)=\tanh((x-c)/a)\). For model states use the parent rollout to freeze these constants. Evaluate the candidate on its own evolving states. Offer \(g s(x)^2\), \(g s(x)s(y)\), and \(g z\) with \(\dot z=((x-c)/a-z)/\tau,\ z(0)=0\). Use the geometric mean of median sample spacing and median duration for \(\tau\), floored at the longest sample interval. Keep initialization and all old coordinates. Skip unrestricted balance edits and exclude known protected leading drivers from curvature and product terms.
3. At \(g=0\), verify identical parent predictions. The candidate adds one free coefficient. Form the residual Jacobian of the complete rollout, including downstream effects. Check the new column from both sides at two small radii on paired runs. A failed derivative or infeasible local solve stays unresolved.
4. Minimize the same local mean squared residual with and without that column. Use the previous scaled trust region, quadratic event and difference constraints and linearized safety limits. The score is the reduction **beyond** what the existing block can do. Select at most one candidate, breaking ties by ID, above \(\max(2\times10^{-8},10^{-4}L_0)\). Never try a runner-up based on its predecessor's replay outcome. A strong gradient alone can be redundant.
5. Refit the unchanged block from the incumbent and one deterministic nearby point. Confirm both terminals on the independent grids. For each protected loss use the best value among the actual lock, immediate parent and both control fits. Apply that ceiling during optimization of the edit with a reserve for numerical error. The common coordinates start identically in the two arms. The added gain starts at zero in start 0 and participates in the predetermined perturbation in start 1. Use the same per-start call ceiling and local scaling. Repeat all mechanism, domain, driver-removal, waveform, peak, phase and terminal checks.
6. Require the worse of the two edited objective values to beat the lock, parent and better control by more than the prespecified threshold. For each protected metric separately require its worse edited value to be at most the best comparator value plus its numerical tolerance. The tolerances are \(2\times10^{-8}\) in normalized squared loss and \(10^{-11}\) for the selected window, paired levels and late errors. These are numerical allowances. Some individual errors can increase slightly. No estimated confidence level or scientific validity follows from this check. On missing evidence or failed agreement the decision remains with the incumbent. A successful comparison is recorded as support for the edit only.

## Paired experiment

All three screens chose the same product out of 27 options each. The full training insulin equation gained

\[
 g\,\tanh\big((Gp-172.58334)/222.70107\big)\,
       \tanh\big(\mathrm{autoM0}/3.20857\big).
\]

Here autoM0 tracks recent ingestion through an existing first-order filter. The added term lets the current glucose deviation matter more when that memory is high. Its effect vanishes when the memory is zero. No state was added in the winning edit. The selection rule used the graph and fitting observations without a named glucose or meal rule. Six curvature, fifteen interaction and six memory probes were eligible on the full parent. Eight cleared the preliminary threshold. The best curvature, product and memory scores were respectively 0.00000826, 0.00001068 and 0.00000258. Only the product received a nonlinear comparison, so the result does not rank the best possible refits of all three families.

Target NMSE averages post-initial insulin errors equally over schedules without administered insulin. The paired study uses 15 such events for full training and 11 on the fold complement. Each includes the same additional infusion event and shares its matching control. Both variants of fold 1 use the same fitting subset. No omitted outcomes were used. Values below use the better control and worse edit.

| Parent | Unchanged refit | With interaction | Relative drop | Protected rows | Calls, control / edit |
|---|---:|---:|---:|---:|---:|
| Full expanded | 0.020705857 | 0.020664214 | 0.201% | 82 | 17 / 80 |
| Fold 1 original | 0.021234234 | 0.021189256 | 0.212% | 70 | 22 / 50 |
| Fold 1 expanded | 0.021234240 | 0.021189528 | 0.211% | 70 | 19 / 60 |

The full comparison includes the original pipeline's lock and the previously expanded parent. The latter already contained a compensating path. The direct control for the interaction refits that expanded parent. All 16 events enter the following means.

| Training NMSE | Locked | Expanded parent | Refit without interaction | With interaction |
|---|---:|---:|---:|---:|
| Glucose | 0.007117030 | 0.007117031 | 0.007117038 | 0.007116387 |
| Insulin | 0.020560748 | 0.020560564 | 0.020560544 | 0.020516473 |
| Disposal | 0.008677694 | 0.008677695 | 0.008677695 | 0.008669697 |
| Mean | 0.012118491 | 0.012118430 | 0.012118426 | 0.012100852 |

The first version constrained only the pre-refit references during optimization. Both starts agreed, but **all three** comparisons failed the final gate. On full training the disposal pair loss exceeded the lock by \(5.98\times 10^{-9}\), larger than the \(10^{-11}\) allowance. The second version computed the control first and imposed its results and the original lock inside the solve. It reran from the same initial points without reading the earlier challengers. All three passed without changing any acceptance tolerance. In the full case 21 of the 82 protected losses increased relative to the lock. The largest increase was \(1.001\times10^{-8}\) or less. No claim of exact pointwise dominance is warranted.

On full training the insulin difference RMSE moved from 0.44239 to 0.44051 pmol/L and the paired absolute RMSE from 12.76015 to 12.72933 relative to the expanded parent. Average timing error remained 14.36 minutes on 11 matched peaks. Two peaks and three dips remained unmatched. The edit coefficient reached +0.1 in all six fits, the upper limit of this local search. The two starts agree within that box. These data do not locate a global optimum or identify a biological parameter.

Both arms had 220 calls available per start. Actual calls in the table sum both starts per arm. The paired screen added 27 neutral replays and 135 search evaluations per parent, including 27 Jacobians, plus menu construction and verification. Solver calls exclude separate audits and replay. This matched the nonlinear fitting ceilings. A comparison at equal **total** cost including search, retries and verification remains outstanding.

## Transfer and freeze

The level-only diagnostic ran separately on all five full training decisions. All 59 feasible edits preserved the observed parent curves at zero gain. CSTR-easy had no qualifying edit among five. CSTR-hard nominated a product of temperature and feed temperature from 27. Its proposed step improved the worst event by 1.81% but exceeded three other limits. T2-easy nominated the same glucose and meal-memory interaction among 27. The one-step replay exceeded six limits. Neither raw step qualifies for use. Coupled basins require edits that preserve the shared transfer balance. T2-hard had no eligible parent. These screens do not establish the performance of nonlinear refitting on those other tasks.

The current five-task comparator has 11 strict decisions, six with warnings and eight abstentions across 25 fits. The [freeze criteria](PHASE_C_PATHWAY_CONSTRUCTION.md#endpoint-for-freezing-the-integrated-pipeline) allow explicit abstention. Before tagging a new policy, fix warning eligibility, total work, the revision trigger, candidate menu and stopping rules. Compare against the current procedure on identical training folds, counting omissions and warnings. Seal choices before scoring omitted events. Require no coverage loss or new safety failures. Verify a clean run and a resumed export before blind evaluation. This development study does not reopen the locked selection or authorize test access.

## Reproduction

Use the historical [sensitivity receipts](PHASE_C_EQUATION_SENSITIVITY.md) and the original training locks. The optional two commands at the end reproduce the earlier unmatched protection experiment. The aligned fit uses only the prepared packets and the screen. Commands support deterministic resume in the same directories for unchanged inputs and implementation.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
locks=output/protected-rehearsal-20261217/rehearsal
old=output/orion-sensitivity-20261218
dest=output/orion-neutral-edits-20261218
.venv/bin/python -m scripts.prepare_selective_edits --source "$old/final" --windows "$old/windows" \
  --locks "$locks" --feedback output/orion-automatic-feedback-20261217/results \
  --expanded output/compensation-rehearsal-20261217 --out "$dest/inputs"
.venv/bin/python -m scripts.screen_selective_edits --source "$dest/inputs" --out "$dest/screen" --workers 6
.venv/bin/python -m scripts.align_selective_edits --source "$dest/inputs" --probes "$dest/screen" --out "$dest/aligned" --workers 6
.venv/bin/python -m scripts.screen_level_edits --source "$locks" --out "$dest/levels"
.venv/bin/python -m scripts.refit_selective_edits --source "$dest/inputs" --probes "$dest/screen" --out "$dest/fit" --workers 6
.venv/bin/python -m scripts.audit_selective_edits --source "$dest/inputs" --probes "$dest/screen" --fits "$dest/fit" --out "$dest/audit"
```
