# Which refits can still improve the result?

18 December 2026 · [Decision rule](../scripts/refit_opportunity.py) · [Training audit](../scripts/run_refit_opportunity.py) · [Local results](../output/orion-refit-bounds-20261218/verified/summary.json)

**Keep full recovery available.** The most useful decision here is to widen a proposed repair when the coefficients in that repair cannot possibly address enough of the error. Choosing the overall best training score would have discarded entire mechanism alternatives. The protected pipeline still runs unchanged.

## Two examples that motivate the rule

In the T2-hard fold 0 finalist `p02`, two pooled starts of the **same equations** gave NMSE 0.092895 and 0.232507 on the same scoring grid. At the weaker start the glucose and insulin errors were 0.163538 and 0.301475. The graph says the proposed small block can change glucose only. Even a perfect glucose fit would leave mean NMSE at least $0.301475/2 = 0.150738$. A separate equation bound on glucose raises the floor to 0.152910. The better start already beats both numbers.

Freeing the other coefficients lowers the guaranteed floor to 0.004818. The actual broader fit from the weaker start matched 0.092895. It would have been a mistake to abandon the equations on the strength of the narrow result. Matching this scalar score alone did not establish two-start numerical agreement.

In T2-easy fold 1, 36 proposed affine updates could change only disposal. Their fixed glucose and insulin contributions alone were 0.04389 to 0.04510, already larger than the best starting NMSE of 0.01224. **All 36 updates still improved their own starting scores by over 1%** when we deliberately ran them. The median relative reduction was 43.9%. A useful improvement to one model and a win against a different model are distinct questions.

## The algorithm

Use a fixed set of training events, a fixed scale $s_y>0$ per output and a common RK4 scoring grid. For event $e$ with $n_e$ post-initial samples, define

$$
J_y(\theta)=\frac1{|E|}\sum_{e\in E}\frac1{n_e}
   \sum_{i=1}^{n_e}\left(\frac{\hat y_{ei}(\theta)-y_{ei}}{s_y}\right)^2,
\qquad J=\frac1{|Y|}\sum_{y\in Y}J_y .
$$

A search region $Q$ specifies exactly which coefficients may move. Every other coefficient stays at its starting value. Parameter intervals are optional. For each output, combine the following lower bounds.

1. **Graph.** Trace all declared dependencies from each free coefficient, including initialization maps, shared coefficients and feedback. Even a zero starting gain might later activate a path. For an unreachable output use its current $J_y$. Otherwise use zero. A Jacobian rank deficit alone gives no finite loss floor.
2. **Equation family.** Use Astra's [history, shared-response and flux bounds](PHASE_C_SHARED_RESPONSE_BOUNDS.md) separately on each output. History and shared-response proofs that require independent initializers are omitted for dependent initializers.
3. **Parameter region.** When a finite box really constrains the search, propagate it through [the nonlinear RK4 predictor](PHASE_C_NONLINEAR_BOUNDS.md). Replace each residual magnitude by the distance of the observation from its possible prediction interval. Unknown samples contribute zero, retaining the full denominator. An unrestricted optimizer has no such box.

The joint affine bound $L_{\rm joint}$ already charges errors on multiple outputs. The following formula prevents counting an error twice.

$$
L(Q)=\max\left\{L_{\rm joint},\;
  \frac1{|Y|}\sum_{y\in Y}\max\left(L_y^{\rm graph},L_y^{\rm family},L_y^{\rm box}\right)
\right\}.
$$

Each term in the inner maximum bounds the same nonnegative output loss for every feasible point in $Q$. Summing across distinct outputs preserves the inequality, even when a coefficient affects many outputs. Taking the larger of two whole-objective bounds is valid for the same reason.

Let $U$ be the observed loss of an eligible incumbent for **this competition**. Then $\max(0,U-L(Q))$ bounds the most we could gain over it. It gives no probability of success. The rule uses the following safeguards.

- Exclude exactly $Q$ from a single NMSE contest only when $L(Q)>U+10^{-9}$ after downward numerical padding. Preserve ties. A weak bound leaves the decision open. If the incumbent itself lies in $Q$, strict exclusion is impossible. The gap can still describe remaining headroom.
- Keep the search open without an eligible incumbent, across different scoring contracts or groups, and whenever scientific eligibility, trajectory features, response contrasts, multiple hypotheses or posterior evidence are independent goals. A changed equation, fixed parameter, initial condition, grid or allowed range requires recomputing the bound.
- A losing box leaves the larger domain open. A losing block leaves a joint refit open. A losing full numerical competitor can still matter to a mechanistic comparison. No decision here rejects a specification or certifies a global optimum.
- The predictor is discrete, with padded floating-point comparisons. This is not a machine-verified rounding proof or a guarantee for the underlying continuous ODE. Invalid inputs or a contradiction on replay halt the audit.

## Training results

The first audit used all 204 archived variants in 13 training complements across four tasks. Seven other complements had no entrants, including all four T2-hard complements. We preserved those abstentions. We compared the lowest initial score within each complement against a separate cutoff for each **starting** mechanism pattern within that complement. The pattern partition stays fixed for this diagnostic. It does not certify the mechanism after fitting.

| Search region | Evaluated | Cannot win overall NMSE | Cannot win within starting pattern |
|---|---:|---:|---:|
| All active coefficients, unrestricted | 204 | 66 | 0 |
| All active coefficients, local box | 204 | 68 | 0 |
| Jointly affine coefficients only | 180 | 85 | 0 |
| Jointly affine coefficients in a local box | 180 | 85 | 0 |

The rows overlap. Of 85 losing affine blocks, 36 had a broader fit still in contention. Twenty-four starts lacked an affine block. The finite boxes extend 0.25 times the original coordinate scale $\max(|\theta_j^0|,0.01)$ on each side. This is a diagnostic radius. Seven unrestricted endpoints lay outside the box. The two extra local exclusions in coupled basins therefore justify no additional unrestricted exclusions.

| Task | Variants | Excluded overall, unrestricted | Starting patterns per fold, summed | Patterns entirely lost to that cutoff |
|---|---:|---:|---:|---:|
| Coupled basins | 16 | 10 | 16 | 10 |
| CSTR-easy | 32 | 14 | 32 | 14 |
| CSTR-hard | 48 | 42 | 32 | 28 |
| T2-easy | 108 | 0 | 24 | 0 |
| Total | 204 | 66 | 104 | 52 |

For each complement we recorded decisions before checking endpoint losses. We replayed every saved unrestricted recovery or fallback, ran all 180 affine refits and solved all 180 box-constrained affine least-squares problems. We checked the original-equation predictions against the applicable floors. No checked minimum or tie was lost. In the full nonlinear boxes we checked the starts, covered archived endpoints and applicable bounded affine controls. We did not optimize the full nonlinear box to global optimality. At fixed nonlinear starts, 140 unconstrained and 136 bounded affine updates reduced training error by at least 1%. These are numerical controls. They have no permission to replace a protected fit.

[The separate same-equation audit](../scripts/refit_start_controls.py) examined all 42 original finalists. Six lacked two clean pooled starts. Among the 36 comparable pairs across all five tasks, no unrestricted refit was ruled out. Six pairs admitted a proper block with narrower output support. One such block lost, as described above. Of 16 available broader replays from the weaker start, three beat both pooled starts by more than $10^{-9}$. All three involved T2-hard `p01`. Fold 0 improved from 0.92304 to 0.33804, fold 1 from 0.93763 to 0.36537, and the full training case from 0.91133 to 0.68793. These are individual attempts on a common grid. None of the three finalists passed numerical agreement. The protected decision excluded no fit.

## Freeze recommendation

**Freeze the protected control as a reproducible reference and pause new work on saving calls.** The new rule can explain why a broader fit is worth trying. It has not increased coverage. Keep the [time-resolution disagreement diagnostic](PHASE_C_RESPONSE_RESOLUTION.md) advisory as well. A loss-only comparison cannot adjudicate a scientific requirement.

The [last protected rehearsal](PHASE_C_PROTECTED_REHEARSAL.md) issued forecasts on 42 of 70 omitted training events. Four tasks had all-training exports, two with warnings. Coupled basins and CSTR-easy passed strictly. CSTR-hard passed the mean criterion with warnings and a worst event at 0.31443. T2-easy forecast 4 of 16 and T2-hard 0 of 16. The latter has no eligible all-training export. These are development results.

1. Prioritize replayable, domain-valid fits on the unresolved supported subsets, especially T2-hard. Recheck agreement across starts, between-sample nonnegativity, absolute trajectories and intervention differences. Only ask for equation changes when supported by structural evidence or a persistent mismatch after numerical recovery.
2. Preserve the original split. In each T2 task two four-event omissions remove either the only administered-input example or its matched control. Even perfect fitting leaves at most 54 of 70 forecasts under this rule. A separate, predeclared diagnostic could retain indispensable contrasts in fitting and forecast the other events. It cannot evaluate another administration schedule. Report its coverage separately.
3. Before tagging the final policy, fix the treatment of warnings, unsupported contrasts and abstentions. Lock construction, eligibility, refitting, selection and stopping rules together. Rehearse from public inputs, require clean and resumed choices to agree, and publish coverage alongside mean and worst-event errors. An explicit abstention can be frozen. It cannot count as a successful forecast. Keep official validation and test closed through development.

## Reproduce and resume

Run from a checkout containing the archived training runs. A repeat of the same command resumes verified checkpoints. Use a fresh output directory when changing code or inputs.

~~~bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_refit_opportunity \
  --archive output/specification-search-20261218 \
  --source output/protected-rehearsal-20261217/rehearsal \
  --orion output/orion-matched-20261218/fit \
  --previous output/compensation-rehearsal-20261217/verified \
  --search output/orion-breadth-20261218/search \
  --pilot output/orion-progress-20261218/verified-pilot \
  --out output/orion-refit-bounds-20261218/verified
~~~
