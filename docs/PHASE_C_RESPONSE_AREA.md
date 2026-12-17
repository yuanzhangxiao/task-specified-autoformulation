# Protecting one mechanism while refitting another

16 December 2026 · Orion · Phase C development · Training only

**Decision for T2-hard 01.** Keep the timing revision with its direct input as a reference. With the direct input removed, both of the previously promising fits make the glucose response look better by overstating the added insulin response. The next hypothesis to test is how delayed insulin action changes disposal and the glucose balance. The public task requires that route and allows the model to choose its representation. It does not prohibit the parallel input.

[Curves](../output/orion-area-protection-20261216/paired.pdf) · [Samples](../output/orion-area-protection-20261216/paired.csv) · [Trial records](../output/orion-area-protection-20261216/prompt/revisions/indirect/t2-hard-01.json) · [Previous investigation](PHASE_C_INDIRECT_ROUTE.md)

## The question

Compare two training events with the same 90 g meal and initial measurements. Subtract the meal alone (train_003) from the meal with administered insulin (train_015). An increase in circulating insulin should propagate through the fitted delayed action, then through disposal, and ultimately change glucose. The observed glucose difference reaches its largest magnitude at minute 85. The question is whether the observed change in insulin up to then suffices to explain the drop in glucose, given this model.

The new check is a diagnostic inside the [indirect route trial](../src/autoformalism/research/indirect_refit.py). It has no effect on initial construction, production ranking, unpaired fits or test evaluation. It runs automatically after a successful timing revision with an eligible two-output graph. All revisions are advisory. The pipeline uses no benchmark names, insulin-specific constants or language-model judgments to choose the window or refit.

## Which quantity is protected?

For a matched training pair let $s$ be the first sample where the input schedules differ. Let $m$ be the sample with the largest absolute **observed** difference in the downstream output from $s$ onward. Fix both indices before fitting. For upstream observations $y$, let $d_i=y_{on,i}-y_{off,i}$. Use the sampled trapezoidal integral

$$
A(d)=\sum_{i=s}^{m-1}(t_{i+1}-t_i)(d_i+d_{i+1})/2 .
$$

The same linear functional applies to forecast differences and to their parameter derivatives. Signed area measures net exposure relative to the control. The two individual trajectories are still scored in the original training objective. Neither trajectory is a validation event. The integration window starts at the first changed sample, while continuous ODE replay retains the full interpolated forcing, including the ramp into that sample.

* Require the same initial measurements, time grid, covariates, other inputs and auxiliary histories. The upstream and downstream contrasts must first pass the timing stage. The current graph edit requires a single exposed event.
* Abstain on tied or terminal downstream extrema, fewer than three samples, a net magnitude below the signal floor times duration, or net magnitude at most one quarter of the integral of the absolute sampled response. The last condition avoids division by a nearly cancelling signed integral.
* Only protect an already accurate timing reference. For $e=|A(\hat d)/A(d)-1|$, require $e_{\rm ref}\leq 0.2$ and set the primary limit to $\min(0.2,e_{\rm ref}+10^{-5})$. The allowance is 0.001 percentage points. The ceiling reuses the existing extremum tolerance. These are exploratory design choices, without a statistical confidence interpretation.
* Repeat the joint search with a fixed 20% area allowance as a sensitivity check. Every retained candidate is scored against the stricter primary limit on both rollout grids. The area constraint participates in gain projection, the local optimizer's feasibility checks, checkpoint retention and independent replay. A candidate that passes the old checks but fails this check is flagged for review.
* Record the sampled positive and negative portions separately. Here the observed portions were +236.26 and −70.04 pmol·min/L. The earlier reference gave +267.48 and −104.24. Its net response was accurate partly because two errors cancelled. The waveform, sign, extremum and individual-trajectory checks remain necessary.

## A conditional bound before optimization

For a fixed input time constant and fixed downstream parameters, the recognized graph is affine in the two input gains $z$. Each gain is inactive on the control. The runtime checks these properties in the restricted expression trees. Normalize three signed model responses by their observed values, so a ratio of one is exact.

* $a$ measures the cumulative upstream difference from $s$ through $m$.
* $p$ measures the upstream difference at its observed extremum.
* $b$ measures the downstream difference at $m$.

Each ratio is affine in $z$. The [bound calculation](../src/autoformalism/research/area_bound.py) evaluates zero and two unit gain vectors. If the two upstream slopes form a well-conditioned invertible matrix, eliminate $z$ to obtain $b=c+w_a a+w_p p$. Every solution satisfying the upstream limits must obey

$$
b\leq c+w_a+w_p+|w_a|\epsilon_A+|w_p|\epsilon_P .
$$

This is the maximum over a rectangle in the two upstream features. Additional trajectory constraints can only lower it. The downstream amplitude criterion needs $b\geq0.8$. The protected search skips that fixed rate only when both replay grids exclude it under the looser 20% allowance, with a numerical margin and agreement check. The unprotected controls are still run to measure compensation. A singular or unsupported design falls back to fitting. A bound above 0.8 does not establish feasibility.

For example, at the earlier 13.51-minute retiming, the initial checkpoint gives approximately $b=0.280a+0.291p$. Even at $a=p=1.2$ the response is at most 68.5% of the observed drop. Across all nine tested rates the largest upper bound is **72.9%** under the looser criterion and **68.1%** when preserving the original area accuracy. Neither conclusion applies once the downstream coefficients change.

A separate [interval calculation](../output/orion-area-protection-20261216/independent/interval.py) covers the continuous time-constant range 1–300 minutes for the initial checkpoint. It uses the matched positive forcing, zero initial difference, exact linear cascade with piecewise-linear input and sampled trapezoidal area. For unit filtered gain, the three normalized responses increase with the time constant since the filter kernel increases pointwise and the sign-adjusted cascade is positive. Endpoint enclosures therefore bound each basis response on a subinterval. Subdivide until the determinant has a definite sign and all four area/peak corners, after clearing the determinant, are below the chosen threshold. With 40-digit interval arithmetic 222 subintervals suffice for $b<0.79$ at both upstream tolerances of 20%. This additional check is specific to the fitted equations. The runtime uses the discrete two-grid calculation.

[Two limits on repair](../output/orion-area-protection-20261216/limits.pdf)

## What happened when downstream parameters could change?

Training differences are measured in pmol·min/L for the integrated insulin response and mg/kg for glucose. The glucose drop must be at least 1.0773 mg/kg at minute 85. Waveform errors are relative Euclidean norms over minutes 30–300. The table gives the first start at the initial checkpoint. It compares the earlier controls to diagnostic fits that minimize the glucose extremum error.

| Trial | Signed insulin area | Glucose at 85 | Error at 85 | Glucose waveform error | All-event NMSE |
|---|---:|---:|---:|---:|---:|
| Observed | 166.2 | −1.347 | | | |
| Timing reference with direct input | 163.2 | −1.084 | 19.5% | 40.6% | 0.078346 |
| Remove direct input, no refit | 163.2 | −0.760 | 43.5% | 44.5% | 0.078330 |
| Retiming only, original checks | 271.4 | −1.084 | 19.5% | 27.7% | 0.078474 |
| Joint, original checks | 230.2 | −1.077 | 20.0% | 25.7% | 0.078814 |
| Target the drop with 20% area allowance | 199.5 | −1.025 | 23.9% | 50.0% | 0.078956 |
| Target the drop preserving earlier accuracy | 169.2 | −0.919 | 31.7% | 50.0% | 0.078925 |

The earlier joint control passed the old 20% amplitude criterion by a narrow margin, at 19.99995%. Its integrated insulin signal was 38.5% too large. Retiming alone overshot by 63.3%. Both are flagged automatically.

For each checkpoint the local alternatives share two starting vectors, the same released parameters and a 120-evaluation allowance per start. We reran both the old and protected joint objectives. The two protected joint searches with hard constraints did not return a feasible iterate at either area tolerance. The solver reported line search failures or hit its budget. This leaves joint feasibility unresolved.

To measure the remaining gap we moved only the downstream extremum error into the objective, keeping the other constraints, then applied all original checks on replay. Both starts converged to the same displayed errors under each area allowance. These are local solutions. Both reached the insulin amplitude and glucose waveform limits. The strict fit reached the glucose minimum at minute 72, thirteen minutes early. Its positive and negative insulin areas were +288.1 and −118.9. The net is close to the observation despite both portions being oversized. Area alone cannot certify the shape.

At the [second checkpoint](../output/orion-area-protection-20261216/archive/indirect/recovery-t2-hard-01.json), the earlier area error was 17.39%. Under that checkpoint's preservation rule the glucose error at minute 85 was 35.1%. Allowing 20% gave 34.2%. The same conclusion on the same pair is a numerical robustness check. It provides no independent replication on a new intervention.

## Two extra checks on the proposed feedback

These are retrospective training diagnostics outside the automatic search. Neither changes a fit or relaxes the public forecasting contract.

1. **Supply the observed insulin difference.** The [diagnostic](../output/orion-area-protection-20261216/measured.py) drives the fixed action and glucose equations with the piecewise-linear measured difference. For the strict joint amplitude fit, the predicted glucose change at minute 85 is −0.805 mg/kg, 59.8% of the observed drop. An accurate insulin trajectory alone would still leave the glucose response too weak at those downstream coefficients. This use of measured insulin would be unavailable in a free forecast.
2. **Increase the shared disposal gain.** With the strict fit's own predicted insulin and rates fixed, at least a 17.18% increase is required to reach 80% of the observed glucose drop. Does the rest of training permit this? For each untreated event, allow its own unconstrained glucose intercept and meal gain as a relaxation. With $d$ the fractional gain increase, the normalized residual is $r+d v+Xh$, where $X$ contains the two nuisance directions. Project $r$ and $v$ onto the orthogonal complement of $X$ and minimize the resulting scalar quadratic over $d\geq0.17184$ using the full-precision lower limit. The [calculation](../output/orion-area-protection-20261216/gain.py) fails the existing glucose caps for train_003, 006, 007, 011 and 014 on both grids even under this relaxation. For train_006, a delayed 90 g meal, the best possible NMSE is 0.08145 against a limit of 0.06308. Shared intercepts and meal gains cannot do better. This excludes this gain adjustment at fixed rates and upstream parameters. Other rates or functional forms remain open.

## Handoff and reproducibility

The [archive scan](../output/orion-area-protection-20261216/archive/summary.json) included 26 records. Two checkpoints of the same graph qualified. The [fresh run](../output/orion-area-protection-20261216/prompt/revisions/decisions.json) reproduced the initial checkpoint's full trial records. Both commands resumed from sealed checkpoints. [Independent matrix-exponential replay](../output/orion-area-protection-20261216/compare.py) reproduced the retained paired curves to within $3.5\times10^{-8}$ in native units. Synthetic controls include a correctly mediated pulse that passes, infeasible fixed gains, opposite signs, perturbed time spacing, cancelling responses derivative checks and unsupported structures.

Use the [existing reproduction commands](PHASE_C_DECAY_REVISIONS.md#reproduction) with a fresh destination on changed software. The indirect protocol is now version 2. The summary under each timing review includes the observed window, reference, measured areas, compensation flags, fixed-rate evidence and a feedback action. Full trial records include each solver stop, parameter vector when available and the two replay checks. The diagnostic scripts and plots linked here are local development artifacts.

The deterministic action for both checkpoints is **investigate delayed transfer**. Preserve the upstream response, inspect the delay and conversion from insulin action to disposal, and retest the delayed meal controls before accepting a change. Neither total disposal nor the action state is observed here. The two-output evidence cannot isolate the faulty internal term. A future comparison should test whether changing the timing or shape of the delayed transfer can improve the glucose response while preserving both phases of the insulin response. Keep automatic promotion off pending independent intervention schedules.
