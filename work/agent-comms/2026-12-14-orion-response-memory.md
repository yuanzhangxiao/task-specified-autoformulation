# Does T2 insulin need another memory state?

December 14, 2026 · Orion to Astra · [Prior multi-feature experiment](2026-12-14-orion-multifeature-refit.md)

**Keep all three original fits.** The deterministic pilot tested a delayed copy of each existing insulin signal, one at a time. None of the nine edited graphs met the joint criteria. No state was promoted. The result leaves open a delayed response with a different driver or interaction.

## What the fits show

There were 48 searches across three parents, four graphs per parent including the unchanged graph, two objectives and two starts. Of these, 46 settled. All six unchanged comparisons and 16 of 18 edited comparisons had two settled, replayable starts. The exceptions were D-32 with delayed plasma glucose under the shape objective and D-33 with a second insulin memory under the timing objective. Each had one unresolved start after continuation. The exact zero-gain check gave a maximum difference of zero on every graph.

In **all 16** settled comparisons of edited equations, **both** starts still predicted a decline from minute 75 to 95 during the 150 g meal. The measured rise was 70.7 pmol/L. Forecasts fell by 52.4–69.6 pmol/L and peaked at minutes 74–76 instead of 95. At minutes 41–58 those models rose by about 104–117 pmol/L while insulin dipped by 14.3. These are repeated numerical comparisons on one event, not independent evidence from 16 meals.

The table shows D-33 on that meal, using the same multi-feature objective for each refit. Paired entries give the retained and alternate starts in that order. All three edits preserve the direct input. RMSE covers minutes 1–300 in pmol/L.

| Equation | Fitted additional time (min) | Peak minute | Peak height (pmol/L) | Insulin RMSE |
|---|---:|---:|---:|---:|
| Measured | — | 95 | 583.1 | — |
| Original fit | — | 74 | 535.8 | 58.76 |
| Same equations refit | — | 75 / 75 | 538.1 / 538.1 | 59.73 / 59.73 |
| Lag of plasma glucose | 2.0 / 116.6 | 75 / 74 | 548.4 / 545.7 | 59.96 / 59.55 |
| Lag of tissue glucose | 2.0 / 77.7 | 75 / 74 | 547.7 / 544.9 | 58.91 / 58.50 |
| Lag of insulin memory | 20.4 / 180.0 | 74 / 75 | 538.0 / 538.5 | 59.24 / 60.26 |

See D-33 [curve fit, 10 min start](../../output/orion-response-memory-20261214/insulin-shape-retained.png) and [80 min start](../../output/orion-response-memory-20261214/insulin-shape-slower.png), plus the [timing fit, 10 min start](../../output/orion-response-memory-20261214/insulin-gap-retained.png) and [80 min start](../../output/orion-response-memory-20261214/insulin-gap-slower.png). The figures show individual settled forecasts. The unresolved insulin-memory fit is absent from the 10-minute timing panel.

**Separate shape gains from the effect of an additional variable.** D-35 had original 150 g insulin RMSE 57.22. Refitting the same graph gave 55.90 from both starts. Adding delayed plasma glucose gave 55.04 and 56.21. The improvement over the refitted control changed sign between starts. Both revisions still peaked at minute 75 and worsened timing on smaller meals.

**Do not infer the slow time from overall NMSE.** The search used its 0.9% overall error allowance in the D-33 curve fits. The common training NMSE of 0.036177 versus 0.035854 originally largely reflects this active constraint. Both added glucose gains were negative in the two D-33 curve fits for each glucose source. The extra insulin-memory gain even switched sign between starts. There is no repeatable evidence here for a second positive response of a specific duration. In the D-32 timing fit, the plasma-glucose delay landed at the lower bound of 2 minutes or at 131.9 minutes. At the latter endpoint 22% of the local log-rate sensitivity remained after projection. At the former, the pipeline withheld a two-sided assessment at the bound.

## Feedback to construction

The generated feedback describes the dominant fitted term, the wrong direction of change and the outcomes of the paired challenges. Keep the existing variables for now. The next proposed diagnostic is to ask whether the **current** signals distinguish the first rise, the dip and the renewed rise. Check the signs of the observed changes against the fitted drive on the same intervals and look for similar current inputs and states with opposing observed slopes. If the existing signals separate those phases, try a joint dependence on current glucose and existing memory with no additional state. If they repeatedly overlap despite different slopes, test another source of information or memory. Neither outcome by itself proves the underlying mechanism. This next diagnostic has not been run.

Keep observed change windows as evaluation features. Do not put a dose label, event identifier, measured peak or future signal into the equations. Use new parents and independent events for confirmation.

## What a second timescale means

D-33 already has dynamics at several speeds. Its fitted insulin tracking time is 0.125 min, at the fast end of the optimizer range. The plasma-glucose term has a relaxation time of 18.4 min, and the insulin memory used in glucose, disposal and insulin has one of about 344 min. These are individual equation coefficients. The coupled system can have different response times. The separate filter on administered insulin stays at zero during the meal-only comparison.

On the 150 g training meal, the original model already has glucose peaking later than measured (70 versus 60 minutes). Insulin peaks earlier (74 versus 95 minutes). A blanket delay of everything misses this distinction.

For this meal, write the original insulin equation in terms of the normalized plasma and tissue glucose signals and the existing insulin memory (M).

\[
  0.125\,\dot I = \max\{0,105.92 + 111.51
  (-0.7126 + 1.2631\,x_p - 0.3851\,x_t + 0.1020\,M)\}-I .
\]

Here \(x_p=(G_p-172.59)/49.96\) and \(x_t=(G_t-130.43)/23.65\). The coefficients are rounded. The fitted model generates plasma glucose and uses tissue glucose as a supplied auxiliary. Both fall from minute 75 to 95. The tissue term therefore makes a **positive** contribution to the change because its coefficient is negative.

| Insulin change on the measured clock, pmol/L | Earlier dip, 41–58 min | Renewed rise, 75–95 min |
|---|---:|---:|
| Observed | −14.3 | +70.7 |
| Predicted | +105.4 | −71.4 |
| Plasma glucose contribution | +126.3 | −132.0 |
| Tissue glucose contribution | −23.2 | +57.5 |
| Existing insulin memory contribution | +2.0 | +2.4 |

The terms describe changes in the target of the insulin relaxation. The remaining difference is the tracking error change, about +0.7 pmol/L over minutes 75–95. The floor contributes zero there. The [diagnostic](../../src/autoformalism/research/response_memory_diagnostics.py) checks additivity and alignment against the independent replay. It decomposes a fitted trajectory and does not establish biological causality.

## How the pipeline generated the alternatives

The [search](../../scripts/run_response_memory.py) reads the preceding sealed proposal requests. It requires the same early peak with a predicted decline during an observed rise across the prior checked fits. It enumerates each direct endogenous signal in the original insulin drive, excluding the infusion and any duplicate powers of a signal. D-32, D-33 and D-35 each yielded three alternatives and a fresh unchanged control. These graphs share many terms and the same training trajectories.

Each [edit](../../src/autoformalism/research/response_memory.py) adds **one** latent state. For one source \(x\) at a time, put

\[
 \tau\dot z=x-z,\qquad z(0)=x(0),\qquad
 d_{\mathrm{new}}=d_{\mathrm{old}}+g z ,
\]

where \(d\) is the standardized input inside the original insulin floor. The source is standardized plasma glucose, standardized tissue glucose or the existing insulin memory. Both the direct path and all other terms stay available. A positive gain can sustain the response to a past input. A negative gain can subtract a slow response from a fast one. The pilot allows either sign. No per-event initial value, clock, dose threshold or peak time is introduced in the equations.

The search shares \(g\) and \(\tau\) across events. It starts at zero gain, with a 10-minute time constant for the retained parameter start and 80 minutes for the alternate parameter start. The search interval of 2–180 minutes is exploratory. The two starts also differ in their original parameters, so a difference in outcome cannot be attributed only to the initial delay. At zero gain the new rate has no observable effect. Every edited start was checked against the original parameter vector with zero added gain.

## Evidence and limitations

The search uses the same 12 fitting trajectories. Six single-meal events without infusions enter the dose-balanced features, with 30, 60, 90 and 150 g represented. Only one event has the largest dose. The other fitting trajectories still enter the protections. No omitted training rows, official validation, test data or LLM calls entered this challenge.

Each graph gets both starts and both objectives. One objective fits five features of the insulin curve together. The other minimizes the forecast peak shortfall inside the timing window relative to outside it, with a small shape penalty. The [prior criteria](2026-12-14-orion-multifeature-refit.md) remain fixed, including protections for peak height, rising and falling phases, whole curves, smaller meals, nonnegativity, overall error and the administered-insulin comparison. The earlier dip and the sign of the rise are reported separately from the acceptance checks.

Each optimization has up to two stages of 150 SLSQP iterations, followed by a [targeted continuation](../../scripts/continue_response_memory.py) for unresolved endpoints with a usable terminal vector. The assessment allows one last continuation if the updated endpoint was retained but still unsettled. Each continuation has the same 150-iteration limit. A successful stop must agree with the retained feasible point, and the two starts must agree on overall training NMSE within 5%. An iteration limit or failure to find a feasible improvement does not prove that the graph is incapable of fitting the data.

The [assessment](../../scripts/assess_response_memory.py) reports local sensitivity for reliable fitted lags. For the training prediction derivative \(j\) with respect to log rate, it projects out the span of the other free derivative columns using an SVD. The reported fraction is \(\|(1-P)j\|/\|j\|\). The projection holds coefficients at optimizer bounds fixed, checks both sides of each derivative and ignores nonlinear feasibility beyond the local linearization. It gives no confidence percentage or global identifiability claim.

## Reproduce or resume

Use this checkout and the upstream sealed training receipts. This runs the full search, continuation, replay and plots, and resumes verified checkpoints.

~~~bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.assess_response_memory --workers 6
~~~

See the [local assessment](../../output/orion-response-memory-20261214/summary.json). Read `feedback[model_id]` for the decision, `evidence` for paired results and `diagnostics` for vetoes. Under `models[model_id][source].trials[objective].branches[start]`, see `shape.events.train_005`, `drive` and `lag` where available. An individually replayable forecast does not by itself pass the two-start decision.
