# Forecast every event, assess specifications separately

19 December 2026. Development protocol before the new panel. The previous [forecast decisions](PHASE_C_GRAPH_RELEASE.md) and [response study](PHASE_C_CROSS_RESPONSE_RESULTS.md) motivated the design. Earlier results on this training suite are known. This experiment cannot supply an independent final test.

See also the [final experiment checklist](PHASE_C_PAPER_ABLATIONS.md) for the graph, optimization and scientific controls to carry forward.

## Two decisions

For every well-formed event, try to return a numerical forecast. Report its source, support, warnings, first choice and any simulation failures. Keep large errors. For a specification, preserve the previous evidence, unsupported readings, contradictions, numerical uncertainty and explicit abstentions. A trajectory may be available when the interpretation or mechanism cannot be assessed. A diagnostic fit has no authority to accept a mechanism or relax a declared constraint. Never turn an imputed or missing score into a success.

Use only the public prompt and fitting rows, with the same hashed disjoint omissions as freeze 3. Run from scratch on the full set and four complements per variant. The fitter sees no variant identifier, withheld trajectory, test or validation split. Preserve original event identifiers and numerical environment for paired comparison. Write all decisions and model rankings before any omitted outcomes are scored. Supply only measured starts, time, allowed input histories, auxiliary measurements and static settings to the forecast function. Bind input, implementation and numerical environment to each checkpoint and verify deterministic resume.

1. Preserve the original scientific assessment and its reasons. For an issued fit, evaluate that model and the automatic exact-preservation revision. Prefer a verified exact repair over its starting model, otherwise keep the original. Any warning stays visible. Do not choose between them using omitted errors. Preserve the original stable release separately.
2. For a refusal, distinguish missing interpretation, absent or unmatched training variation, equation closure, numerical uncertainty and empirical mismatch. Try the best executable candidate from the fitting subset. Use declared fixed quantities when checking algebraic closure. Generate and fit a model even if the evidence is inadequate to attribute a mechanism. Keep the hypotheses, failed checks and limitations separate from numerical performance. Do not grant a scientific endorsement by reclassifying a variable.
3. Fit a common causal, mathematical reference from the supplied channel roles on every subset, regardless of scientific outcome. When no usable equation fit exists, identify such a forecast explicitly. Keep persistence as a separately named comparator. Record a failed or nonfinite trajectory, including any alternative used, instead of filtering by its measured error. Flag unsupported forcing and domain problems. Do not assume that an unseen intervention has a known zero effect.
4. Compare methods on a fixed event roster. Report the original denominator, the overlap with the old forecast rule, the newly forecasted group and the complete set. Record failures separately. Include mean, median, extreme and per-target errors, paired changes, costs and scientific dispositions. Use the same training-fold population standard deviations, mean of squared errors after initialization, equal target weights within an event and equal weights across events. State explicitly when a denominator is undefined. Score response differences only for two events omitted together under the same model. These checks are retrospective, never a forecast gate.

## Ablations to preserve

Keep the following comparisons in the paper plan. Distinguish a paired change in equations from a change in which rows enter a reported average. A descriptive count of decisions is not a refitted ablation.

| Question | Matched change | Separately report |
| --- | --- | --- |
| How much did abstention remove? | Same forecasts on the old subset versus all requests with identified sources | Coverage, warnings, mean, quantiles, worst events, grouped failures |
| Does graph protection help? | Same parent, original versus joint response optimization versus exact protection | Corrected direction, waveform, timing, maximum movement of protected outputs, optimization calls and extra checks |
| Do we need to change time constants? | Fixed rates with all reachable gains free versus adjustable private rates | Projection certificate, exclusions, actual work saved, missed admissible fits |
| What did graph constraints buy? | Public obligations only, then add data cuts, then graph repairs under matched search and fitting budgets | Graph count, contradictions, compliance, time, forecast loss |
| Which forecasts depend on recovery? | Original gates, finite diagnostic fit, then additional construction, then common numerical reference | Actual model used, marginal coverage, new-event NMSE, domain violations |
| Can a diagnostic forecast change a scientific conclusion? | Hold the scientific inputs and assessment fixed while altering the numerical route | Require zero changes. Challenge wrong requirements and allow abstention on insufficient evidence on separate controls |

Before final evaluation fix budgets, scientific error model, aggregation, nonfinite and fallback policy, and intervention groups. Include new interventions and ambiguous or incorrect constraints on fresh independent systems. Related variants, reused training events and numerical stress tests are separate from independent evidence. This document does not authorize opening the official splits.

## Numerical rule locked before scoring the new panel

The two outputs have distinct meanings. The first is a trajectory conditional on the
provided event design. The second is the scientific assessment of the public
claims. Keep the original scientific report byte for byte, including its evidence
conditions, statements, limits, and any abstention. A successful alternative
prediction cannot upgrade an unresolved claim. A poor prediction is a model
diagnostic. It does not identify which clause, model family, coefficient,
initialization or observation assumption is responsible.

Use the following ordered rule on each fitting complement. All ranks are fixed
before the omitted input designs are passed to the forecasting stage.

1. Keep the registered model and warning, if any. Prefer its experimental revision
   only if automatic intervention checks and exact preservation of the remaining
   outputs both pass. Verify exact preservation again at prediction. Also forecast
   the joint revision separately to measure the effect of relaxing protection.
2. If the registered procedure declined to issue a model, inspect the same two
   original graph candidates, including primary and continued fits. Consider their
   returned coefficient vectors regardless of optimizer agreement. If no numerical
   terminal is available, inspect the saved optimizer checkpoints for these same
   candidates. This rule does not mine arbitrary rejected graph edits. Repeat RK4
   at doubled resolution, holding coefficients fixed. Refine until the predictions
   differ by at most 0.01 training standard deviations on every target and time or
   until comparing 64 and 128 steps per interval. Within a tier prefer a resolved,
   sign-compatible replay, then lower training NMSE, fewer fitted parameters and
   stable candidate order. A finite unresolved result carries a warning.
3. When missing schedule evidence stopped graph construction, continue using the
   original graph generator and ordinary guarded optimizer with the same two parent
   slots, 1,500 call limit per start and no additional recovery rounds. If a graph
   failed solely because its unknown symbols were declared static quantities with
   finite scalar values for every fitting event, extend the supplied name inventory
   for the check. Continue reading those constants as static values. Retain the
   original failure reason and any unsupported intervention flag. Keep the original
   fixed coefficient convention on unvaried inputs. It has no scientific authority.
4. Always fit a separate numerical reference. For each permitted forcing, auxiliary,
   measured initial value or static covariate, scale its training range to the unit
   interval, omit constants and include one intercept driver. Use a bank of stable
   first-order responses with zero starts. If a controlled specification cannot
   be parsed, restrict the reference to each target's own start and elapsed time.
   For unrecognized prose use the declared data roles and flag interpretation as
   unresolved. No assertion about compliance with the prose is made.

For driver \(x\) and measured start \(y_0\), the reference is

\[
 \tau_k \dot z_{jk}=x_j-z_{jk},\quad z_{jk}(0)=0,\qquad
 \hat y(t)=y_0+\sum_{j,k}\beta_{jk} z_{jk}(t).
\]

Integrate linearly interpolated signals exactly. Use the first 1, 2, or 4 time
constants from the ordered list of fractions 1/4, 1/16, 1, 1/64 of the median
training duration. Fit by ridge regression at penalties 1e−8, 1e−5, 1e−2 or 1,
weighting each event equally. For each output choose the lowest mean error
by leaving one fitting event out at a time, recomputing ranges and time scales
inside each split. Refit on all available fitting events. These settings are a
fixed prediction comparison, without a claim of physical validity or optimality.

Only fall back on an unavailable model or failed simulation. Retain the first
attempt and its reason. Use the numerical reference when no graph can be used.
Last, if even the reference fails, show persistence with an explicit failure flag.
Score persistence separately on every request in all cases. Keep both the
forecast coverage and the proportion produced by the actual graph procedure.
A schema violation or invalid artifact is an error, never an opportunity to
substitute a different fit.

Report the original, exact-preservation and joint variants on the original event
set. Report an additional common-reference-only arm on all events. Do not credit
success to an intervention without a valid within-fold comparison. Use the
previously published descriptive thresholds from the response study for the
peak and intervention summaries. Scores for the entire panel are descriptive
and cannot tune this run or the numbers reported for it.

## Measuring the marginal value of a forecast source

The follow-up measurement was fixed before issuing or scoring the new panel.
For the same event list, first issue persistence, then allow the response
reference. Enable the original fit, protected revision, saved fit, refined
checkpoint and additional fit in that order. The last three are disjoint
ways of handling earlier refusals. Give each new source priority only when
its simulation succeeded. Missing normalization does not change the chosen
source. The last row must exactly reconstruct every issued source.

For each step show the mean event NMSE, the mean of per-variant means, how
many events changed and the mean before and after on those events. If the
score is defined everywhere, an exact decomposition follows. For a roster of
size \(N\) and the subset \(C\) that changes at a step,

\[
  \overline{L}_{\text{after}}-\overline{L}_{\text{before}}
  =\frac{|C|}{N}
    (\overline{L}_{\text{after},C}-\overline{L}_{\text{before},C}).
\]

For an empty change set the step contributes zero. Otherwise a small overall
effect may conceal a large change on a few difficult events. For undefined
scores report denominators and only pair well-defined losses. These are
changes to the prediction procedure with fits reused. The final ablations
must separately match search and optimization budgets when comparing solvers.

## When a forecast cannot identify the right mechanism

A diagnostic tests whether an input combination falls outside the affine span
of its fitting values. Check inputs, auxiliary histories, initial values and
static covariates separately. Subtract one training row and divide each varying
column by its range. For the resulting matrix \(X\), keep the right singular
vectors \(V\) with singular values above
\(\epsilon\max(\mathrm{shape}(X))\sigma_1\) for machine epsilon \(\epsilon\).
Flag a new scaled row \(x\) when the distance to the span exceeds the largest
training residual plus \(\epsilon\max(\mathrm{shape}(X))(1+\|x\|)\).
Separately mark signals with no fitting variation that change in the new
event. These are descriptive warnings. They cannot change an equation,
trigger a different forecast or certify support within a full-rank design.

The independent [control](../scripts/forecast_all/controls.py) makes two
claims indistinguishable. Training events have \(u=v\) and the public
sentence prohibits an effect of \(u\) on \(y\). Two possible true systems
\(\dot y=u\) and \(\dot y=v\) induce identical training distributions,
including under the same Gaussian observation model. Now set \(u=t,v=-t\)
with \(y(0)=2\). The two mean trajectories \(a,b\) diverge. For any common
point forecast \(f\), with mean squared error over post-initial samples,

\[
\max\{L(f,a),L(f,b)\}\ \geq\ \frac{L(f,a)+L(f,b)}{2}
=\ L(f,(a+b)/2)+\tfrac14 L(a,b).
\]

The midpoint attains the worst-case lower bound for these two alternatives
under squared loss. The same argument after expectation applies to randomized
rules if the training distributions coincide. This result concerns the
noise-free means of those two specified systems. It supplies neither a prior
on physical mechanisms nor a guarantee of performance on arbitrary systems.
Independently varying the two signals breaks the premise. Compare both designs
and include a unit conversion and a bounded-error control. The reporting
rule for a possible contradiction should remain active in every case.

## Reproduce

Use the environment and [input schema of research freeze 3](PHASE_C_GRAPH_RELEASE.md).
Keep the working tree, dependencies and numerical settings unchanged on resume.
Use separate, fresh output directories. To run a new training problem or
exercise the deliberately incorrect toy requirement, run the following from the
repository root.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r=output/forecast-example
python -m scripts.graph_release.example --root "$r/source"
python -m scripts.forecast_all fit --root "$r/fit" --public "$r/source/forbidden"
python -m scripts.forecast_all predict --root "$r/fit" --events "$r/source/events.json" --out "$r/predictions.json"
```

Read the chosen key under each event's `method`, then obtain that curve from
`attempts[method].predicted`. The original `scientific_review` travels with
the forecast. For the multi-packet study let `p` contain only public training
packets, one directory per variant. For a quick smoke run leave `p` as shown.

```bash
p="$r/source"
o="$r/panel"
python -m scripts.forecast_all.prepare --root "$o/base" --workers 2 "$p"/*/
python -m scripts.forecast_all.fit --base "$o/base" --root "$o/num" --workers 2 "$p"/*/
common=(--base "$o/base" --numerical "$o/num" --root "$o/forecasts")
python -m scripts.forecast_all.batch "${common[@]}" --workers 2 "$p"/*/
python -m scripts.forecast_all.sensitivity "${common[@]}" --out "$o/probes" "$p"/*/
python -m scripts.forecast_all.inspection "${common[@]}" --out "$o/inspection" "$p"/*/
python -m scripts.forecast_all.score "${common[@]}" --out "$o/scores" "$p"/*/
python -m scripts.forecast_all.inspection "${common[@]}" --out "$o/inspection" --results "$o/scores" "$p"/*/
python -m scripts.forecast_all.figure --results "$o/scores" --out "$o/figure"
python -m scripts.forecast_all.effort "${common[@]}" --out "$o/time" "$p"/*/
python -m scripts.forecast_all.audit --forecasts "$o/forecasts" --results "$o/scores" --out "$o/audit" "$p"/*/
python -m scripts.forecast_all.controls --root "$o/controls"
python -m scripts.forecast_all.clause_control --root "$o/clause"
python -m scripts.forecast_all.report "${common[@]}" --results "$o/scores" --effort "$o/time" --audit "$o/audit" --controls "$o/controls" --clause "$o/clause" --probes "$o/probes" --inspection "$o/inspection" --out "$o/review" "$p"/*/
```

The audit accepts optional `--prior` for a matching freeze 3 final panel and
`--study` for a matching cross-response recheck. It compares older outputs only
after the new forecasts and scores are sealed. The HTML review includes all
trajectories. The accompanying `trajectories.jsonl` has one line per training
event, including the inputs, observations and every successful forecast. The
chosen forecast is `predictions[source]`. The archive also includes event, target, intervention,
decision and ablation tables as well as model details and scientific reviews.

## Follow-up control for a conflicting requirement

This separate development control was motivated by seeing the preceding
toy results. Keep all real prompts and the deployed prediction rule fixed.
Take the three synthetic designs with independent Gaussian observation error
and unit scales from the control above. For the exact same data run both
versions of the public prompt, with and without the single clause prohibiting
an influence of \(u\). Only the assessment under the original prompt has
standing for that problem. Removing a clause in this ablation is an explicit
change to the problem. The official prediction procedure never does this.

Train on the same 32 events with slopes of magnitude 1. Predict four new
events covering all sign combinations of slopes of magnitude 1/2. Freeze all
six decisions and all predictions before scoring. Report the post-initial
mean squared error against the four known mean trajectories, split into equal
and opposite slopes. Retain the original report and separately measure the
filtered linear reference to hold the numerical family fixed. The two worlds
under tied training inputs must share one training packet and one forecast
per prompt. This is a controlled illustration with one matched noise draw,
without a claim of statistical power or a general rule to remove constraints.

## When a previously constant input changes

Before scoring any new event NMSE, run a separate sensitivity calculation
on the sealed predictions. For every external input that had one value in
the fitting subset and changes on the new event, forecast the same event
again with only that input reset to its training value at all times. Keep
the original method, initials and all other supplied histories fixed. If that
method fails on the altered input, record a failure. Do not substitute another.
Report the change in every predicted output, and identify an exact counterpart
only among events omitted together and predicted by the same method.

This is a question about the **issued equation**, independent of observed
outcomes. A positive, zero or negative simulated response can all be unsupported
by training. An unchanged prediction on this pair does not certify the absence
of a pathway. If no such actual counterpart exists, the artificial curve has
no empirical error score. The original scientific statement and the issued
trajectory remain unchanged.

## Reproducibility checks before scoring

A synthetic replay exposed a missing-retry failure in the initial implementation.
Version 2 checks every continuation against the recorded initial result and the
full recovery record, including a declined retry. A missing required receipt
is an invalid experiment. A retry documented as absent is valid. Repeat the
checks on resume and at prediction time. Version 3 also reconstructs the
upstream keys for these primary and continuation stages. A cached single-packet
fit checks its complete history before re-entering the original fitter. A
missing stage must not silently appear because the fitter ran again.
Independently read the original
receipts and compare numerical choices to those computed under the first
implementation wherever both are available.

Retain explicit, nonconflicting sign statements from individual sentences when
other clauses cannot be read. Keep the interpretation unresolved. List outputs
without a recognized domain separately from actual observed violations at
simulation times. Convert integer measurements and forecasts to floating point
before forming differences in the reference and evaluation code.

## Can two forecasts help prioritize inspection?

This supplementary diagnostic was specified before issuing the new forecasts.
It never changes their order, coverage, scientific assessment or fitted parameters.
Work only on requests with two distinct forecast sources, the issued graph and
the filtered linear reference. Record all unavailable comparisons. Scale each
target by the fitting subset's standard deviation and average the squared
differences after initialization exactly as for event NMSE.

For predictions \(g,r\) and an outcome \(y\), let \(L(f)=\|f-y\|^2\) in this
weighted space. The computable squared discrepancy is \(D=\|g-r\|^2\).
The identity

\[
\tfrac12[L(g)+L(r)]=L((g+r)/2)+D/4
\]

implies that at least one prediction has loss at least \(D/4\).
This bound is sharp at the midpoint. It says nothing about which forecast
is worse. Exact agreement can coexist with a large common error. The midpoint
is a mathematical control and has no separate mechanistic interpretation.

Seal the discrepancy ranking before scoring the new panel. With an inspection
budget of one tenth of requests with two comparable predictions, measure what
share of graph NMSE and of graph errors above 0.10 a reviewer could find.
Use fractional weights at the cutoff, evenly shared among ties. Report a
pooled ranking and one that allocates a tenth within each task variant. The
expected share for uniform sampling in either design is 10% whenever the
denominator is positive. These are descriptive development measures.
Measure both errors and check the identity against the actual midpoint
only after the original predictions have been scored. Count how often
\(D/4>0.10\) and the larger loss exceeds that threshold. The ranking can
direct an investigation. It is never a reason to drop a forecast.
