# Correcting an intervention response while keeping the other outputs fixed

19 December 2026 · Public training events only · Development study following [graph research freeze 3](PHASE_C_GRAPH_RELEASE.md)

**Result.** On the only matched infusion in canonical T2-hard the automatic refit changed the predicted glucose response from a rise to a fall. All 4,816 individual insulin predictions stayed equal to the starting model's predictions. Exact preservation succeeded in seven of eight fits flagged by the same screen. A new infusion remains untested. The study keeps the original warnings and abstentions.

## What the count means

A forecast is one successfully issued **whole trajectory** for an event removed before construction, fitting and repair. Each public training packet is partitioned into four groups. A fit that admits a model on the remaining groups can issue rollouts from measured starts, static settings and supplied histories. A warning remains visible. The decision precedes scoring the omitted targets. A declined model may be perfectly capable of drawing a numerical curve.

The original experiment requested 408 events across 28 development variants. It issued 136 regular forecasts and 72 with warnings. No attempted rollout failed. For the 200 abstentions, the training subsets lacked an eligible fit in 72 cases, required schedule evidence in 64 and a supported interpretation in 64. These counts weight each omitted **event**, even though a single refusal can account for several events. Twelve variants covered all omissions. Ten met the release rule of a full training fit, complete omission coverage and mean rollout NMSE at most 0.10.

| Additional retrospective check | Result |
| --- | ---: |
| Mean event NMSE at most 0.10 | 191/208 |
| Every target NMSE at most 0.10 | 188/208 |
| Measurable largest departure from the initial value on every output | 184/208 |
| Magnitude within 20% on all outputs | 173/184 |
| Correct timing on all outputs | 168/184 |
| Both shape conditions | 161/184 |
| Both and every target NMSE at most 0.10 | 151/184 |

Use the signed dominant excursion. Its timing window is the connected set of samples containing the measured extremum with at least 80% of the measured height in that direction. For interventions, compare only events omitted together and forecast by **the same fitted model**. Multiple pairs and outputs can involve the same event. Across the 245 informative pair–output comparisons, 239 met the waveform RMSE limit, 202 also matched the difference at the observed peak, and 198 also matched fitted extremum size and timing. Sixty-six comparisons held other supplied histories fixed and 42 of these passed all response checks.

Of the 161 shape matches, 122 had an informative comparison and 116 of those passed all available intervention RMSE checks. Requiring all the other response checks reduced this count to 85. Of the 151 that also passed the per-target NMSE check, 84 passed every available response check, 28 missed at least one and 39 were untested. With unchanged auxiliary histories required, that last breakdown becomes 8, 12 and 131. Never count an unavailable comparison as a success. These diagnostics did not affect any issued trajectory.

| First stopping point in the shape and intervention audit | Regular forecast | With warning | Total |
| --- | ---: | ---: | ---: |
| No measurable excursion on at least one target | 20 | 4 | 24 |
| Missed individual excursion magnitude or timing | 3 | 20 | 23 |
| No informative comparison for the event | 33 | 6 | 39 |
| Failed response RMSE | 0 | 6 | 6 |
| Failed the remaining response extremum checks | 6 | 25 | 31 |
| Passed the shape and available response checks | 74 | 11 | 85 |
| Total | 136 | 72 | 208 |

Read the checks in order, assigning each event to one row. This table omits the optional NMSE threshold. It includes pairs with differing auxiliary histories. Only one of the 18 variants that issued forecasts had both regular and warning events. The mix of tasks differs, so these counts cannot by themselves establish the predictive value of a warning.

## How the repair works

The [main plan](PHASE_C_CROSS_RESPONSE_PROTOCOL.md) and [exact preservation experiment](PHASE_C_EXACT_RESPONSE_PROTOCOL.md) use the same intervention tests on every compatible model. They run downstream of a verified training decision. The editor receives the contract, fitted graph and fitting rows. It receives no benchmark name, designated pair, designated output, desired sign or extremum time.

1. Inspect every aligned pair with a shared initial condition and a single changed input. Record other changing supplied quantities. For repair require them to match and require a visible observed difference. Compare the **two simulated trajectories** with the corresponding measured difference for each output. No observed target history enters a rollout.
2. At the largest absolute observed difference, flag an opposite or numerically zero fitted effect. Prefer a case with a successful companion response to the same input. Pick one failure per fit by the [ranking](../scripts/cross_response/measure.py), which uses relative error and normalized signal size. Stop if none qualifies. This is a targeted screen for reversals. Absence of a reversal does not certify the model.
3. Try up to four local optimization slots for each of three strategies. Refit the existing coefficients, rank graph edits by level residuals or rank them by intervention residuals. Available edits use a direct input, a decaying memory or both. Each local slot is capped at 60 evaluations. Screening, conditional projection, sensitivity calculations, guard replays and optimization have separate costs. A slot can return more than one checkpoint.
4. To preserve the other targets exactly, collect their full ancestor equations and initializers, including inactive gains. Only coefficients outside that union are eligible for four additional private refits. Also test earlier alternatives whose protected subgraphs and coefficients are identical. In a uniquely solvable deterministic system on the common interval, each protected subgraph has unchanged initial conditions and a closed unchanged vector field. Its output must therefore be the same for any fixed supplied histories. This is sufficient and may be conservative for strongly coupled models. Independently require equality of all sampled protected predictions.
5. Require difference RMSE at most half the observed difference RMS, error at the measured dominant extremum at most 20%, the right orientation, magnitude within 20%, and the timing rule above. Recheck effective pathways, input support, domains, training losses, successful responses, finer integration and input-only prediction. The original level allowances include up to 5% increase in pooled NMSE, up to 10% on individual target and event losses and no increase on the previous worst event for each output, up to numerical slack. Among qualified candidates prefer the smallest change in graph complexity, then lower relative response error, then lower pooled loss and a stable tie break. If the strict procedure fails, preserve the original decision and expose the unresolved response.

This is a separate experimental recommendation. The original warnings, forecasts, scientific disclosures and abstentions stand. An exploratory model does not inherit any statistical confidence statement. The [numerical replay](PHASE_C_RESPONSE_REPLAY.md) handles near-zero subtraction and uses the signed engine on explicit signed contracts.

## What changed on canonical named T2-hard

The search identified the difference between `train_015` and `train_003` without a supplied pair. Both have the same starts, auxiliary signal and 90 g meal. The former has an additional input of 0.35 pmol/kg/min at sampled minutes 30 through 44. It is the only training event with that input active. The original model predicted a rise in glucose where the measurements show a decrease. Its insulin difference was already close at the peak.

| Training measurement | Observed | Original | Exact preservation |
| --- | ---: | ---: | ---: |
| Difference in plasma glucose mass at minute 85, mg/kg | −1.347 | +8.578 | −1.113 |
| Largest signed glucose difference, mg/kg | −1.347 | +9.371 | −1.300 |
| Time of that difference, min | 85 | 67 | 68 |
| Glucose response RMSE, mg/kg | — | 5.457 | 0.283 |
| Glucose response RMSE divided by observed RMS | — | 8.446 | 0.439 |
| Insulin difference at minute 44, pmol/L | +15.992 | +15.883 | +15.883 |
| Insulin difference at its later minimum, pmol/L | −3.796 | −1.484 | −1.484 |
| Time of that later minimum, min | 112 | 67 | 67 |

The selected model changed 11 of 26 coefficients with no change to its ten differential states, one algebraic quantity, equations or initializers. All 4,816 individual insulin predictions were identical, including the excess of about 39 pmol/L in both absolute levels at minute 44. Glucose reached its trough 17 minutes early, at the lower edge of the 68–105 minute window. It recovered halfway at minute 111 versus 122 and reversed sign at 171 versus 146. The later positive rebound remained too small.

At minute 85 the model has two paths from the input to glucose. The estimated contribution via plasma insulin changed from approximately −0.293 to −1.873 mg/kg. A parallel contribution changed from +8.870 to +0.760. Their sum gives the fitted response. A qualifying refit allowing insulin to change had a negative contribution through the parallel path. The observations do not identify one unique decomposition. The independent affine-system integration agreed with the original and strict sampled predictions to within 9 × 10⁻⁸ in their respective units.

The reference event glucose NMSE fell from 0.05366 to 0.04667, while the infused event rose from 0.04168 to 0.04583, a 9.96% increase. The 16-event mean glucose NMSE fell from 0.04952 to 0.04594. The full-model mean over outputs fell from 0.06330 to 0.06150. An edit limited to the infused event after the pulse cannot satisfy both bounds with the original reference curve. For post-onset level residuals, write \(r_{on}=r_{off}+e_{\Delta}\), so \(\|r_{on}\|\ge\max(0,\|r_{off}\|-0.5\|\Delta_{obs}\|)\). Adding the fixed pre-onset loss and applying the original normalization gives a lower bound of 0.05117 on **infused-event glucose NMSE** under that restriction. Its permitted maximum is 0.04585. This explains why the shared refit moved the reference too.

### Would changing only the strengths of those two paths work?

No for the named full fit. As a [separate diagnostic](PHASE_C_RESPONSE_SPAN.md), hold the upstream dynamics and glucose feedback rate fixed. Permit even unrestricted signed gains on **all** differing signals in the reduced glucose equation. The best relative waveform error after projecting the observed difference onto their two unit responses is 80.45%, above the 50% limit. With the new time constants the corresponding bound is 34.21% and the actual fit reaches 43.86%. This explains why reweighting alone cannot fix the original response. It does not require a new state.

Of eight flagged original fits, the first affine check could assess four. In the other four a common nonlinear additive forcing cancels between the two trajectories. Extending the calculation to allow that cancellation gave seven lower bounds above 50% and one at 44.32%. No accepted exact repair or level alternative was excluded. The matrix exponential and two RK4 grids agreed on every decision and on the minimum to within \(1.3\times10^{-10}\). Each minimum is exact on its stored binary64 design. This does not bound the integration error in the underlying ODE. This retrospective calculation had no influence on fit selection.

The hidden disposal scale is also ambiguous. In this fitted model the glucose equation contains the combination \(a-bU\), where \(b>0\), \(U=U_{ii}+qX\), and \(U_{ii}=1\) at **every** training sample. For any \(c>0\), changing \((a,b,q)\) to \((a+(c-1)b,cb,q/c)\) keeps both predicted targets identical while rescaling \(U-1\). This identity applies to the equations wherever the transformed coefficients are permitted. Replaying \(c=1/2\) and \(c=2\) changed sampled glucose by less than \(6\times10^{-14}\) mg/kg and insulin by zero. Thus the repaired response does not distinguish all hidden-state hypotheses.

## Whole events omitted during fitting

Each group in the named example omits four events. The groups containing the sole infusion and its reference each lost required schedule evidence. The two remaining fits produced forecasts for the same eight events with warnings. Five glucose errors improved and three worsened. Mean glucose NMSE fell from **0.05583 to 0.04593**, insulin stayed at **0.11965**, and mean NMSE across the two outputs fell from 0.08774 to 0.08279. There is no omitted pair testing a second infusion. The less restrictive joint repair failed a domain check on one omitted event. Its mean over seven excludes the hardest original event. Never compare it unconditionally with the eight-event mean.

The two usable groups supplied nine meal comparisons. For each, both outputs passed the waveform RMSE and timing checks. Only 11 of 18 passed every response criterion. The other seven missed the value at the measured extremum, six on insulin and one on glucose. The exact refit increased the glucose error there from 23.4% to 34.0% for `train_008` minus `train_002`. Across the complete 245 pair–output comparisons, all three policies (original, exact, and the additional level protection below) had the same 198 passes and 47 misses. Lower mean error on the issued events did not imply additional responses passed.

Across 28 full fits and 112 fitting subsets, 66 original decisions abstained and 74 admitted a model. Eight had an isolated reversal. All eight were T2-hard fits, three full and five on subsets. The joint procedure met its criteria on eight. Exact preservation met its stronger criteria on seven, including all three nominated full fits. The one failure was a subset of the anonymized perturbed variant. Its dominant rebound still pointed the wrong way. The strict policy retained the original there. The 20 affected omitted events, including four unchanged fallbacks, had 10 improvements and six regressions with mean NMSE 0.06779 → 0.06489. Across all packets exact preservation retained coverage and the number passing the full criterion. The related variants reuse trajectories and are not independent evidence.

A separate [timing refinement](PHASE_C_RESPONSE_TIMING_PROTOCOL.md) moved the named trough to minute 70. It improved six training fits under its own criterion. The paired mean over 20 omitted events increased from 0.06489 to 0.06586. This extra-budget comparison is reported separately. In a [shorter-history challenge](PHASE_C_RESPONSE_PREFIX.md) fitting all 16 events only through minutes 75 or 150 yielded no eligible parent at either horizon, so neither produced a later-sample error estimate.

## How much of the cost on a single event was avoidable?

A [supplementary level check](PHASE_C_RESPONSE_PAIR_LEVELS.md) constrained each of the two individual glucose losses to at most its original value plus 2 × 10⁻⁸. Of the eight nominations, one had no exact same-graph solution from the earlier comparison and two already met both limits. Of the remaining five, four had an alternative that met both after fitting a jointly affine block of coefficients and rechecking all guards. The other one was the canonical named full fit.

In that fit the stored quadratic constraints put a lower bound **above 1.0968** on the ratio of infused-event glucose NMSE to its original NMSE plus numerical slack. This holds with `auto0a`, `auto0b0`, `auto0b2` and `auto0b3` free in the selected refit and every other coefficient fixed. An exact rational check of the stored matrices verifies the bound. Besides the intervention at its measured extremum, the certificate uses the level guard for `train_005` and two other measured responses to meal variation (`train_008` against `train_009` and `train_002`). Omitting the other response guards suggested a better level fit that lost three protected comparisons. The bound covers the recorded numerical quadratic problem only.

On the 20 affected omissions the additional affine step changed mean NMSE from 0.06489 to 0.06258, with seven improvements, five losses and eight unchanged. For the eight issued events on the canonical named packet, mean glucose NMSE was 0.03835 with unchanged insulin. These are additional development readouts after examining earlier results. They do not change the main comparison.

This prompted a [conditional rate refit](PHASE_C_RESPONSE_RATES.md). The rule screened all eight decisions and reopened the remaining supported coefficients only for a qualifying same-graph repair that still sacrificed an individual level after the affine step. Just one full fit and no omission fits met this condition. The diagnostic had no designated input, time or target. It tried the 11 coefficients outside the other output's dependency graph. Keeping the main repair's additional landmark protections lowered the infused-event error to 0.04571, still worse than the parent. Under the original response limits the second 60-evaluation allowance produced a different fit in 59 evaluations. The search used 15 sensitivity calculations and three final checkpoints. This setting was tried after the first rate result was known.

| Canonical named full training fit | Glucose difference at 85 | Waveform RMSE | Glucose NMSE, reference | Glucose NMSE, infusion | Mean glucose NMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | +8.578 | 5.457 | 0.05366 | 0.04168 | 0.04952 |
| Main exact repair | −1.113 | 0.283 | 0.04667 | 0.04583 | 0.04594 |
| Alternative protecting both event errors | −1.077 | 0.310 | 0.04256 | 0.04168 | 0.04415 |

All three have identical insulin trajectories. The alternative's infused-event NMSE is 0.0416821855 versus 0.0416821756 for the parent, within the stated 2 × 10⁻⁸ allowance. Its glucose trough is −1.281 at 68 minutes, the error at minute 85 is **19.9977%**, and its response RMSE is 47.95% of the measured RMS. This is a marginal pass. It crosses zero at minute 177. The two fitted contributions at minute 85 are −1.575 and +0.498. An independent linear-system solution agreed within 1.2 × 10⁻⁷. These are the same equations with different coefficients. The later model is an optional alternative. No second infusion was available to choose between them.

## Sensitivity to the number of parent fits

In the original comparison the named perturbed T2-hard task had no eligible parent. A [separate wider search](PHASE_C_RESPONSE_WIDTH.md) tried the next four graph specifications after a failed parent search on each of seven qualifying full packets. Five still abstained. Two yielded warning models. The perturbed named T1-hard fit had no clean reversal. The perturbed named T2-hard fit predicted a glucose difference of −1.011 against −1.278 at the observed extremum. It had the right direction but missed the magnitude threshold. The insulin difference was +15.070 against +15.191. The largest isolated reversal selected for repair concerned **meal effects on insulin**. At minute 112 on `train_006` minus `train_008`, the observed difference was −70.664 and the prediction +0.002 pmol/L. The fitted trough had come 49 minutes early. The same exact-preservation procedure did not resolve it. The extra computation provided no new evidence on omitted schedules.

## Sensitivity to event names and order

In a [separate experiment](PHASE_C_RESPONSE_ORDER.md), a clean copy with arbitrary new event names and the same ordering reproduced the original coefficients and every fitted sample. Reversing the lexical order of the names changed the initial graph, even with the same public requirements, graph clauses and measurements. The algorithm still found the same pair and the same observed glucose trough, corrected the response and preserved every insulin sample **from its own parent**.

Two provisional graphs had nearly identical scores because two adjustable meal filters started with the same time constant. A difference around the fifteenth decimal place determined which graph supplied the glucose equation during the subsequent replacement of the insulin equation. In the reverse-order run, one filter became unused and disappeared. The upstream fitter then introduced a chain of four meal-response states with linear and quadratic terms. The final parent had thirteen differential states and 37 parameters. Holding the earlier parent fixed and changing only the presentation order of the events produced the same restricted repair in every case up to numerical precision.

| Training event order | States | Glucose at 85 before → after, mg/kg | Time of fitted trough | Relative waveform RMSE | Insulin at 44, pmol/L |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 10 | +8.578 → −1.113 | 68 | 43.86% | +15.883 |
| Reversed | 13 | +8.420 → −1.329 | 84 | 24.69% | +15.883 |
| By content | 13 | +8.420 → −1.348 | 79 | 17.42% | +15.883 |

The table reports differences between events. All runs share the same measurements. The improved timing in the larger model does not identify a true pathway. Early scores that agree at machine precision provide weak grounds for discarding structurally distinct alternatives.

The optional control orders events by their content within each fitting subset, retaining duplicates. Applying two independent transformations of the input order and identifiers reproduced the same normalized representation on all 140 subsets. This is an intake check. Only the named case was retrained for the order experiment.

In content order the parent had four meal-filter stages with linear contributions from the last three. Its repair changed 12 of 31 coefficients, leaving the graph fixed. Glucose response RMSE fell from 5.339 to 0.113 mg/kg. The fitted trough was −1.384 at minute 79, six minutes early. It recovered halfway at minute 115 versus 122 and changed sign at 147 versus 146. Glucose NMSE fell on both events, from 0.04262 to 0.02712 without infusion and from 0.03087 to 0.02742 with infusion. The mean over all 16 fitting events fell from 0.04841 to 0.03987. Insulin NMSE stayed at 0.07626. The common excess in both insulin levels at minute 44 was about 45 pmol/L. The training decision still carried a warning.

In each order, the public prediction interface reproduced all 16 original and all 16 revised trajectories given only the starts and supplied signals. At minute 85, the estimated contributions in content order were −0.595 and +9.014 mg/kg before the repair, then −2.603 and +1.255. Optimizing only the gains with the original time constants would have left at least 66.15% relative error on this response. For the revised time constants this lower bound was 17.28%, close to the actual 17.42%.

The content-order check repeated all four omissions, removing the same events before sorting. Each run forecast the same eight of 16 omitted meals, all with warnings. Within a row, the refit preserved each insulin prediction and improved glucose NMSE in five events. The intervention counts here concern nine meal comparisons on each of two outputs.

| Order within each training subset | Mean omitted glucose NMSE, before → after | Mean omitted insulin NMSE, unchanged | Comparisons passing, before → after |
| --- | ---: | ---: | ---: |
| Original | 0.05583 → 0.04593 | 0.11965 | 11/18 → 11/18 |
| By content | 0.07338 → 0.04092 | 0.12042 | 10/18 → 12/18 |

One omitted 150 g meal (`train_005`) accounted for 89% of the content-order improvement. Its glucose NMSE fell from 0.31480 to 0.08281. Without that event the other seven averaged 0.03890 before and 0.03494 after. Both new passes involved this meal. Relative glucose response RMSE against `train_002` fell from 52.4% to 19.7% and against `train_008` from 56.6% to 31.6%. Counting two passes does not give two independent replications. The content-order procedure is an additional sensitivity check, not a new winner chosen on omitted scores.

## Generality and reproducibility

All 140 parent exports were independently regenerated from public inputs and matched the previous release byte for byte at the level of their content hashes. The standalone exact-preservation command produced the same named model as the study. The timing and response ledgers, including predictions, missing events and scores, were identical after the [two implementation fixes](PHASE_C_RESPONSE_REPLAY.md). The official validation and test splits were left closed.

The 18 synthetic controls form nine pairs with changed units and labels. All pairs agreed on whether to intervene and on the count of successful new schedule–output comparisons after the precision fix. With a correct parent or a changing auxiliary alone, no intervention was selected. A shared coefficient required opening an independent path. Several delayed systems passed training and missed one of the eight new comparisons. The synthetic tests supply starting equations. They test the editor. They do not establish arbitrary public-language interpretation, global optimality, physiological identification or performance at a new infusion dose. This development study has no Bayesian or population coverage claim.

## Reproduce

Use a fresh output directory on the project environment with the usual dependencies and the previously prepared public packet directories. One packet contains a public prompt and a training split. The named case below identifies the requested demonstration for the report. The algorithm chooses the response from data. For a different packet, substitute its directory at the single-task entry point.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
u=artifacts/phase-c-development-final-v2/public
n=phase_c_dalla_man_t2_canonical_named_hard_rates_v1
w=output/response-reproduction
mkdir -p "$w"
python -m scripts.cross_response.api fit --public "$u/$n" --root "$w/automatic" --mode exact
python -m scripts.cross_response.alternatives --public "$u/$n" --root "$w/automatic"
```

The second command can also run alone. It starts from the public packet or reuses that packet’s verified exact run. It writes `automatic/levels/result.json`, containing the status, optional alternative and its independent checks. The primary result in `automatic/result.json` contains the original decision, warning reason, nominated comparison, fitted challenger if one qualified and the training audit. For a separately supplied list of permitted forecast events use `python -m scripts.cross_response.api predict --root "$w/automatic" --events inputs.json --out "$w/predictions.json"`. Each event has exactly `time`, `initial`, `inputs`, `auxiliaries` and `covariates`. A refusal cannot be used to obtain a forecast. Reusing an output directory verifies immutable stage records against the packet and method.

The full experiment includes regenerated parents. An existing, verified frozen panel may instead be used for `d`. Supply `--compare output/graph-freeze-20261219/final-panel` to the parent command for an additional equality check against the archived decisions if available.

```bash
d="$w/regenerated"
python -m scripts.cross_response.parents --root "$d" --workers 4 "$u"/*/
python -m scripts.cross_response.study --root "$w/study" --parents "$d" --workers 3 "$u"/*/
python -m scripts.cross_response.strict --root "$w/strict" --parents "$d" --workers 2 "$u"/*/
python -m scripts.cross_response.score --root "$w/study" --parents "$d" --out "$w/scores" "$u"/*/
python -m scripts.cross_response.strict_score --root "$w/study" --strict "$w/strict" --parents "$d" --out "$w/strict-scores" "$u"/*/
python -m scripts.cross_response.event_audit --scores "$w/scores" --out "$w/event-audit"
python -m scripts.cross_response.controls --root "$w/controls"
python -m scripts.cross_response.stress --out "$w/stress"
python -m scripts.cross_response.results --root "$w" --parents "$d" --public "$u" --case "$n" --out "$w/review"
```

Supplementary experiments with their own decisions and costs follow.

```bash
python -m scripts.cross_response.timing --root "$w" --out "$w/refine" --parents "$d" --workers 2 "$u"/*/
python -m scripts.cross_response.timing_score --root "$w" --trial "$w/refine" --parents "$d" --out "$w/refine-scores" "$u"/*/
python -m scripts.cross_response.prefix --root "$w/prefix" --public "$u/$n" --workers 2
python -m scripts.cross_response.prefix_score --root "$w/prefix" --public "$u/$n" --reference "$w/automatic" --out "$w/prefix-scores"
python -m scripts.cross_response.width --root "$w/width" --parents "$d" --workers 4 "$u"/*/
python -m scripts.cross_response.width_check --root "$w/width-check" --batch "$w/width" "$u"/*/
python -m scripts.cross_response.pair_levels --root "$w" --parents "$d" --out "$w/balanced" "$u"/*/
python -m scripts.cross_response.pair_levels_score --root "$w" --parents "$d" --trial "$w/balanced" --out "$w/balanced-scores" "$u"/*/
python -m scripts.cross_response.rate_levels --root "$w" --parents "$d" --affine "$w/balanced" --out "$w/rates-final-landmarks" --guards landmarks "$u"/*/
python -m scripts.cross_response.rate_levels --root "$w" --parents "$d" --affine "$w/balanced" --out "$w/rates-final-original" --guards original "$u"/*/
python -m scripts.cross_response.span_study --root "$w" --parents "$d" --rates "$w/rates-final-original" --out "$w/span-diagnostic" "$u"/*/
python -m scripts.cross_response.order_control --root "$w/order" --public "$u/$n"
```

The ledger of all variants and all requested events is `refine-scores/omissions.csv`. The event and matched-comparison files for the original coverage question are `event-audit/issued.csv` and `event-audit/comparisons.csv`. See `review/models.json`, `review/intervention.csv` and `review/evidence.json` for the model and fitted trajectory comparisons. In those records `original` is the frozen parent, `selected` the joint choice and `strict` the exact-preservation choice. The `levels` arm in those records ranks graph changes by individual losses. The separate `preserve_levels` alternative in `span-diagnostic/summary.json` protects both event losses after the exact refit. The experimental timing extension has its own `refine-scores/summary.json`. The review packet includes supplemental sensitivity scripts and reproduction commands in its README.
