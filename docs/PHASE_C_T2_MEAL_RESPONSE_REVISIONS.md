# Revising the T2 meal response on public training trajectories

The starting model peaks early on single meals and late on split meals. One constant time shift would move one group in the wrong direction. This experiment tests whether a meal's effect needs to depend on the meal that preceded it, on the evolving glucose state, or on both.

## Evidence and evaluation

All data come from the 16 T2-easy training events. Eleven have meals, including three split meals and one meal with administered insulin. Five have no meal. Each forecast receives the supplied forcing and auxiliary trajectories and the initial values of plasma glucose and insulin. All later target measurements enter fitting or scoring only. The fitted equations use neither event identifiers nor the time of the next meal.

For the **all-training fit**, one shared model must reproduce all 16 trajectories. For the **grouped assessment**, four rotations each use eight training events for fitting, four to choose the equation, and four to score the selected equation. The three shifted copies of the 90 g meal and its infusion counterpart stay together. Thus the omitted infusion in one rotation is the only such intervention in the data. The earlier model is also refitted on the same eight events in each rotation. Families use one shared set of coefficients across events in each fit.

The insulin checklist accepts a dominant peak within 10 minutes, a rise within the larger of 5 pmol/L or 10% of the measured rise, and errors at the endpoint and in the final-hour change each within 5 pmol/L. The peak rise is measured relative to the level at meal onset. For split meals, peaks with prominence of at least 10 pmol/L must match in number and each must fall within 10 minutes of its counterpart. Errors in glucose and disposal are also reported in their own units. These are experimental tolerances, not clinical targets. Families were developed by examining training trajectories, including schedules reused in the rotations. The grouped experiment measures sensitivity to omitted fitting schedules. An independent estimate requires new evidence.

## Equation revisions

| Evidence or question | Candidate and fitting decision |
| --- | --- |
| A delayed second meal can reverse the direction of the peak-time error. | Compare the parent with linear meal transit, interacting fast and slow meal histories, a joint insulin–disposal edit, and two parallel meal transit compartments with history-dependent routing. Fit all three targets, then rank by meal features subject to protection of each target's error. |
| Route changes alone merge two observed insulin peaks or fit the wrong peak height. | Fit a bank of causal pulse responses to meal rate, intensity and prior exposure, with ordinary, target-protected and slow-recovery versions. A separate 18-coefficient comparator uses recent changes in predicted plasma glucose and supplied tissue glucose and glucose production. |
| How much can a more flexible causal equation reproduce with the same public inputs? | Compare 12, 24, 48 and 96 localized smooth responses in measured-source space. Solve once for insulin coefficients and once for disposal coefficients at each size. Prefer more complete meal responses on selection events after checking each target against the parent. This is a capacity comparison with different parameter counts and numerical costs. |
| Can a shared coefficient vector satisfy explicit late-response measurements while preserving the meals already reproduced? | Keep the 96 centers and model equations fixed. Use fitting-event inequalities on the coefficients, rerun the positive trajectory and disposal balance, and check every meal. Compare with the same unconstrained 96-center model on the same rotations. |

The pulse bank has 33 shared fitted coefficients in the shorter version and 42 in the version with slower recovery. In the local-response model, the features are changes since the start and departures from 20-minute exponential running averages of predicted plasma glucose, supplied tissue glucose and supplied glucose production. Two filtered meal rates complete the eight coordinates. Select centers by farthest-point traversal on fitting-source values. Multiply each Gaussian function of these coordinates by a gate computed from the 60-minute filtered meal input. The gate is zero before a meal.

Writing the resulting functions as `K(x)`, the insulin revision is

\[
8\dot r=a^\top K(x)-r,\quad r(0)=0,\qquad I=I_{\rm parent}\exp(\operatorname{clip}(r,-3,3)).
\]

This representation gives a positive insulin response for a positive parent. The parent insulin equation is integrated during prediction. Its measured trajectory is never a source. The revised insulin drives the delayed insulin-action state in the disposal equation. The latter adds a second shared combination of the same basis and enforces the public balance \(U=U_{ii}+\max(0,D)\). With 96 centers the law has 192 fitted response coefficients, alongside the frozen parent and the centers/scales estimated from fitting inputs. A good fit can establish representational capacity without identifying a physiological equation.

### What the 87-center result tells us about model discovery

The response correction itself uses six scalar differential states in a direct ODE realization. Three track 20-minute averages of glucose-related quantities, two track recent meal intake, and one tracks the insulin correction \(r\). All 87 Gaussian terms can be evaluated from these shared signals and the current inputs. Each term measures proximity to one region covered by training trajectories. Its two weights adjust insulin and disposal in that region. Increasing the number of centers increases the flexibility of both equations without adding a physiological compartment.

The center count came from a predictive criterion. We introduced the Gaussian family after the smaller equations missed meal peaks and recovery, fitted 96 centers, then dropped centers along one ordering with the other weights fixed. With 86 centers every training meal still passed the feature checks, but the maximum insulin error rose from 26.35 to 27.08 pmol/L. Keeping 87 preserved the previous bound. This procedure establishes how one fitted equation can be compressed. It leaves open how small a different equation could be.

For mechanistic discovery, retain the dense response as an empirical reference. Compare smaller alternatives by the processes they represent, their state and parameter counts, and their predictions on omitted meal schedules. An earlier meal-memory revision illustrates a testable edit. A single state accumulates meal input, decays with a shared time constant and stimulates insulin after ingestion ends. Its fitted time constant was 62.79 minutes. The model improved the late response, while shifted meal peaks were still 33–34 minutes early. Those timing errors motivate testing where a delay enters the equations. [Candidate 15 meal-memory equations and fit](../work/agent-comms/2026-11-08-t2-breadth-fitting-results.md)

To replay the smaller archived models on the four training rotations, run `.venv/bin/python -m scripts.audit_t2_interpretable_meals` after the meal-history campaign. On ten omitted meal-only schedules the four-state parent without the optional pulse achieved mean three-target NMSE 0.05041, and the two-route transit version achieved 0.05007. Their dominant insulin peaks fell within ten minutes on zero and one schedules, respectively. Neither fit reproduced every insulin feature on any omitted meal. These results locate a specific target for the next mechanistic revision. They cover two saved families under their original fitting budgets.

## Results on the training schedules

| One model fitted to all events | Meals meeting the insulin checklist (of 11) | Dominant peak time MAE (min) | Rise MAE (pmol/L) | Three-target NMSE |
| --- | ---: | ---: | ---: | ---: |
| Sequence parent | 0 | 20.27 | 24.05 | 0.02090 |
| Pulse model with slow recovery | 6 | 1.27 | 6.85 | 0.01044 |
| Local response, 96 centers | 8 | 0.82 | 1.98 | 0.00727 |
| Same centers with peak and recovery constraints | 11 | 2.45 | 9.35 | 0.01170 |
| Same centers with an additional whole-curve error check and concentration-weighted fitting | 11 | 1.09 | 1.78 | 0.00702 |

The pulse model recovered the two peaks in each of the split schedules that the parent merged. On the constrained 96-center replay, their predicted times were 88/128 and 153/200 minutes, against 89/131 and 151/205. The third split schedule had one measured peak, at 115 minutes, and one predicted peak, at 114. A fourfold refinement from 0.5 to 0.125 minutes preserved every meal checklist result. These are matches to features on the measurement grid.

The constraints include endpoint and peak-level bounds, inequalities comparing peaks and valleys, and bounds on the final-hour insulin change in physical units. A bounded numerical solve chooses shared coefficients, then the complete nonlinear rollout verifies the bounds and the actual list of peaks. Further constraints can be added at sampled reversals missed in the first solve. The algorithm also refits disposal after the insulin change.

The fit illustrates why a feature checklist and a whole-trajectory measure are both necessary. At minute 191 after the 150 g meal, insulin was 52.13 pmol/L. The 96-center fit predicted 53.03. Calibrating it to peak and recovery constraints raised this prediction to 131.67. The calibrated fit met the reporting tolerances while increasing insulin NMSE from 0.00123 to 0.01164. At the same time, all three targets had aggregate error no worse than the original sequence parent. An aggregate guard alone therefore permits large local losses.

Across ten omitted meal-only schedules, choosing among basis sizes gave mean three-target NMSE 0.02495 and dominant peak timing MAE 7.6 minutes, versus 0.05041 and 21.2 minutes for the refitted parent. One of the ten selected forecasts met every insulin criterion. A separate selection among the parent and the two fixed-size fits advanced the parent once and the unconstrained 96-center fit three times. It achieved 0.03818 and 21.2 minutes on those same ten schedules. The single meal-plus-infusion schedule is reported separately because its fitting fold has zero infusion throughout.

The final fit puts the insulin error in concentration units into the constrained optimization objective. It checks every measured training time against the previous fit's maximum absolute insulin error and verifies both insulin and disposal NMSE. It can add constraints at a witnessed violation and refit. The fit used the same 96 centers and 192 coefficients. Three constrained rounds sufficed. In this full-data fit the changed objective met the whole-curve bound without requiring an additional cut for exceeding it. The largest error on a meal event fell from 21.48 to 16.11 pmol/L. The largest across all 16 events remained 26.35 on a fasting event. Insulin at minute 191 in the large meal became 59.37 pmol/L. Its dominant peak was 583.10 pmol/L at minute 94, against 583.10 at minute 95. All prominent peak lists matched within 10 minutes even on single meals, and the finer-grid replay preserved every result on the registered checklist.

An all-training control isolated the effect of changing the fitting objective. Taking the identical concentration-weighted step and refitting disposal without imposing the shape constraints gave insulin NMSE 0.00059. Nine of eleven meal schedules passed the registered checklist, which checks secondary peaks only on split meals. Eight passed when all prominent peaks on single meals were also required. The final constrained fit passed both definitions on all eleven. This separates the improvement in numerical fitting from the additional peak and recovery matches.

The final all-training target NMSEs were 0.01922 for glucose, 0.00080 for insulin and 0.00104 for disposal. The unchanged glucose equation still misses the dominant glucose peak by 4.64 minutes on average. The insulin-infusion effect at minute 44 of the two otherwise matched training schedules was +4.51 pmol/L in the final model and +15.99 in the measurements. An accurate individual meal trajectory can therefore still give the wrong *difference* between interventions.

The final selection among parent, unconstrained 96-center fit, and whole-curve-checked 96-center fit chose the parent once, unconstrained twice, and the new fit once. On ten omitted meal-only schedules, selected NMSE was 0.03856 versus 0.05041 for the parent. Zero selected forecasts passed the entire checklist. Always fitting the new family gave 2/10 complete matches and NMSE 0.03688 on those ten schedules. On all 16 omitted training events it gave NMSE 0.10992 versus 0.10129 for the parent. The sole infusion schedule accounts for much of the difference between these populations. None of the comparisons opens the official validation or test partition.

## Reproduction

The runners use local CPU resources and the preceding sealed sequence model. Each records its training cohort, parameters, decisions and forecasts under `output/`. Selection is recorded before the assessment forecast is scored. Existing numerical receipts support deterministic resume.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.run_t2_meal_history_revision
.venv/bin/python -m scripts.report_t2_meal_history_revision
.venv/bin/python -m scripts.run_t2_meal_shape_revision
.venv/bin/python -m scripts.report_t2_meal_shape_revision
.venv/bin/python -m scripts.run_t2_meal_response_capacity
.venv/bin/python -m scripts.run_t2_meal_constrained_recovery
.venv/bin/python -m scripts.report_t2_meal_recovery_constraints
.venv/bin/python -m scripts.check_t2_meal_response_grid
.venv/bin/python -m scripts.run_t2_meal_curve_guard
.venv/bin/python -m scripts.report_t2_meal_curve_guard
.venv/bin/python -m scripts.audit_t2_meal_fitting_objective
.venv/bin/python -m scripts.check_t2_meal_response_grid --source output/t2-meal-curve-guard-20261201
```

The final comparison and the 150 g recovery plot are in `output/t2-meal-curve-guard-20261201/REPORT.html`. The same directory contains the full fitted model, per-event forecasts for each arm, and the numerical grid check. The [implementation](../scripts/t2_meal_curve_guard.py) records the coefficients and optimization receipts for both the original and accepted model.

## Reusing the training evidence

Three experiments separate the ability to reproduce a meal, forecast a different meal schedule, and estimate the effect of adding an infusion. They use the public T2-easy training events. Each of four rotations keeps four whole events out while eight are used for fitting and four for selection. Shifted copies of the 90 g schedule stay in the same group. These are development results on previously studied rotations.

**Choose a smaller equation.** Start from the same parent and select 4, 8, 12, 24 or 48 shared terms by forward least squares on the fitting events. Candidate terms include filtered meal histories, bounded changes in glucose sources, and the earlier localized smooth functions. Each retained term has one fitted insulin weight and one disposal weight. The comparison counts these weights separately from the parent parameters, estimated centers, scales and filter states. A complete meal must reproduce the dominant peak timing and rise, endpoint, final-hour change and every prominent peak. The full-data fit with 48 selected terms reproduced 10 of 11 meals. On the remaining split meal it predicted peaks at 125, 151 and 210 minutes, against measurements at 151 and 205. Its largest insulin error across all trajectories was 81.13 pmol/L. The earlier 96-center model achieved 11/11 with a maximum of 26.35 pmol/L. No candidate met the full requirements on both fitting and selection schedules in any of the four rotations. On ten omitted meal-only events the compact selection yielded mean three-target NMSE 0.04587, versus 0.02495 for the earlier choice among basis sizes. Two of the four selected compact fits retained the parent exactly.

Starting from the successful equation gave a smaller model. Rank the 96 existing centers by the change in standardized insulin and disposal forecasts when each is removed on fitting schedules. Then test all 97 sizes along that ordering by dropping centers and their two weights. Keep every other coefficient fixed. The first size that reproduced all eleven insulin meal profiles, protected each target relative to the parent and preserved the maximum insulin error of 26.35 pmol/L was 87 centers (174 response weights). At 86 centers the profiles still passed, but the maximum error rose to 27.08. The uncalibrated 87-center fit gave full-training NMSE 0.00707. On omitted meals, screening the subsets on fitting and selection events kept 96, 84, 96 and 82 centers in the four rotations. Pruning gave NMSE 0.03697 and two complete meals out of ten, close to the unpruned 0.03688 and two of ten. The search exhausts a single ordering of centers. Other subsets or different equations could use fewer coefficients.

**Refit after selecting the size.** Freeze each earlier size decision, then add the four selection events to fitting. Continue scoring on the original four omitted schedules with the original normalization. Across the ten omitted meal-only events the mean NMSE was 0.02495 before refitting, 0.03330 when updating only the two response-weight vectors, and 0.02042 when refitting the entire family including the parent and response centers. Seven of ten improved in the last comparison. Mean dominant peak timing error fell from 7.6 to 6.4 minutes and mean rise error increased from 14.59 to 15.13 pmol/L. Three forecasts passed the earlier checklist. Two also recovered all prominent peaks. The third forecast introduced a spurious peak at minute 39. Across all 16 omitted events, mean NMSE fell from 0.07691 to 0.07285. Refitting the selected compact families also improved their meal-only scores, to 0.04140 when retaining the parent wherever the fitted correction had been zero, or 0.03117 when rerunning feature selection at the nominal size. These comparisons use additional fitting work and the same population of training events.

**Fit the observed intervention contrast.** The training set contains a pair of 90 g meals with the same initial observations, one with added insulin infusion. At minute 44 the insulin difference between the records is +15.99 pmol/L. Fitting the existing infusion gain to the paired difference after infusion onset moves the prediction from +4.51 to +14.92 and reduces contrast RMSE from 2.54 to 1.13 pmol/L. All 15 uninfused trajectories retain exactly the same forecasts. Both models reproduce all eleven meal checklists. Mean full-training NMSE changes from 0.0070213 to 0.0070234. The observed contrast includes the subsequent differences in supplied trajectories as well as the administered input. Only one training schedule contains any infusion.

The 87-center model can also accommodate this difference. Calibrating its existing gain changed the minute-44 contrast from +4.52 to +14.90 pmol/L and its post-onset contrast RMSE from 2.53 to 1.13. Its full-training NMSE changed from 0.007067 to 0.007074. It retained all eleven complete meal profiles, the sampled maximum insulin error of 26.35 pmol/L and positive forecasts for all three targets on every recorded training time. The reusable endpoint is `output/t2-meal-incumbent-pruning-20261201/gain-fit/calibrated-model.json`.

The limitation outside this dose range can be stated exactly. Let \(A(t)=\int_0^t u_{\rm insulin}(s)\,ds\). Its maximum across training is 5.25 pmol/kg. A hypothetical additional term \(c\max(A-5.25,0)\) in the insulin equation would vanish on every training trajectory for any coefficient \(c\), and could change forecasts at a larger accumulated dose. Selecting its coefficient would require additional evidence or an assumption about the response outside the observed range.

The report with figures and per-event scores is `output/t2-compact-meal-20261201/REPORT.html`. Run the following in order after the preceding meal-response campaign.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.run_t2_compact_meal
.venv/bin/python -m scripts.prune_t2_guarded_meal
.venv/bin/python -m scripts.refit_t2_selected_meal_models
.venv/bin/python -m scripts.refit_t2_compact_meal
.venv/bin/python -m scripts.audit_t2_matched_infusion_contrast
.venv/bin/python -m scripts.audit_t2_matched_infusion_contrast --pruned-source output/t2-meal-incumbent-pruning-20261201
.venv/bin/python -m scripts.report_t2_compact_meal
```

## Revising the eight omitted meal responses

The starting forecasts come from the per-fold models refitted on 12 schedules. The earlier 174-weight export serves a different purpose. It records a single descriptive fit to the entire training set, including the infused event. It uses 87 localized Gaussian functions of eight coordinates derived from the supplied meal, tissue glucose and glucose production, and simulated plasma glucose. Each function has one insulin weight and one disposal weight. The parent equations, center locations, scales and width are additional parts of the model. These shared response functions give it substantial statistical flexibility for eleven training meals.

The strict outcome requires five insulin features on each meal. The dominant peak must fall within ten minutes of the measured one. Rise must be within the larger of 5 pmol/L and 10% of the measured rise. Final level and the change over the last 60 minutes each have a tolerance of 5 pmol/L. All interior peaks with prominence at least 10 pmol/L must match in number and timing. On the baseline's eight failing omitted meal-only schedules, seven missed the final level or final-hour change. One missed dominant peak timing, one missed rise and two missed the list of peaks. A meal may miss several checks.

Each rotation diagnoses the baseline on its eight fitting and four selection events. Peak failures nominate fast causal filters (5 and 20 minutes), recovery failures nominate slow filters (35 and 90 minutes) and a combination nominates both families. The filters describe recent changes in the glucose sources and the meal input. Two shared regularized fits calibrate insulin response and then disposal on the eight fitting events. Selection prioritizes complete meal-only profiles, then fewer failed checks, then meal-only NMSE. The target-error guards and unchanged baseline are retained. Each selected family is refitted on all twelve development events. All four choices and model digests are stored before any omitted forecast is scored.

| Omitted meal-only outcomes, ten schedules | Baseline | Revised filters | Refit existing weights only |
| --- | ---: | ---: | ---: |
| All five features pass | 2 | 4 | 2 |
| Mean three-target NMSE | 0.02042 | 0.01737 | 0.02262 |
| Mean absolute dominant peak timing error (min) | 6.4 | 7.4 | 6.5 |
| Mean absolute final insulin level error (pmol/L) | 7.77 | 3.70 | 7.67 |
| Mean absolute final-hour change error (pmol/L) | 6.24 | 5.17 | 6.21 |

Both newly complete schedules belonged to fold 2, which selected a combination of short and long filters. For the 60 g single meal (`train_002`), final-hour change error fell from +8.38 to −0.16 pmol/L. For the split meal (`train_010`), final level and final-hour change errors fell inside their tolerances. The earlier passes (`003`, `008`) remained complete. The model kept the baseline in fold 0 and chose slow filters in folds 1 and 3. The selected revisions added 0, 74, 134 and 74 response weights respectively. The fold 2 revision replaced the earlier localized insulin correction and retained the earlier disposal correction.

The 150 g schedule accounted for the overall NMSE improvement (0.09887 to 0.06794 on that schedule). The other nine averaged 0.01171 before revision and 0.01175 after it. The 150 g forecast still missed the first peak and acquired a dominant peak timing error of −14 minutes. The sole meal-plus-infusion schedule was scored separately, with NMSE 0.95952 under both policies. A replay with frozen coefficients at 0.125-minute integration steps, down from 0.5 minutes, confirmed every individual checklist verdict in both arms. These rotations have been used for method development, and both additional complete forecasts come from one rotation. Official validation and test data were kept closed.

The control preserves the input dependencies, basis centers and number of coefficients. It fits the existing weights against errors in concentration, peak contrasts and/or late recovery. It allows at most 10% relative NMSE growth per target on the fitting and selection events. It uses the same folds and unchanged-model option. The two policies have different search budgets and guards, so the comparison establishes the outcome for each complete procedure.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.run_t2_meal_feature_weights
.venv/bin/python -m scripts.run_t2_meal_feature_revision
.venv/bin/python -m scripts.check_t2_meal_feature_grid
.venv/bin/python -m scripts.report_t2_meal_feature_revision
```

The illustrated per-schedule audit is `output/t2-meal-feature-revision-20261201/REPORT.html`. Each fold's selected model is saved in its `models` subdirectory.

## Can a small model explain when insulin peaks relative to glucose?

The observed dominant insulin peak follows glucose by 30–35 minutes in each of the seven uninfused single meals. In the three uninfused split schedules it comes 6, 12 and 21 minutes earlier. These are differences between maxima over a whole schedule. On a split meal each maximum may correspond to a different pulse. Three of the seven single meals are time-shifted copies of the same 90 g intervention.

The pulse-free parent has four states: filtered meal input \(M\), plasma glucose, insulin and delayed insulin action. Let \(r\) be ingestion rate, let \(z\) be standardized plasma glucose, and write \(M=L_m(r)\) for the parent's first-order meal filter. We fitted four small equations with the same time-aware objective and allowance of 1,200 residual evaluations each. All use the same positive insulin drive, known infusion, algebraic disposal balance and causal initial values. The two controls refit the original four-state model and change which meal signal drives insulin. The latter control is also the common limit obtained by bypassing the fifth state in either hypothesis.

| Family | Meal signal in glucose equation | Meal and glucose stimulation in insulin equation |
| --- | --- | --- |
| Four states, original | \(M\) | \(a r + b z\) |
| Four states, shared meal appearance | \(M\) | \(a M + b z\) |
| Five states, absorption delay | \(A=L_a(M)\) | \(a A + b z\) |
| Five states, secretion delay | \(M\) | \(S=L_s(aM+bz)\) |

The two five-state models each optimize 18 shared coefficients including time constants, one more than either control. All arms use the archived training-event scales and fasting levels from the same fold. In the absorption hypothesis, swapping the two time constants in the series of meal filters gives the same output from zero initial conditions. These data cannot label which of those time constants belongs to the earlier compartment.

The four historical rotations use eight fitting events, four selection events and four omitted events. All hypotheses have independent retention decisions. Selection requires both peak times and their signed difference to fall within ten minutes on each informative meal, preserves the five existing insulin features on every meal and limits each target's NMSE to 110% of the archived parent's on the selection events. We report partial successes as counts. The ten uninfused omitted meals are the primary comparison. The five fasting schedules and single infused schedule are reported separately. These are all public training events previously used for method development.

| On ten omitted meals without infusion | Glucose peak within 10 min | Insulin peak within 10 min | Both peaks and lag within 10 min | Timing and all insulin features | Mean three-target NMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archived four-state parent | 10 | 0 | 0 | 0 | 0.05041 |
| Same four-state equations, timing-aware refit | 10 | 6 | 5 | 0 | 0.07352 |
| Four states, shared meal appearance | 10 | 2 | 1 | 0 | 0.07237 |
| Five states, absorption delay | 9 | 2 | 0 | 0 | 0.06715 |
| Five states, secretion delay | 10 | 4 | 3 | 1 | 0.07023 |

Neither hypothesis qualified on a complete selection fold. The secretion model reproduced the insulin features and met the timing tolerance on one omitted split meal. Its predicted lag there was +3 minutes, compared with −6 minutes observed. On the other two split schedules both delay models merged the two prominent insulin peaks into one and missed the early dominant peak. In `train_010`, insulin peaked at minutes 151 and 205, with the first peak higher, and glucose peaked at 172. The secretion model placed glucose at 171 and produced a single insulin peak at 199. A strictly positive delay in a physiological equation is compatible with a negative difference between the dominant peaks of two multipeak signals.

Bypassing each new lag at the frozen coefficients shows what the fitted model uses. Bypassing secretion left every glucose forecast identical and increased mean absolute lag error on omitted meals from 18.8 to 26.9 minutes. Bypassing absorption reduced that timing error from 20.2 to 16.3 minutes while increasing mean three-target NMSE from 0.06715 to 0.09582. Fourfold finer integration preserved every scored timing and insulin-feature verdict in both hypotheses.

To reproduce the matched experiment, run the following after the archived meal-history fits.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_t2_paired_peak_delays
.venv/bin/python -m scripts.check_t2_paired_peak_delays
.venv/bin/python -m scripts.report_t2_paired_peak_delays
```

### Fitting the relative heights of competing peaks

The primary comparison exposed a failure to separate two measured insulin peaks. In an exploratory follow-up on the same training rotations, we kept each equation and its starting parameter vector. One continuation kept the original fitting objective. A second added insulin contrasts from the fitting events: differences between prominent peaks, their neighboring valleys and shoulders, and penalties for reversals along an observed rise or fall. The contrasts affect coefficient estimation only. Both objectives received up to 600 additional residual evaluations per fold and family.

Both delay equations recovered two prominent peaks at **150 and 202 minutes** on the omitted 30 g meal followed 120 minutes later by 60 g (`train_010`). The observations peaked at **151 and 205 minutes**, with the first peak higher. Insulin's dominant peak preceded glucose by 21 minutes in the data, 16 minutes under delayed absorption, and 18 minutes under delayed secretion. Both fits also met the insulin-rise tolerance on this schedule. Both underestimated the final insulin level and the final-hour change. On the omitted 45 g + 45 g meal spaced 60 minutes apart (`train_009`), the measured insulin peaks were at 89 and 131 minutes. Both equations still produced only one prominent peak, at 126 or 128 minutes. Fourfold finer integration preserved the peak pairs on `train_010` and every meal-feature verdict across the two hypotheses.

| Ten omitted meals | Joint timing on original vs. peak-contrast continuation | Mean absolute lag error (min) | Mean three-target NMSE | All insulin features and joint timing |
| --- | --- | --- | --- | --- |
| Absorption delay | 0/10 → 2/10 | 20.2 → 15.9 | 0.06715 → 0.09684 | 0/10 → 0/10 |
| Secretion delay | 3/10 → 3/10 | 18.8 → 13.7 | 0.07023 → 0.09711 | 1/10 → 1/10 |

Neither continuation qualified on a whole selection fold. One failure is already visible in the **selection data**, before forecasting the omitted schedule. In fold 2, the 30 g single meal (`train_001`) raises observed insulin by **70.63 pmol/L** over the first 120 minutes. The two fitted models stay at about **25.59 pmol/L**. Their insulin drives take the larger of a glucose-dependent basal level and a stimulus. At every integration point in this interval, the stimulus lies below the basal level. Even its closest approach is 55.1 pmol/L below basal in the absorption model and 63.4 below in the secretion model. The omitted `train_010` begins with the same 30 g meal and shares this error before the second dose. Both placements can therefore reproduce the two later peak times while missing most of the response to the first meal. This is a property of these fitted equations and coefficients. A small model could instead allow modest stimulation to add to basal secretion, while retaining the glucose-dependent fasting response.

```bash
.venv/bin/python -m scripts.run_t2_peak_order_continuation
.venv/bin/python -m scripts.check_t2_paired_peak_delays --source output/t2-paired-peak-order-v1 --peak-order
.venv/bin/python -m scripts.report_t2_paired_peak_delays --continuation output/t2-paired-peak-order-v1
```

The experiments use public training data throughout. The results compare the fitted alternatives and leave identification of a physiological delay open. The report includes the individual schedules, both fitting objectives, and the outcomes on fitting, selection and omitted events. [Illustrated comparison](../output/t2-paired-peak-delays-v1/REPORT.html)

### A graded response to small meals

In the previous fold 2 models the insulin production target was `max(B,H)`, where `B` is glucose-dependent basal production and `H` is the stimulated production target. A 30 g meal left `H` below `B`, so insulin stayed flat. We compared that equation to one predefined revision, `tau_I * dI/dt = max(B + J, H) - I`. The meal term `J` reuses the existing nonnegative meal coefficient. In the absorption model it acts through the delayed absorption state. In the secretion model it acts through meal appearance while the other stimulus still passes through the secretion delay. Each hypothesis keeps five ODE states and 18 fitted coefficients.

To isolate the effect of the equation, we first applied the edit with the coefficients from the previous peak-order experiment held fixed. On the fold 2 selection meal, the insulin rise increased from zero to **38.89 pmol/L** with delayed absorption and **47.41 pmol/L** with delayed secretion. The observed rise was **70.63 pmol/L**. At identical coefficients the edit preserved all forecasts on the five meal-free schedules. With no meal history, `J = 0`. The single 30 g meal and the 30 g + 60 g schedule have the same early input and response up to the second meal.

The matched refits started each drive law at the same archived primary coefficients within each family and fold. Both laws were fitted against the same trajectory, peak-order, recovery, and first-rise residuals. Each fit had an allowance of 1,200 residual evaluations. The first rise is the largest insulin increase from the first meal onset until the second meal, 120 minutes, or the end of the record, whichever comes first. Its tolerance is the larger of 5 pmol/L and 10% of the observed rise. Selection also required the previous peak, insulin-shape and three-target NMSE criteria and a final-hour insulin RMSE of at most 5 pmol/L on each fasting selection event. Folds without a fasting selection event report that check as unassessed. All decisions were recorded before scoring the omitted events.

| Ten omitted meals without insulin infusion | First rises within tolerance | Glucose peak, insulin peak and their lag all within 10 min | Mean absolute lag error (min) | Mean three-target NMSE |
| --- | ---: | ---: | ---: | ---: |
| Absorption delay, original | 4/10 | 1/10 | 16.0 | 0.08536 |
| Absorption delay, revised | 4/10 | 1/10 | 30.4 | 0.09075 |
| Secretion delay, original | 4/10 | 2/10 | 19.5 | 0.07825 |
| Secretion delay, revised | 6/10 | 1/10 | 31.2 | 0.09946 |

On the omitted **30 g single meal**, the revised absorption and secretion models predicted rises of **73.21 and 64.05 pmol/L**. Both met the tolerance, but peaked at **minutes 26 and 14**. Observed glucose peaked at minute 81 and insulin at **111**. The original matched-budget models placed insulin's peak at minutes 108 and 110. At minute 14 the observed rise was only 6.1 pmol/L. Removing the new meal term at the revised coefficients eliminated both premature prominent peaks. On the separately omitted **30 g + 60 g** schedule, the same initial 30 g exposure was forecast by models from a different fold. The edit raised their first responses from zero under the matched controls to 27.67 and 26.76 pmol/L. Both fell short of 70.63.

All four refit arms passed the final-hour fasting criterion on all five omitted fasting events. Neither revised model passed all selection criteria in any fold. One omitted schedule included insulin infusion. Its fitting fold contained no administered insulin, leaving the infusion coefficient unconstrained by those eight fitting events. The illustrated report lists this forecast separately. Fourfold finer integration preserved all individual feature pass/fail decisions over the 64 omitted event/model combinations.

The first-rise metric rewards a correctly sized increase even when it occurs early. In the 30 g selection trajectory in fold 2, observed insulin continued rising after glucose peaked. One next comparison would sustain meal-stimulated secretion through the existing glucose state and measure the early and late portions of the rise separately. The single-meal fitting events also give a dose constraint. Across 30, 60, 90, 120 and 150 g at time zero, observed rise per gram increased from 2.35 to 2.72, 3.06, 3.39 and 3.72 pmol/L per gram. Each fold contained at least two of these doses among its eight fitting events and showed the same ordering. Several combinations of nonlinear glucose response and meal absorption could produce that pattern. Both biological hypotheses remain candidates for that comparison. These results use rotations of the public training set previously used to develop the model. [Trajectories and per-event results](../output/t2-additive-meal-drive-v1/REPORT.html)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_t2_additive_meal_drive --workers 4
.venv/bin/python -m scripts.check_t2_additive_meal_drive
.venv/bin/python -m scripts.report_t2_additive_meal_drive
```

### Do the early and sustained responses both contribute?

The original and revised insulin forecasts in the previous experiment appeared complementary on the isolated 30 g meal. We added their departures from the observed initial concentration, counting that initial value once. This slightly improved insulin NMSE over both component curves on that schedule, the only such case among ten omitted meal-only schedules for either delay hypothesis. At minute 111 measured insulin was 96.2 pmol/L and the two delayed-absorption forecasts were 87.1 and 38.4. With initial insulin 25.6, the sum gave 99.9. On the 30 g + 60 g schedule the same arithmetic at minute 151 gave 488.1 against 231.8 observed. Both models already responded to the second meal.

| Insulin output, ten omitted meals | Absorption delay NMSE | Secretion delay NMSE |
| --- | ---: | ---: |
| Original | 0.1211 | 0.1056 |
| Revised | 0.1299 | 0.1457 |
| Sum above initial insulin | 2.7900 | 2.6824 |
| Sum of meal-attributed increases above one background trajectory | 0.9688 | 0.8743 |
| Nonnegative weights fitted to both curves | 0.1195 | 0.1081 |
| One weight fitted to the original curve | 0.1174 | 0.1076 |

Weights were estimated separately on each fold's eight fitting events. Across the eight fold/hypothesis fits, the two excursion vectors had cosines of 0.951 to 0.9998 and four fits assigned a zero weight to one curve. The curves share enough information that the weights give little evidence for distinct physiological mechanisms.

We then tested a sustained glucose contribution inside a five-state model. Let B be glucose-dependent basal stimulation, H the original stimulated drive, J the existing nonnegative meal term and K a positive coefficient times the excess of simulated glucose over its initial value. J and K reuse their corresponding gains in H. The original drive, the previous meal revision, a glucose revision, the two together, and completely simultaneous stimulation were all specified before the comparison. Their production targets were `max(B,H)`, `max(B+J,H)`, `max(B+K,H)`, `max(B+J+K,H)`, and `max(B,H)+J`. In the last equation the entire original drive remains available while J acts. All 40 fits used the same first-window phase loss, previous trajectory and timing losses, a paired starting vector within each delay family, and an allowance of 1,200 residual evaluations. Thirty-nine fits reported numerical convergence. The fitting fold with zero insulin administration retained its inherited infusion gain. Formal selection also required the correct insulin changes at the four quarter points of the first response and the correct first-window peak size and time. Fourfold finer integration preserved all recorded feature verdicts on 160 omitted forecasts.

The delayed-secretion model with both terms predicted the single 30 g insulin increase of 70.6 pmol/L at minute 109 against 70.6 at minute 111 observed. Insulin increases at 30, 60, 90 and 120 minutes were 49.7, 56.4, 67.7 and 69.4, against 48.0, 54.7, 66.1 and 69.8 observed. Turning off J at the fitted parameters gave the same rise. Turning off K reduced it to zero. For the separately omitted 30 g + 60 g schedule it predicted the first rise as 69.0 at minute 104 and missed the later peak at minute 151. The two schedules share their first 120 minutes and were forecast using different fold fits. The absorption model with both terms also matched the single meal's rise (73.2) and peak time (116). There J contributed 26.0 pmol/L at minute 30 and less than 0.1 at minute 120. These fitted explanations show complementary early and late contributions can work, while the single meal is insufficient to establish that both are required.

Across ten omitted meal-only events the absorption model using K without basal J lowered mean three-target NMSE from 0.08393 to 0.06720 relative to its matched original. First rises within tolerance increased from five to seven, and joint timing from one to four. The secretion model with both terms matched four full first-window profiles versus zero for its control, while reproducing only one of ten whole-meal glucose/insulin peak pairs and their lag within tolerance. On the single 30 g meal it put the glucose peak at 105 minutes against 81 observed, giving a four-minute insulin lag against 30 observed. On the 45 g + 45 g schedule it produced one insulin peak at 109 minutes against measured peaks at 89 and 131. No model met all selection criteria in any fold. On both delay hypotheses, allowing the original drive and J to operate simultaneously gave higher ten-meal insulin NMSE than the respective original.

A fixed-coefficient diagnostic showed why the glucose threshold matters outside meals. On an omitted no-meal event, plasma glucose recovered from 155.3 toward its fasting level of 172.6 mg/kg. Using the higher of initial and shared fasting glucose as K's activation threshold reduced the delayed-absorption model's final-hour insulin RMSE from 25.58 to 0.59 pmol/L on that event. Across all five omitted fasting schedules pooled RMSE fell from 11.46 to 0.73, and ten-meal three-target NMSE remained 0.0672. The delayed-secretion model with both terms still underestimated fasting glucose and insulin on two omitted events. This diagnostic used the existing coefficients after reviewing the matched fits and did not alter any selection decision. The evidence motivates protecting the simulated glucose trajectory and its fasting level while testing the relative glucose/insulin peak timing. All results use previously studied public training rotations. [Curves, equation comparisons and per-schedule results](../output/t2-sustained-glucose-drive-v1/REPORT.html)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.audit_t2_superposed_insulin
.venv/bin/python -m scripts.run_t2_sustained_glucose_drive --workers 4
.venv/bin/python -m scripts.check_t2_sustained_glucose_drive
.venv/bin/python -m scripts.check_t2_fasting_glucose_anchor
.venv/bin/python -m scripts.report_t2_sustained_glucose_drive
```

### Relative peak timing and the insulin response to a second meal

The previous selection forecasts identified two different errors. On a 30 g meal the glucose peak was late, even when the insulin peak occurred close to the measured time. On a 45 g + 45 g meal the model merged two measured insulin peaks. We continued the five-state meal-plus-glucose models from their own coefficients in each fold. Each delay hypothesis received four matched fits: continuation with the original objective, additional glucose/insulin peak and fasting residuals, the same residuals with stimulation above the greater of initial and fasting glucose, and a change to which signal passes through the existing delay. In the revised absorption model, glucose receives the earlier meal signal while insulin receives delayed meal appearance. In the revised secretion model the meal signal can act immediately and the rise in simulated glucose passes through the secretion delay. Each model still has 18 coefficients. The added fitting residuals compare observed peaks with their ten-minute shoulders and intervening minima and track glucose and insulin over the final hour of fasting. These measurements come from the eight fitting events in each fold.

**Acceptance in this experiment.** We register a decision for each fitted model on four separate selection events, before evaluating the four omitted events. All folds rotate the 16 previously studied public training events. The thresholds below are development criteria.

| Check | Required for acceptance |
| --- | --- |
| Whole trajectories | Mean event NMSE on the four selection events for each of glucose, insulin and disposal must be at most 1.10 times that target's NMSE for the archived four-state reference fitted on the same fold. |
| Postmeal timing | When both measured dominant peaks are unique and interior, predicted peaks must also be unique and interior. Glucose peak time, insulin peak time and their signed time difference must each be within 10 min. At least one meal must supply this comparison. |
| Insulin peaks, rise and recovery | On every meal, dominant peak time within 10 min, peak rise within the larger of 5 pmol/L and 10% of observed rise, final insulin level and final-hour change each within 5 pmol/L. Match the number of peaks of prominence at least 10 pmol/L and their ordered times within 10 min. |
| First meal response | End the window at the next meal, 120 min, or the last observation, whichever comes first. Match insulin rise above onset at each quarter of the window and the maximum rise within the larger of 5 pmol/L and 10% of the measured first-window rise. The first-window maximum must occur within 10 min of the measured time. |
| Fasting | On every selection event with neither food nor infused insulin, final-hour insulin RMSE must be at most 5 pmol/L. A fold without such an event leaves fasting unassessed and cannot establish full acceptance. |

The revised secretion pathway predicted the 30 g meal's glucose and insulin peaks at minutes 77 and 106, compared with 81 and 111 observed. Its 29-minute lag passed. Insulin rose by 79.0 pmol/L against 70.6 observed, outside the 7.1 pmol/L first-rise tolerance. On the 30 g + 60 g meal both observed insulin peaks (151 and 205 min) had counterparts at 151 and 203. The equation also produced a peak at minute 24 and made the later peak dominant. On 45 g + 45 g it predicted one peak at 120 min against 89 and 131 observed.

| Ten omitted meal-only schedules | Original secretion model, continued | Revised secretion pathway |
| --- | ---: | ---: |
| Glucose peak, insulin peak and lag all within 10 min | 1/10 | 6/10 |
| Glucose peak alone within 10 min | 8/10 | 10/10 |
| Complete first-window insulin response | 4/10 | 3/10 |
| Complete prominent peak list on split schedules | 1/3 | 1/3 |
| Final-hour insulin change within 5 pmol/L | 3/10 | 0/10 |
| Mean three-target NMSE | 0.0804 | 0.1688 |

All 32 model/fold comparisons were evaluated; 31 converged and one reached its 1,200-evaluation ceiling. No fit passed all selection criteria. A fourfold finer solver preserved all 32 retention decisions and all meal-only event verdicts. Three individual first-quarter checks changed across selection and omitted forecasts, all on the meal with administered insulin.

A separate fixed-coefficient diagnostic supplied measured glucose to each fitted insulin equation on the 30 g single meal and both split schedules. On the omitted 45 g + 45 g schedule all four tested models still produced only one insulin peak. On 30 g + 60 g the revised secretion equation with measured glucose produced only the later peak, at 202 minutes. These replays locate a remaining discrepancy in the fitted insulin response even with the true glucose trajectory supplied. They do not establish whether other coefficients in the same equation could recover the split peaks. A useful next comparison is to fit that equation conditionally on measured glucose using fitting events, test it on separate selection events, and then restore simulated glucose for forecasting. A persistent conditional discrepancy would motivate testing whether the size of the fast meal response depends on the glucose level when the meal arrives. [Paired trajectories, equation variants and decisions](../output/t2-meal-peak-revision-v1/REPORT.html)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_t2_meal_peak_revision --workers 4
.venv/bin/python -m scripts.check_t2_meal_peak_revision
.venv/bin/python -m scripts.check_t2_peak_revision_glucose_input
.venv/bin/python -m scripts.report_t2_meal_peak_revision
```

### Can the same insulin equation reproduce both split-meal peaks?

We separated the question of optimizer convergence from the choice of objective. The compact-model peak experiment used bounded SciPy least squares from a single starting vector per model and fold. It minimized a weighted combination of all three targets' trajectory errors with meal-response, timing and fasting residuals. The complete numerical qualification workflow used by Orion for other submitted models was a separate implementation. The fourfold grid replay, sign constraints and acceptance checks each test a different property. The omission of a peak can trigger rejection even when the fit satisfies the solver's local stopping criterion.

**Repeating the original problem.** For each of four routed-secretion folds we restarted the exact joint fit at its saved vector and at half and twice both insulin time constants (within their registered bounds). All 12 starts had the original allowance of 1,200 residual evaluations. A separate replay at the unchanged vector reproduced its stored objective. In fold 3 the doubled-time start reduced loss from 0.199790 to 0.187893, a 5.95% improvement; continuation and the halved-time start returned 0.199790. The best reductions in folds 0, 1 and 2 were at most 0.014%. All 12 fits reported convergence. Choosing on fitting loss changed mean three-target NMSE on ten omitted meal-only schedules from 0.16878 to 0.16241. The two difficult omitted peak lists still failed. This experiment isolates numerical improvement under the original problem.

**Changing the question.** We then froze glucose dynamics, meal appearance, downstream action and disposal. We refitted the two insulin time constants and five insulin gains/offsets, fixing the infusion gain if all eight fitting events had zero infusion. We compared using interpolated measured glucose and using the original simulated glucose as the input to the insulin equation. Both arms used the same insulin trajectory and feature loss, three starting vectors and 1,200 residual evaluations per start. The fit retained the lowest fitting loss including the archived incumbent. Across 24 fits SciPy reported convergence in every case and used 4,034 residual evaluations. Conditional use of recorded glucose throughout a trajectory is a diagnostic; all actual forecasts compute their own glucose. Every fold retained the original eight fitting, four selection and four omitted public training trajectories.

| Coefficients used for autonomous forecasts | Insulin NMSE, ten omitted meal-only events | Mean three-target NMSE | Both prominent peaks within 10 min on the two difficult omitted splits |
| --- | ---: | ---: | ---: |
| Original routed secretion coefficients | 0.26212 | 0.16878 | 0/2 |
| Insulin-only fit, simulated glucose | 0.13681 | 0.10486 | 0/2 |
| Insulin-only fit, measured glucose | 0.15722 | 0.11641 | 1/2 |

For the omitted 30 g + 60 g schedule, the measured-glucose refit produced peaks at 139 and 204 minutes with recorded glucose and 143 and 204 with autonomous glucose, against 151 and 205 observed. The omitted 45 g + 45 g schedule still had one peak at 129 or 130 minutes against 89 and 131 observed. The fits for the two omitted schedules used different folds. A separate audit of all twelve measured-glucose refit vectors found one autonomous vector matching both lists simultaneously, but one event was used in fitting and one in selection; it also reversed which peak was dominant on both events. None of the eight fold/source winners passed full autonomous selection. The study reused development schedules throughout.

**Direct test of what the equation can express.** We also deliberately fitted the two split schedules *together*, using their measured glucose and the fold 0 training inputs. With selected time constants and a fixed background insulin drive, the sampled insulin trajectory is affine in the meal and excess-glucose gains. This lets us search bounded gains with linear programming, imposing peak-to-shoulder and peak-to-valley inequalities and verifying the actual local maxima against the original simulator. Of 7,560 attempted profiles, 200 returned the correct count and timing on both schedules; different profiles can return the same coefficients. This is an in-sample existence test. The illustrative vector produced peaks at 82 and 127 minutes on 45 g + 45 g, and 145 and 204 minutes on 30 g + 60 g. Its insulin RMSE was 69.3 and 42.3 pmol/L, respectively. The profile with the smallest normalized worst curve error had RMSEs of 18.1 and 12.7 but lost the required peak pattern. These comparisons show why scoring an entire trajectory and imposing peak constraints can lead to substantially different coefficients.

A subsequent bounded search adjusted four insulin coefficients around the timing solution, holding its time constants fixed. A single vector with a positive stimulated-glucose gain of 0.165 met the ordered peak count, timing (10 min) and individual height tolerances on **both** fitting schedules. We measured heights at each predicted maximum, allowing the greater of 5 pmol/L and 10% of the observed overall insulin rise on that event. This individual-height check is an additional diagnostic. Both the original grid and a fourfold finer integration gave the same times.

| Schedule used for this search | Observed peak times (min) | Model peak times (min) | Observed peak levels (pmol/L) | Model peak levels (pmol/L) | Final insulin error (pmol/L) |
| --- | --- | --- | --- | --- | ---: |
| 45 g + 45 g | 89, 131 | 84, 121 | 306.5, 295.5 | 278.6, 270.9 | +53.1 |
| 30 g + 60 g | 151, 205 | 147, 196 | 231.8, 224.0 | 230.0, 231.5 | +46.6 |

Insulin RMSE remained 37.3 and 27.4 pmol/L. The early response profile failed on both, and the second schedule's later peak was slightly higher than its first, reversing the observed ordering. Another shared vector, with a stimulated-glucose gain of 0.15, also met both peak-count, time and height checks. Its peaks occurred at 83 and 121 minutes and at 147 and 196 minutes. It correctly made the earlier peak dominant on both schedules, with glucose-to-insulin lags of −18 and −25 minutes versus −12 and −21 observed. Its final insulin levels were still too high by 60.8 and 52.8 pmol/L. The pair of admissible vectors resolves the narrow question about attainable peaks. The broader question is whether the same vector can satisfy peak and recovery requirements across the fitting events and then forecast separate schedules. A test of that question can explicitly constrain the peaks and terminal insulin level while minimizing whole-curve error. A bounded failure would still leave global feasibility open.

[Plots, per-fold objectives and peak lists](../output/t2-conditional-insulin-fit-v1/REPORT.html)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_t2_conditional_insulin_fit
.venv/bin/python -m scripts.check_t2_original_fit_restarts
.venv/bin/python -m scripts.check_t2_conditional_peak_restarts
.venv/bin/python -m scripts.check_t2_split_peak_capacity
.venv/bin/python -m scripts.refine_t2_split_peak_capacity
.venv/bin/python -m scripts.report_t2_conditional_insulin_fit
```

### Can the same coefficients reproduce both peaks and subsequent recovery?

We kept the five-state meal-plus-glucose ODE and its parameter bounds. Recovery has two separate measurements in pmol/L. One is the final insulin concentration. The other is the change between 60 minutes before the end and the end. A forecast can finish at the right level after returning too early or too late. The tolerance for each error is 5 pmol/L.

**Forecast experiment.** We repeated the four public-training folds (eight fitting, four selection and four omitted schedules apiece). For each source of glucose we started both arms from the same archived insulin fit and the same two alternative starts. Both could adjust the two insulin time constants and the insulin gains and offset. The infusion gain stayed fixed in folds without an administered infusion during fitting. The control continued the previous trajectory and feature objective. The targeted arm added residuals for recovery, rise, and differences between peaks and their neighboring troughs or shoulders. It preferred fitting iterates with fewer meals failing the peak-list, rise or recovery checks. Both arms had up to 1,200 residual evaluations per start. All 48 fits converged, using 8,992 evaluations altogether. The model used neither test nor official validation outcomes for this experiment.

| Autonomous forecast using the simulated-glucose fits | Continued control | Targeted fit |
| --- | ---: | ---: |
| Both recovery checks on fitting meal-only schedules (20 fold-event appearances) | 1/20 | 10/20 |
| Joint peak and recovery check on the same fitting appearances | 0/20 | 6/20 |
| Joint check on selection meal-only schedules | 0/10 | 0/10 |
| Both recovery checks on omitted meal-only schedules | 3/10 | 3/10 |
| Complete prominent-peak timing list on those omitted schedules | 5/10 | 0/10 |
| Joint check on those omitted schedules | 0/10 | 0/10 |
| Mean omitted insulin NMSE | 0.13681 | 0.23045 |
| Mean omitted three-target NMSE | 0.10486 | 0.16987 |

The joint check requires the prominent peak count and ordered times, individual peak levels, timing of the dominant glucose and insulin peaks and their lag, the final insulin level, and the final-hour change. It is assessed for meals with observable dominant peaks. The existing full selection criteria also cover disposal, first-meal response and fasting. None of the four targeted simulated-glucose fits passed the full selection criteria. Fitting instead with measured glucose and restoring simulated glucose for forecasts gave omitted meal-only insulin NMSE of 0.15722 for the control and 0.19212 for the targeted fit. Finer integration preserved all selection decisions and all omitted peak and recovery verdicts. Each meal was omitted once. The 20 fitting appearances include repeated schedules across folds. These are development comparisons on previously studied training data.

**What the equation can express with measured glucose.** We deliberately used both split-meal schedules as fitting evidence for a separate existence test. For a fixed insulin time constant, secretion delay and basal background, insulin is affine in the meal and excess-glucose gains. We therefore imposed the two final levels and final-hour changes as four simultaneous linear constraints with tolerance bands. Of 1,541 profiles of the remaining coefficients, 173 admitted gains satisfying all four. We checked actual extrema after bounded optimization and replayed the vectors at fourfold finer integration. The profile count concerns the sampled backgrounds. It does not establish feasibility or infeasibility over the continuous parameter space.

One shared vector gave the following results with measured glucose. An early extra peak is included in each forecast list. For a local peak between two valleys, prominence measures its height above the higher of its two bases; the event scorer counts local peaks with a prominence of at least 10 pmol/L.

| Schedule used for this search | Measured insulin peaks (min) | Modeled peaks (min) | Extra peak prominence (pmol/L) | Final level error (pmol/L) | Final-hour change error (pmol/L) |
| --- | --- | --- | ---: | ---: | ---: |
| 45 g + 45 g | 89, 131 | **24**, 88, 123 | 11.8 | +2.3 | +4.3 |
| 30 g + 60 g | 151, 205 | **24**, 151, 198 | 24.5 | −2.8 | −4.6 |

Both expected peaks matched their respective time and individual height tolerances and the dominant glucose–insulin timing criterion on both schedules. On 30 + 60 g the modeled first main peak exceeded the second by only 0.014 pmol/L on the finer grid, versus 7.74 measured. The extra peak at minute 24 failed the peak-count criterion. This narrows the earlier discrepancy from terminal errors of approximately 53–61 pmol/L to a specific distortion of the early insulin response. The vector was tuned using the two events in this table and measured glucose throughout. Its scores cannot be substituted for the autonomous forecasts in the preceding table.

The coefficients reveal why that early peak appears. From minute 24 to the next trough at minute 61 on 45 + 45 g, the meal contribution fell 39.2 pmol/L, the glucose contribution rose 27.4, and background changed by less than 0.001. Insulin fell 11.8 while measured insulin rose 29.4. From minute 24 to minute 121 on 30 + 60 g, the corresponding changes were −42.4 and +17.9. Insulin fell 24.5 while measured insulin rose 31.8. These components sum to the original simulated trajectory. This identifies an issue with the balance between the fast meal drive and the delayed glucose drive in this fitted example.

Across the 48 fold-specific stored restart vectors, none passed the joint check on either difficult split, with either measured or simulated glucose. For each split, 24 of those fits used it during fitting, 12 had it in selection, and 12 omitted it. Choosing a different stored restart would still have left at least one discrepancy.

[Measured and simulated trajectories, coefficients and scores](../output/t2-peak-recovery-fit-v1/REPORT.html)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_t2_peak_recovery_fit --workers 4
.venv/bin/python -m scripts.check_t2_peak_recovery_capacity
.venv/bin/python -m scripts.check_t2_peak_recovery_grid
.venv/bin/python -m scripts.report_t2_peak_recovery_fit
```

### Who decides which equation to revise?

We registered one nested edit to a nonnegative linear contribution,

\[
a x \quad\longrightarrow\quad \frac{a x}{1+b x},\qquad 0\leq b\leq 16.
\]

The scientific hypothesis and the operator library came from the investigators. The algorithm decided whether to try an edit, which term to edit, and whether to advance the resulting fit. This experiment supplied two eligible terms in the five-state model: the meal-appearance term and the positive excess-glucose term before its secretion delay. Each alternative added one shared coefficient and retained the original ODE at \(b=0\). The T2 adapter supplies these terms and integrates the equation. The nomination rule itself takes named candidate edits and their event errors and has no glucose, insulin, meal or benchmark identifiers.

| Step | Evidence available | Reproducible decision |
| --- | --- | --- |
| Nominate | Eight fitting events and the frozen parent | For each term and each fitting event, choose a gain and curvature on the other seven, then compare insulin MSE on the excluded event against profiling the linear gain alone. Permit an edit if it improves a majority of informative events (at least two), its mean paired gain exceeds one descriptive standard error, and overall MSE improves on the frozen parent. Rank surviving edits by mean event MSE; register ties and retain linear when none survive. |
| Fit | Same eight events | Fit the nominated response with the previous trajectory and feature objective. Run both possible edits and the linear control for the matched experiment. Each receives the same three starts and 1,200 residual-evaluation ceiling per start. |
| Select | Four separate selection events | Compare the nominated fit against the linear control. Require reduced mean insulin NMSE, preservation of the joint peak-and-recovery event count and any full qualification, and no increase in mean three-target NMSE. Retain linear if any condition fails. Report full acceptance separately. |
| Assess | Four omitted events per fold | Lock decisions across all folds first. Forecast glucose, insulin and disposal from the supplied inputs, auxiliaries and available initials. Each of the 16 public training events is omitted in one fold. |

The gain/curvature comparisons condition on a parent previously fitted to all eight fitting events. The standard-error rule describes the spread across fitting schedules; it supplies no calibrated guarantee. The four selection and four omitted schedules in each fold played no part in its nomination or numerical fitting. All 16 development trajectories have been studied in earlier experiments. Official validation and test data stayed closed for this study.

| Autonomous forecasts on ten omitted meal-only schedules | Mean insulin NMSE | Mean three-target NMSE | Correct prominent peak lists | Both recovery checks | Joint peak and recovery |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear | 0.13681 | 0.10486 | 5/10 | 3/10 | 0/10 |
| Always saturate meal response | 0.16182 | 0.11960 | 5/10 | 3/10 | 0/10 |
| Always saturate glucose response | 0.15907 | 0.12799 | 7/10 | 0/10 | 0/10 |
| Automatic nomination and selection | 0.13681 | 0.10486 | 5/10 | 3/10 | 0/10 |

Three folds retained linear at nomination. In the fourth (fold 1), both edits improved on their respective gain-only comparisons on four of five informative fitting events. The rule gave the one fit slot to the meal term (mean profiled insulin MSE 2,059 versus 2,174 for glucose). Its fitted curvature returned to approximately zero and selection insulin NMSE stayed at 0.386. The automatic policy retained linear. The matched glucose edit, evaluated as a separate comparison, reached selection insulin NMSE 0.294 and three-target NMSE 0.170 versus 0.215 for linear. It still missed joint peak and recovery. This example motivates giving more than one supported edit a fitting slot when the budget permits. All 36 matched fits converged. Fourfold refinement of integration preserved all automatic selection decisions and omitted feature verdicts.

**Why the nominated curvature disappeared.** An additional diagnostic took the best trajectory-MSE profile on all eight fold-1 fitting events as a positive-curvature starting point. At the same meal gain, curvature 0.25 reduced fitting insulin MSE from 2,071 to 2,046 relative to its linear profile. It raised the full trajectory-plus-feature objective from 0.737 to 0.890; the original archived vector achieved 0.646. On four selection events the two profiled vectors achieved insulin NMSE of 0.324 (linear) and 0.305 (saturated), and neither passed the joint peak-and-recovery criterion on any event. A full continuation from the curved start again retained the linear incumbent at 0.646. This exposes a difference between the nomination score and the fitting objective, even when the suggested curvature is used to initialize the fit. The diagnostic used fitting and selection events only and did not alter the locked choices.

**Two-schedule capacity.** Separately, we fitted both known split-meal trajectories together with their recorded glucose throughout. Each of the two forms received 60,000 two-event evaluations across three seeds and two search objectives. Neither form yielded a coefficient vector satisfying the entire peak and recovery criterion. The best fits protecting the two expected peaks reduced the worst extra prominence from 24.50 to 15.25 pmol/L in both arms. Both still produced an extra peak at minute 16, above the 10 pmol/L prominence cutoff. The saturating fit's curvature was approximately \(10^{-10}\). This bounded calculation gives evidence against spending more on this particular edit. It leaves global feasibility open.

**Synthetic controls.** With independent input variation, fixed filter dynamics, additive output noise and a known in-library change, the same nomination rule chose the correct saturating term in 23 of 24 generated cases and abstained in one. It retained the linear equation in all 12 linear cases. With identical driver histories, it reported both terms tied in ten cases and abstained twice. These small controls test the rule's ability to distinguish named edits in this setting; their success rate does not estimate T2 performance.

[Report, paired trajectories and experiment receipts](../output/t2-saturating-meal-v1/REPORT.html)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_t2_saturating_meal --workers 4
.venv/bin/python -m scripts.check_t2_saturating_meal_capacity
.venv/bin/python -m scripts.check_equation_shape_nomination
.venv/bin/python -m scripts.check_t2_saturation_profile_start
.venv/bin/python -m scripts.report_t2_saturating_meal
```

## Generating an equation extension when peak discrepancies persist

The controller profiled saturation of each of the two insulin drives, then generated both directional interactions in every fold. Each of the 16 profiles was screened using the fold's eight fitting events. Zero passed the preliminary screen. All four selections retained the original model. On ten omitted meal-only schedules its prominent peak timing passed in five cases and both recovery checks passed in three. Zero schedules passed the combined peak, height, lag and recovery criteria. Mean three-target NMSE was 0.10486. These schedules belong to the public training data.

The independent two-meal capacity experiment supplies a useful distinction. With recorded glucose and jointly fitted coefficients, **two five-state equations met the five specified peak, lag and recovery checks on both schedules**. Saturating the glucose drive reduced the largest extra insulin peak's prominence from 15.25 to 2.97 pmol/L. Letting glucose amplify the meal drive reduced it to 2.86 pmol/L. Both remained below the 10 pmol/L criterion on a fourfold-finer integration grid. Both equations still rose early and missed the separate first-meal profile criterion on both events. Those two trajectories support keeping both hypotheses. The experiment used recorded future glucose throughout and fitted the two schedules directly. Autonomous forecasts across other schedules are a separate requirement.

A subsequent audit fitted all 16 screened-out alternatives with the same per-fit allowance. Two interactions beat both the frozen parent and the refitted linear control on their four respective selection events while preserving all measured guards. Both findings survived fourfold integration refinement. The mean three-target selection NMSE changed from 0.2150 to 0.2000 on fold 1 and from 0.01103 to 0.00972 on fold 2. The original choices stayed locked, and the audit scored zero omitted events. A cheap negative profile can therefore miss a useful full refit. This evidence motivates reserving exploratory fits even when a finite profile is inconclusive.

[Revision algorithm, assumptions and reproduction commands](PHASE_C_WITNESS_DRIVEN_REVISION.md) · [Report and plots](../output/t2-witness-revision-v1/REPORT.html)
