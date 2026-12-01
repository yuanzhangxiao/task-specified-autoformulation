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
