# Can trajectory-guided revision reproduce the T2 insulin response?

Guided revision brought mean insulin peak timing error down from 24.5 to 21.0 minutes and final-hour change error from 25.3 to 6.8 pmol/L compared with restarting the parent. Across all 16 held-out event forecasts, mean whole-trajectory NMSE rose from 0.1632 to 0.4788. Prespecifying two alternative equations produced nearly identical results to guiding the choice by residuals. One combined meal and insulin infusion explains most of the aggregate difference. [Forecasts, plots and event-level errors](../output/t2-meal-revision-policy-20261129/REPORT.html)

## Comparison

The 16 public T2-easy training events were partitioned using their input schedules. Each fitting panel used eight events to estimate coefficients and nominate revisions. Four other events selected a model. The remaining four assessed that frozen model. Rotating these roles produced one held-out forecast per event and strategy. The four selections share two fitted panels. These are internal development forecasts on an extensively studied benchmark. Official validation and test were kept closed.

Every strategy got the same common first parent fit and two additional attempts per fitting panel. Every attempt had an allowance of 1,200 actual residual evaluations, including finite-difference calls. The optimizer minimized whole-event NMSE across glucose, insulin and disposal. The fitting code shared identical trials between strategies and charged the full request to each strategy using it. Six fit requests per strategy across the two panels used 2,112 actual evaluations for parent restarts, 3,273 for fixed alternatives and 4,012 for guided revision. [Registered settings](../configs/t2_meal_revision_policy_v1.json)

* **Restart parent** tried two further coefficient starts in the original family.
* **Fixed alternatives** tried one meal-delay equation and one glucose-dependent insulin-production equation.
* **Guided revision** measured the incumbent's fitting-event peak-time, peak-rise and late-change residuals. A predominantly early peak nominated a filtered meal input, with a second filter available for persistent timing error. A large amplitude error nominated saturation. A large late-change error nominated glucose-dependent production. Both panels tried saturation and glucose dependence. Neither nominated a delay within the two available revisions. Saturation can moderate the input response. The data decide the sign of the error in peak height and whether this form can improve it.

All three strategies selected among their three fits with one frozen score. It equally weights whole-model NMSE and squared normalized mean absolute errors in peak timing, peak rise and final-hour change. Timing is normalized by 60 minutes and concentrations by the fitting-panel insulin standard deviation. These weights define a research tradeoff. They do not specify an acceptable error in any endpoint. Target NMSE uses fitting-panel variances. The 11 meal events contribute to the three insulin measures and all 16 contribute to NMSE. On a multi-meal trajectory the peak is the earliest occurrence of the highest insulin concentration after the first onset. The rise is measured relative to the insulin value at that onset. The final level and final-hour change are reported separately. [Metric definitions](../scripts/t2_meal_forecast_metrics.py)

| Strategy | Qualified forecasts | Whole NMSE | Peak-time MAE (min) | Rise MAE (pmol/L) | Final-hour change MAE (pmol/L) | Final insulin MAE (pmol/L) |
|---|---:|---:|---:|---:|---:|---:|
| Restart parent | 16/16 | 0.16320 | 24.55 | 80.33 | 25.26 | 75.12 |
| Fixed alternatives | 16/16 | 0.47882 | 21.00 | 209.38 | 6.77 | 32.35 |
| Guided revision | 16/16 | 0.47876 | 21.00 | 209.42 | 6.77 | 32.31 |

The figures evaluate four split-specific selections within each strategy. The rotations share fitted candidates. Fixed and guided revision selected the same glucose-dependent family on three of four splits. On the fourth, fixed selected the parent and guided selected a saturation model with similar forecasts. This comparison found no meaningful advantage from adaptively nominating revisions over the two prespecified alternatives. [Frozen selections](../output/t2-meal-revision-policy-20261129/choices.json)

## What the equations changed

This comparison uses a new bounded T2 equation grammar informed by the earlier meal-memory experiments. It fits all parameters from scratch. Let $r$ be scaled meal rate, $u$ scaled infused insulin, and $X_c$ a quantity centered and scaled on the fitting events. With $[q]_+=\max(q,0)$, the insulin equation can be written in concentration units as

$$
\tau_I\dot I=[b+c_E\,EGP_c+c_m S+c_u u+c_g G_{p,c}]_+-I.
$$

The parent uses $S=r$ and $c_g=0$. A delay uses $S=M$ with $\tau_m\dot M=r-M$. Two delays filter $M$ through one more state with the same timescale. Saturation uses $S=r/(1+r/K)$. Glucose-dependent production leaves the direct meal input and adds $c_gG_{p,c}$ using the model's own plasma glucose. The report's coefficients absorb the fitting scales in the executable equations. The executable endpoint stores the normalized coefficients and scaling constants separately.

All candidates share a meal-to-glucose pathway and a delayed insulin-to-disposal pathway with $U=U_{ii}+[D]_+$. The generated glucose equation uses filtered meal, prescribed tissue glucose and prescribed EGP. It has no direct disposal feedback term. The plasma glucose and insulin initial values are observed. Meal memory starts at zero and insulin action starts at standardized initial insulin. The nonnegative production functions are part of the model. Forecasts use only the public forcings, prescribed auxiliaries and allowed initial observations. [Complete equations, bounds and numerical implementation](../scripts/t2_meal_revision_fits.py)

## What prevented an accurate model?

* **The intervention most in need of an independent check occurred once.** Training event 015 is the only event with administered insulin. Its fitting panel had zero infusion in every row, so every legal $c_u$ gives exactly the same eight fitting trajectories. The selected glucose-dependent fit acquired a normalized infusion gain of 54.85 within its allowed range of 0–60. Its held-out peak was 2,139 pmol/L at minute 44 against 298 at minute 101. Changing only this gain from 0 to 60 produced peaks from 333 to 2,317 pmol/L and changed none of the fitting predictions. This is conditional on the other fitted coefficients. No gain was chosen from these held-out observations. [Infusion-gain audit](../output/t2-meal-revision-policy-20261129/infusion-gain-audit.json)
* **The primary result includes that event.** On the other 15 events, a descriptive breakdown gave mean NMSE of 0.0620 for guided revision versus 0.1663 for parent restarts. Mean peak-rise error on the ten other meal events was 46.2 versus 81.7 pmol/L. The fixed alternatives again tracked guided revision. These numbers describe the zero-infusion schedules in this dataset. They leave uncertainty about generalization to a new administered-insulin schedule.
* **Timing, rise and recovery are different goals.** After the held-out 150 g meal the revised fit predicted the peak at minute 72 against 95 observed, with a rise of 463 versus 558 pmol/L. In the final hour its concentration changed by +6.66 versus +0.91 pmol/L, yet it still finished at 68.89 versus 22.62 pmol/L. A small late-change error alone would have missed the level error. On eight of the 16 events the guided models finished below 1 pmol/L even though observed final insulin ranged from 21.79 to 25.71 pmol/L. These included all five no-meal events. Nonnegativity permits an implausibly low equilibrium.

For a prospective success criterion, specify tolerances for peak timing, peak rise, late level or change, and general forecast error, then count a success only when **one frozen model meets them together**. The rule under which an equation family is nominated, the fit limit and qualification rule can all be included in the [multiple-family accuracy guarantee](PHASE_C_MULTIFAMILY_GUARANTEE.md). The 16 overlapping-fold forecasts here do not supply that guarantee.

## One frozen T2 model

The revision strategy selected glucose-dependent production in three of the four training selections. A separate export took the plurality family, used start 0 and fitted it once to all 16 training events. The fit used 486 of 1,200 residual evaluations, with overall training NMSE 0.02961. All eleven meal trajectories together gave training mean absolute errors of 20.27 minutes in timing, 28.98 pmol/L in rise and 7.74 pmol/L in late change. These values measure reconstruction. The additional fit belongs to this prospective candidate only and is excluded from the strategy comparison. [Equations, initialization, parameter vector and prediction interface](../output/t2-meal-revision-policy-20261129/deployment/model.json)

The exported model's insulin production depends on generated plasma glucose and supplied EGP. The normalized coefficient on direct meal stimulation was approximately $3\times10^{-17}$. The main meal response therefore runs through the glucose equation. On all **five no-meal fitting events** the model predicts minute-300 insulin below 0.01 pmol/L while observations are 25.58–25.71 pmol/L. These fitting residuals already motivate testing a nonzero basal production/removal balance at low stimulation. The next revision can be generated and fitted from training evidence alone.

### Four official validation trajectories

After freezing the complete model and terminal evaluation rule, we projected the four official validation inputs, sealed all four forecasts and then compared them with the recorded targets. These development trajectories have appeared in earlier studies. All qualified and none included administered insulin. The official test set remained unopened. This evaluates one fixed model. The strategy comparison above uses internal training rotations.

| Event | Schedule | Peak timing error (min) | Peak-rise error (pmol/L) | Final insulin, predicted / observed (pmol/L) | Whole NMSE |
|---|---|---:|---:|---:|---:|
| val_000 | 75 g at 30 min | −15 | +53.15 | 0.06 / 22.31 | 0.02418 |
| val_001 | 105 g at 90 min | −16 | +33.31 | 33.88 / 39.80 | 0.03057 |
| val_002 | 105 g across two meals | +36 | +21.10 | 27.61 / 33.04 | 0.01960 |
| val_003 | No meal | — | — | <0.01 / 25.60 | 0.01858 |

Mean three-target NMSE was **0.02323** (glucose 0.01658, insulin 0.04754, disposal 0.00558). On the three meal events, mean absolute timing error was **22.33 min**, mean peak-rise error **35.85 pmol/L**, and mean final-hour change error **7.08 pmol/L**. Timing and rise are defined relative to meal onset. For example, on val_001 the model overpredicted the absolute peak by 7.72 pmol/L. It had already fallen almost to zero before the meal, so its predicted rise overshot the observed rise by 33.31 pmol/L. These separate measures capture errors hidden by the mean NMSE. [Frozen forecast curves and table](../output/t2-meal-revision-policy-20261129/REPORT.html) · [Official scores](../output/t2-meal-revision-policy-20261129/deployment-validation/summary.json)

## Reproduction

Run the commands from the project checkout. The worker seals each fitted endpoint and all four choices before assessment. Repeating a completed command checks the identities of its existing receipts.

~~~bash
.venv/bin/python -m scripts.run_t2_meal_revision_policy select
.venv/bin/python -m scripts.run_t2_meal_revision_policy assess
.venv/bin/python -m scripts.export_t2_meal_revision_candidate
.venv/bin/python -m scripts.validate_t2_meal_revision_candidate
.venv/bin/python -m scripts.audit_t2_meal_infusion_gain
.venv/bin/python -m scripts.report_t2_meal_revision_policy
.venv/bin/python -m scripts.check_multifamily_guarantee
~~~
