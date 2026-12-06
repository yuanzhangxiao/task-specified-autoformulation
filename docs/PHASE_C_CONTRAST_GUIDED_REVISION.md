# Choosing the next equation edit from a mismatch across training interventions

The algorithm found an edit that improved jacket cooling and the combined feed–jacket intervention while preserving the scalar feed-only forecast. Two separate jacket-warming events became less accurate. We would keep the scalar for forecasting and retain the revision as a hypothesis about cooling. All sixteen events in this experiment belong to the public training set. [Forecasts, equations and individual errors](../output/contrast-guided-revision-20261206/cstr-hard/REPORT.html)

## What the curves establish

The earlier jointly refitted memory equation cut mean fitting NMSE from 0.03228 to 0.01636. Its improvement on jacket-cooling event 010 alone more than accounts for that reduction. The other seven fitting events together favored the scalar (0.01177 against 0.01644), and the memory equation had higher error on all eight separate events. That is evidence of overfitting across interventions. The observation concerns that fitted equation. Other realizations of memory remain plausible. [Earlier event audit](PHASE_C_SCALAR_INTERVENTION_CORRECTION.md)

## From a discrepancy to a sequence of revisions

The inputs are a fitted scalar and its predicted training trajectories, a starting correction, an input response to preserve, and signed differences across events derived in earlier stages from fitting observations. Write one such restriction at time \(t\) as \(\sum_j w_j\hat y_j(t)\ge m\), incorporating the desired direction into the weights. The method uses the following decisions.

1. **Which event needs another path?** For each event, determine whether the starting correction can act *before* the discrepancy, accounting for input interpolation and persistence of memory. When only one member can change, substitution of the frozen forecasts gives a bound on that member's prediction. If the bound excludes its observation, temporarily set that prediction to its observation. The remaining deficit is \(d=m-\sum_j w_j\hat y_j\), including numerical tolerance. If only another member \(k\) moves, it must satisfy \(w_k\Delta_k\ge d\). Compare this required shift with the signed difference between its observation and forecast.
2. **Which mathematical terms can reach those events?** Enumerate centered input levels, squares and pairwise products over the declared inputs. A proposed expansion must vanish throughout isolated changes of the protected input from the reference preparation. At each conflicting sample, sum the available changes toward the observations over the events the term can reach. Also check that the added forcing supplies an independent input column on the fitting events. Advance up to two one-term expansions, preferring fewer factors, then more active fitting events, then a deterministic name ordering. Independently varying the reachable samples is an optimistic screen. It does not establish that a single ODE with shared coefficients will realize those changes.
3. **Can shared gains realize the edit?** Freeze the scalar \(f\). For all selected terms \(P_l\), fit \(\dot y=f(y,u)+\sum_l a_lP_l(u)+z\) and \(\dot z=-\lambda z+\sum_l b_lP_l(u)\), with \(z(0)=0\). Each term has its own immediate and delayed gains and shares the memory decay. At fixed decay, constrain the forecasts by the original signed differences, quiet behavior, temperature ranges, endpoints and turns. Replay each feasible fit and apply the original fitting admission checks.
4. **Fit another family or stop?** Reserve the union of the proposed expansions only when its forcing adds an independent column. Divide the budget among the prospective families before fitting. Fit the smaller expansions first. If any qualify on fitting events, stop expanding. Otherwise try the union if it exists. Freeze the fitting results, apply the inherited selection rule on separate training events and report forecast error as well as feature recovery.

For this experiment an earlier fitting-only search supplied the mixed starting term and the protected feed-temperature response. The rule for adding an input term is automatic. Its vocabulary, budget and two-alternative limit were specified in advance. The screen seeks an intervention that can move toward its observation. It does not exhaust all possible repairs, including those that intentionally trade errors between events.

## CSTR-hard result

At time 25.7, the measured combined event was 362.025 K. A mixed-only correction satisfying the required contrast would force at least 364.209 K. With the combined event temporarily held at its measurement, jacket event 010 alone could resolve the discrepancy by moving at least 3.120 K downward from the scalar forecast. Its measured value was 4.246 K lower. At time 27.0 the same event could supply the required 0.035 K upward shift. These are diagnostics at two samples. Fitting allows both events to move.

The algorithm chose the mixed forcing \(P=(T_f-350)(T_{jf}-330)\) together with either the centered jacket temperature or its square. It tried 12 common decay rates per family. Four of 24 fits passed fitting admission, two per family. The resulting stop saved the twelve trials reserved for fitting both jacket terms together. At 25.7, the selected squared-jacket edit predicted 357.470 K on jacket cooling (scalar 360.349 K, observed 356.103 K) and 362.194 K on the combined run (scalar 364.040 K, observed 362.025 K). The remaining 0.169 K error on the combined run explains how jacket cooling could move by less than 3.120 K.

| Forecast | Eight fitting events | Four separate events A | Four separate events B |
| --- | ---: | ---: | ---: |
| Scalar | 0.03228 | **0.01731** | **0.00409** |
| Mixed + linear jacket, lowest fitting NMSE | 0.01326 | 0.07733 | 0.01162 |
| Mixed + squared jacket, selected by the shape rule | **0.00977** | 0.02153 | 0.00763 |

The squared-jacket correction improved every fitting event where it was active. Event 010 went from 0.17580 to 0.00896, oscillating jacket event 012 from 0.02011 to 0.01299, and combined event 014 from 0.00693 to 0.00089. Five other fitting forecasts were identical. On the separate events, the six unchanged forecasts include both feed-only schedules. Jacket warming on 009 went from 0.03594 to 0.05283 and on 011 from 0.00605 to 0.02018. A squared input gives the same forcing for opposite jacket perturbations of equal magnitude. Both warming forecasts show downward overshoot after the input turns off.

Both selection rotations returned the same fitted coefficients under the previously defined shape rule. It prioritizes recovering failed shape checks, preserving previously passing checks, and keeping both panel-mean NMSEs within 0.10. The edit recovered excursion size, late change and turn magnitude on 010, and excursion size on 014. Six fitting checks still failed, including turn timing. The two panels exchange roles for confirmation, so they provide eight distinct separate events. None independently tests the combined interaction.

**The fitting data contained a warning.** Event 012 drove the jacket both above and below 330 K. Grouping the same whole-trajectory forecasts by the current jacket input gives RMSE of **1.306 → 0.601 K** on the 118 cooler samples, but **0.412 → 0.767 K** on the 177 warmer samples. The remaining six samples were at the reference. These within-event observations are correlated, and memory carries between the two regimes. This retrospective check explains why an improved whole-event score could mask the problem even on fitting data.

A next fitting-only decision would track errors by intervention direction before promotion, and check transfer across fitting schedules where the coefficient can be estimated. A candidate that helps only cooling should retain that narrower interpretation. Leaving out 014 removes the only fitting excitation of the mixed term, so that fold cannot estimate its coefficient.

## Reproduce

Run from the checkout with the archived fitting receipts available.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
result=output/contrast-guided-revision-20261206/cstr-hard
packet=artifacts/phase-c-development-final-v2/public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_hard_reset_v1
args=(--root "$result" --public "$packet"
      --source output/witness-memory-paths-20261205/cstr-hard
      --reference output/scalar-intervention-correction-20261206/cstr-hard)
.venv/bin/python -m scripts.run_contrast_guided_revision "${args[@]}"
.venv/bin/python -m scripts.run_contrast_guided_revision "${args[@]}" --replay
.venv/bin/python -m scripts.report_contrast_guided_revision --root "$result" --public "$packet"
```
