# When should a repeated error prevent a forecast?

December 17, 2026 · [Interactive results and forecasts](../output/forecast-acceptance-20261217/REPORT.html) · [Locked joint rehearsal](PHASE_C_JOINT_REHEARSAL.md) · [Orion's numerical audit](PHASE_C_MILESTONE_B.md)

## Decision

The strict rule discarded useful forecasts on CSTR-hard. The same models warrant a warning about small recovery peaks and large interventions. Keep separate decisions about whole-trajectory accuracy, accuracy of a requested feature and whether the evidence contradicts a specification. The original release decision is unchanged. This retrospective experiment used only training data.

An **event** is one complete trajectory under one input schedule. In each of the four CSTR folds, 12 events are available for construction, fitting, revision and selection. The other four are omitted from all those steps. The model receives the initial target value and permitted signals for each omitted schedule, then predicts the remaining 300 points without observing another target value. Each event is omitted once. A separate full fit uses all 16. The folds assess the procedure, since its selected equation and coefficients can differ across folds.

## Change one decision

1. Check the original run identity, inputs, splits, models and fitting records. Preserve every selection and reproduce its predictions exactly.
2. When no fit qualified, consider original parents only, after the original revision budget is spent. Require numerical agreement and a recurring feature error as the sole reason for review. Recheck the downstream fitting, specification and response requirements. Keep all other refusals.
3. Among eligible parents, minimize fitting NMSE, then parameter count, then identifier. Attach the warning and its measurements. Never restore a child that failed a revision safeguard.
4. Seal the choices and reference fits across tasks before scoring. Independently review mechanisms after selection. Never reselect using omitted responses.
5. Check for a full fit and complete forecast coverage. Keep the existing mean NMSE ceiling of 0.10 and compare average loss with persistence separately for each target, requiring a strict gain on at least one. The 0.10 ceiling is an experimental choice.

The same code ran on all five tasks. The decision rule names no specific input, target, time or intervention. No original fit or decision was overwritten.

### What counted as an error?

The [existing feature check](../src/autoformalism/research/fitting_features.py) examines the largest rise and drop from the initial reading, possibly at an endpoint. At the observed extremum, the absolute error must exceed both 20% of the excursion and a floor based on scale and roughness. A neighboring sample must corroborate it. A recurring fitting warning needs a miss in the same direction on the same target and kind of extremum across at least two events. The evaluation below counts each omitted event with any miss once. Neither measure by itself tests whether the peak occurs at the right time.

The full CSTR-hard parent p01 had training NMSE 0.00654. It underestimated four measured peaks by 0.257, 0.491, 0.946 and 0.243 K. Even a small recovery above the starting temperature can be missed while the main excursion is well predicted. This explains why the warning and a good average error can coexist.

### Fair comparisons

For each target, divide squared errors after the initial sample by that target's variance in the fitting data. Average over time, targets and events with equal weight per target and event. Lower is better.

* Holding the initial measurement is equivalent to recursively copying the last prediction. It is a minimum benchmark.
* A stronger reference fits one stable affine equation per target on measured fitting transitions, with equal weight per event. It then rolls out $\hat y_{i+1}=a\hat y_i+b+w^\top x_i$ from $y_0$, with $|a|<1$. The vector $x_i$ contains permitted inputs, supplied auxiliary values and covariates. This reference requires a common regular grid. It has no mechanism guarantee.
* Copying the last **measured** value gives 0.001284 on CSTR-hard. That predictor receives 299 extra measurements per event. It answers a one-step question and never enters the decision.

| CSTR-hard schedules | ODE NMSE | Affine rollout | Hold initial | ODE wins against affine | Events with misses, ODE / affine |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 16, four folds | 0.034077 | 0.038008 | 1.167239 | 11/16 | 7 / 6 |
| Only the 12 newly issued | 0.040611 | 0.040238 | 1.211429 | 8/12 | 5 / 4 |
| All 16, omit one at a time, parents only | 0.032305 | 0.045803 | 1.132926 | 12/16 | 6 / 6 |

The strict four-fold policy forecast 4/16, averaging 0.01448 on those four only. It declined the full fit. The warning policy retained those four, forecast the remaining 12 and returned a full fit with warnings. All five selected fits passed the independent mechanism review. The ODE's overall mean advantage over the affine reference did **not** extend to the 12 additional events alone. The difference there was small and the affine reference missed fewer extrema.

In the separate sensitivity study we rebuilt and refitted up to two parents for each omitted schedule on the other 15, keeping the search and retry budget per parent. We excluded child search to isolate parent admission. Strict admission issued 0/16, while warning admission issued 16/16 and all 16 passed the independent mechanism review. Both studies reuse the same events.

The hardest event in both studies was train_010. In the four-fold study its NMSE was 0.3144 versus 0.2392 for the affine reference. This one event accounted for 65% of the ODE's total normalized loss on the 12 newly issued forecasts. The forecast was 3.89 K too warm at the observed dip and 0.86 K too cool at the recovery peak. Jacket feed reached 318 K versus a fitting minimum of 321.6 K. The four schedules outside at least one fitting input range averaged 0.1003 versus 0.0120 for the other twelve. This grouping is exploratory. On CSTR-easy the same four schedules averaged below 0.000001. A range warning is more defensible than automatic exclusion.

The controls retained their original decisions and forecasts. CSTR-easy issued 16/16 with mean NMSE $6.42\times10^{-8}$ and coupled basins 6/6 with $1.25\times10^{-5}$. Both T2 tasks stayed at 0/16. Missing evidence and unresolved numerical checks cannot be waived by a feature warning.

## Two decision results with different scopes

**Cost of declining.** Let $S$ be the events on which a fixed policy changes from abstaining to forecasting. Assign loss $a$ to abstention, $L_i$ to forecast error and an additional $\lambda\ge0$ for any excursion miss $M_i=1$. For $N$ equally weighted events the exact empirical change in risk is

$$
R_{\rm warning}-R_{\rm strict}
= \frac{|S|}{N}(\overline{L}_S + \lambda\overline{M}_S - a).
$$

The proof is subtraction event by event. All unchanged decisions cancel. The warning is preferable here when $a>0.040611+(5/12)\lambda$. If the alternative is to use the affine forecast, replace $a$ with its measured cost $0.040238+(4/12)\lambda$ on the same events. That alternative has lower empirical cost for every nonnegative penalty in this comparison, provided only predictive loss and excursion errors matter. If a feature is mandatory, treat it as a constraint. Losses cannot determine a user's preferences.

**What can refute a specification?** Suppose *every* admissible model implies equality of its predictions for each group of observations in a partition. This requires the relevant initializations, histories and determinism assumptions. With fixed nonnegative normalized weights $w_i$ and positive group sums, every admissible prediction has loss at least

$$
B=\sum_G\sum_{i\in G}w_i(y_i-\bar y_G)^2,\qquad
\bar y_G=\frac{\sum_{i\in G} w_i y_i}{\sum_{i\in G} w_i}.
$$

For a common prediction $q_G$, expansion about the weighted mean adds exactly $\sum_G(\sum_{i\in G}w_i)(q_G-\bar y_G)^2\ge0$. Merge overlapping equalities before summation so no measurement counts twice. A two-event group also forces at least one absolute error of half the observed gap or more. A bound above a declared tolerance rules out the family under those assumptions. A verified feasible fit below tolerance witnesses compatibility. If the tolerance lies between the lower bound and the best feasible loss, the verdict remains unresolved. When equality follows only from a proposed equation, the conclusion applies only to that equation family. For example, requiring a path from A to D leaves open adding B as another driver. CSTR's peak misses alone supply no such universal bound.

These results concern the recorded panel. Overlapping folds and a small designed collection of schedules do not establish a future-event guarantee. For a prospective check, freeze policies, costs and a bounded task loss before collecting independent new schedules. For example, if each paired loss difference lies in $[-b,b]$, the one-sided Hoeffding upper bound on its expectation is $\bar d+b\sqrt{2\log(1/\delta)/n}$ with confidence at least $1-\delta$ for $n$ independent identically distributed schedules. A negative upper bound supports lower expected loss. The bound requires a genuine limit or a declared capped loss. It does not apply directly to raw unbounded NMSE or to the folds here.

## Why +15.99 still matters

The [December 12 automatic search](PHASE_C_INPUT_DISCOVERY_EXAMPLE.md) selected a combined immediate and filtered response to a previously unused input. Candidate 16 went from −0.043 to +15.859 pmol/L for train_015 minus train_003 at minute 44, against +15.992 observed. Fitting and selection used this pair. All 15 off-infusion forecasts were preserved. The same contrast supplies no independent test of another administration schedule.

The narrower joint search constructed different parents. The two original fits gave +1.354 and +0.405. The latter already had a direct route. [Orion's restricted refit](../work/agent-comms/2026-12-17-orion-milestone-b.md) reached +8.567 and still predicted the wrong sign at minute 60. Two folds lack one member of the pair and the other two have numerical issues. The new experiment changed none of these checks.

A useful next comparison would trigger the same immediate, filtered and combined edits for a required response that is present but inadequate, after assessing evidence availability and same-equation recovery. Protect the unaffected events. Separate evidence for a response from evidence for a unique causal pathway.

## Reproduction

Use the project environment and [original training receipts](PHASE_C_JOINT_REHEARSAL.md). The study is checkpointed. Repeating these commands verifies identities and resumes. Use separate output directories for a fresh run.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r=output/forecast-acceptance-20261217
python -m scripts.score_forecast_acceptance --root "$r"
python -m scripts.forecast_parent_sensitivity --task cstr-hard --root "$r/single" --workers 10
python -m scripts.forecast_warning_review --root "$r"
python -m scripts.report_forecast_acceptance --root "$r"
```

| Record | SHA-256 |
| --- | --- |
| Four-fold assessment | `f4c8ffd7beffaeaabc779d89ac927e6236adda43f497e26bd0fe21c15e5ac34a` |
| Single-event choices | `47bc7cb7f1d3c4232e83ccc7350097238e2338925221a69739d1081d7b6a7e59` |
| Sensitivity analysis | `e56a0723d0d7ead2a6ea9a14d546fc825483382112720ca9f0e982f650d32a8e` |
