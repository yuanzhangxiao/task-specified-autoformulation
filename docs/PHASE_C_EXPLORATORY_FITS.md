# Reserving fits for inconclusive equation revisions

A proof that an entire family conflicts with observations can exclude it. A cheap profile only evaluates a few choices of coefficients. This experiment gives some eligible families a full fit even when their preliminary profiles have no clear winner.

## Allocation and forecasting

The allocator receives the generated edits, the fitting-event discrepancies, the supported edits, their preliminary ranks and a nonlinear fit budget. A caller can supply the receipt for a verified family-wide contradiction. In this experiment there were no such contradictions. All arms come from the same compact five-state T2 model. The two eligible drives are the meal response and the positive glucose excess. Every nonlinear form adds one coefficient.

1. Keep the incumbent available and refit the same linear equation in every policy. Retain supported edits within the slot limit.
2. If discrepancies remain and slots are available, the exploratory policy favors edits that let one source modulate another. It gives different affected sources a slot before returning to the same source. A ranking control fills the spare slots by preliminary score. A second control uses single-source forms for its spare slots.
3. A named comparison fits the two hypotheses that previously explained both split meals with recorded glucose. They are saturation of the glucose response and modulation of the meal response by glucose. The autonomous fits start from each fold's inherited parent. They receive no future glucose measurements or coefficients from the two-meal fit.
4. Seal all allocations across folds. Give each allocated model up to 1,200 solver evaluations, then apply the previous selection rule on four separate selection schedules. Freeze all four choices before computing any omitted forecast. Record finer-grid sensitivity and per-policy costs. Training and selection share zero events within a fold.
5. Keep the failure reason. A revised peak can improve on its own while the model still misses recovery or gives the wrong ordering of two peaks.

The comparison used 16 public training events rotated in groups of four, with eight fitting and four selection events per fold. The earlier audit on these same folds established that some fully fitted interactions improved selection performance. The policy was designed with knowledge of that result. Omitted outcomes for the selected interactions were first measured after locking this trial's decisions. The schedules have been used in previous development.

## Results on ten omitted meal-only schedules

| Allocation | Nonlinear fits across four folds | Solver evaluations including linear fits | Peak count and times | Dominant glucose–insulin timing | Both recovery checks | Joint peak, lag, height and recovery | Mean three-target NMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Advance supported edits only | 0 | 782 | 5/10 | 4/10 | 3/10 | 0/10 | 0.10486 |
| Explore different cross-source effects | 8 | 2,816 | 7/10 | 5/10 | 2/10 | 0/10 | 0.11375 |
| Use preliminary rank for spare slots | 8 | 3,043 | 6/10 | 4/10 | 3/10 | 0/10 | 0.11174 |
| Use single-source forms for spare slots | 8 | 3,062 | 5/10 | 4/10 | 3/10 | 0/10 | 0.10486 |
| Fit the two named hypotheses | 8 | 3,022 | 6/10 | 4/10 | 3/10 | 0/10 | 0.11174 |

The cost charged to each policy includes its own control. Shared model fits are computed once across policies. These are matched per-fit ceilings. The policy that left its slots empty spent fewer evaluations. Fourfold refinement preserved the policy decisions and omitted feature verdicts.

**Why a visibly improved curve still failed.** On the 30 g + 60 g schedule, insulin peaked at minutes 151 and 205, with heights of 231.8 and 224.0 pmol/L. The parent predicted one peak at minute 204. Glucose modulation of the meal drive produced peaks at 147 and 203 with heights of 233.5 and 234.1. It passed count, individual times, heights and recovery. Its slightly higher second peak gave a dominant insulin peak 32 minutes after the glucose peak. The observed dominant insulin peak preceded glucose by 21 minutes. On the other improved-timing schedule, correcting a 12-minute timing error cost the model a previously accurate recovery and peak height.

The fitting data give a reason to target the relative insulin peak heights. Fold 0 fitted both split meals. Its predicted dominant glucose peak was 6 and 3 minutes late, within the 10-minute tolerance. Its dominant insulin peak was 43 and 53 minutes late. The parent captured the second insulin peak on each schedule and missed the earlier, higher one. No selection panel contained both split meals. Fixing this ordering across interventions therefore requires more evidence than a win on one selection panel.

Five of the ten meal-only forecasts with exploration passed three of the four groups in the joint criterion. Four missed recovery alone and one missed dominant timing alone. The other five had at least two failing groups. This count describes proximity to the existing criteria. Every policy still had zero complete passes.

## Readiness for testing

The implemented pieces support a reproducible validation rehearsal. They include causal rollouts, restartable fitting, a budgeted choice among revisions, numeric and feature diagnostics, and frozen choices before assessment. For a benchmark-wide claim the receiving equation and eligible drives still need to be identified from the task, model and fitting residuals without a researcher selecting them. This experiment also starts from a fitted compact parent.

A practical next milestone is one frozen public-task-to-forecast rehearsal on T2 and a different benchmark, such as CSTR. Specify the parent's origin, edit operators, fitting budget, allowed initial observations, tolerances, failure handling and stopping rule before running. On T2, use fitting-event evidence to prioritize recovery and the relative heights of split-meal peaks. A per-equation diagnostic should distinguish a correct glucose peak time from an incorrect insulin peak order. Compare both whole-trajectory error and joint feature success with the inherited model. Treat results on previously inspected validation schedules as development evidence.

A one-time blind evaluation can report remaining failures honestly. Perfect training reconstruction is unnecessary. If the goal is a claim about meal timing and recovery, the rehearsal should first show that the frozen policy achieves both together on omitted schedules and can transfer beyond T2. The development-release manifest records that a final test payload was not generated for that release. A separately frozen held-out protocol is needed for a new final comparison. [Development release scope](PHASE_C_DATASET_READINESS.md) · [Earlier cross-benchmark revision evidence](PHASE_C_ONE_ROUND_REVISION.md)

[Paired forecast report and plots](../output/t2-exploratory-fits-v1/REPORT.html)

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.run_t2_exploratory_fits --workers 4
.venv/bin/python -m scripts.report_t2_exploratory_fits
```
