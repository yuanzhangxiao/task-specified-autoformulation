# Dispatching T2 and basin fits after exact checks

The prefit runner takes the two previously registered T2 disposal laws on each of four graph/fold combinations, and the two shared-power basin laws on each of six fitting folds. It loads the original candidate equations, starts and fitting budgets. It seals the queue before invoking an optimizer. A certified contradiction can remove an entire job. A limited check that runs out of observations to inspect leaves the job in the queue.

The original forecast objective is the default. It keeps all twenty fits eligible for dispatch. An investigator can explicitly require the earlier training consistency checks using `--objective witness`. The original benchmark specifications set the scientific mechanisms and allow approximation. The numerical thresholds belong to the experiment. [Logical premises and measured cost](PHASE_C_EVIDENCE_SCREEN_COSTS.md)

| Objective | Basin fits dispatched | T2 fits dispatched | Qualified after fitting, before selection events |
| --- | ---: | ---: | ---: |
| Forecast | 12/12 | 8/8 | 20 |
| Witness, 1 mm downstream and the registered T2 reconstructibility test | 7/12 | 8/8 | 15 |

For the basin, isolated dry intervals give necessary bounds on the shared outlet coefficient. The witness objective also checks that the **returned parameter vector** falls within the remaining interval. For T2, equal disposal arguments require equal reconstructed disposal. The 1e-10 mg/kg/min threshold applies to that equal-argument discrepancy. Each forecast still uses generated quantities and undergoes its original numerical and nonnegativity checks. The six basin fits per family each retain their two internal solver starts. Each T2 fit retains its two separately initialized optimizer attempts.

The runner dispatched all 15 queued training fits under the witness objective. A separate all-fit control then ran the five omitted fits and checked the full evidence. It recovered exactly the same 15 training endpoints, including the selected starts. Replaying the original **training-selection** forecasts gave the following results.

| Cohort | Qualified candidate scores under forecast / witness | Selection panels returning a model | Mean best eligible selection NMSE, both objectives |
| --- | ---: | ---: | ---: |
| Basin, one held training event per fold | 12/12 · 7/12 | 6/6 | 0.185835 |
| T2, four training-selection events per rotation | 11/16 · 11/16 | 6/8 | 0.738146 |

The original and new per-candidate selection scores agreed exactly for T2 and within 0.000000295 absolute NMSE for basin. Basin fold 3 accounts for most of its mean. The better of its two scores was 1.115, whereas on the other five folds the better score ranged from 0.0000053 to 0.0000153. T2 rotates the selection events around reused fits. These are descriptive scores used to compare candidates inside the search. The comparison used training data throughout. [T2 and basin forecast receipts](../output/accuracy-constrained-real-fits-20261129/selection/30304e29c00137bb846553b55d2ca4a6aa9f8ccc720cfcc384ecd7dabd162a8c/fresh.json) · [Witness comparison](../output/accuracy-constrained-real-fits-20261129/selection/0492bb6c4b716882e2e89a1caa8622ceeb77c746479415dae347778ae48793a0/comparison.json)

A separate opt-in `uniform-error` control imposes the same numerical tolerances on **every sampled training prediction** of the target. With the 1 mm and 1e-10 settings, all 20 fits produced zero qualifying endpoints under that much stronger requirement. The original optimizer minimizes training error with fixed start budgets. A returned vector missing that precision leaves the existence of a better vector open in every family that escaped the exact check.

## Reproduction

From the checkout with the original experiment inputs available, use the project Python environment. The first command prints the sealed fit queue path. The verification command also fits the omitted candidates and checks them against the full evidence. Completed jobs reuse their individually sealed start receipts. A fresh root gives a fresh run.

~~~bash
python -m scripts.run_screened_family_fits queue --objective witness --basin-m 0.001
python -m scripts.run_screened_family_fits fit --objective witness --basin-m 0.001
python -m scripts.run_screened_family_fits verify --objective witness --basin-m 0.001
python -m scripts.score_screened_family_fits --objective witness
python -m scripts.score_screened_family_fits --objective forecast
~~~

The optional `--probe-limit` bounds the number of interval tests or argument signatures examined per candidate before fitting. A pending witness is fully checked when qualifying a returned endpoint. Fit and score receipts carry their source-plan and parameter identities. These opt-in entry points preserve the archived launchers and allow both approaches to be reproduced.
