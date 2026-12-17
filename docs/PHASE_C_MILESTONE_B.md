# Milestone B · Audit of the full training rehearsal

December 17, 2026 · [Astra’s protocol](PHASE_C_JOINT_REHEARSAL.md) · [Original report](../output/joint-training-20261217/REPORT.html) · [Numerical handoff](../work/agent-comms/2026-12-17-orion-milestone-b.md)

**Keep the pipeline in development.** The existing full-budget rehearsal at `25162f4b` already covers the planned five tasks. I verified the plan, all 25 decisions, the assessment and the independent review. The rehearsal can reproduce a refusal. It cannot yet issue complete forecasts on either primary task. Official validation and test remain closed.

## What was checked

I copied the locked training records into a separate directory without the previous assessment, evaluation or review. I resumed training from those checkpoints, rescored the omitted events and reran the review. The plan, completion ledger, assessment and review matched byte for byte. The 11 selected exports passed the reviewer's finite mechanism checks. This checks the saved work and downstream scoring. Astra separately repeated the five full training runs from scratch.

Each fitting complement used at most two parents, two starts, 1,500 evaluations per start, up to 500 per start on a finer retry and one bounded revision round. The four folds per task omitted whole events. Each complement made its decision before scoring. The full training fit has no independent forecast score.

| Task | Forecasts issued | Upper bound from input evidence alone | Mean omitted NMSE on issued forecasts | Full export |
|---|---:|---:|---:|---|
| T2-easy | 0/16 | 8/16 | — | No |
| CSTR-hard | 4/16 | 16/16 | 0.01448 | No |
| T2-hard, stress case | 0/16 | 8/16 | — | No |
| CSTR-easy | 16/16 | 16/16 | 6.4194 × 10⁻⁸ | Yes |
| Coupled basins | 6/6 | 6/6 | 1.2521 × 10⁻⁵ | Yes |

The four CSTR-hard forecasts came from one fold. The other folds and the full fit leave numerical disagreement and repeated peak discrepancies to resolve. The four-event mean cannot characterize performance over all 16 interventions.

### The experimental design limits coverage

Both T2 tasks have only one event with a nonzero administered-insulin schedule, `train_015`. The matching 90 g meal without administration is `train_003`. The input rule requires a matching comparison when only one schedule varies. The [coverage audit](../scripts/audit_joint_coverage.py) reconstructs this evidence from each fitting complement without using the omitted measurements.

- Fold 2 omits the control. The one administration has no matching comparison.
- Fold 3 omits the administration. The remaining training events contain no variation in that input.
- Folds 0 and 1 retain both events. Their failures require additional diagnosis.

Thus even perfect optimization would leave two of the four folds unable to qualify under the registered rules. A prospective pre-fit check could avoid 8,057 T2-easy and 9,660 T2-hard search calls in these four blocked folds, 11.73% of the 151,014 total. That is an accounting estimate. Actual wall time saved was not measured. It excludes the separately recorded 9,328 sensitivity calls.

Keep all events in the coverage denominator. For future runs, report missing schedule support separately from optimization failure. One can measure meal forecasting conditional on having the comparison by keeping both anchor events in training, but this changes the estimand. To measure out-of-sample infusion response, use additional independently varied matched schedules and design the split to retain adequate comparisons. No current split or benchmark data were changed.

## How to set the two tolerances

**1. What difference is large enough to exclude a missing response?** Suppose the candidate must predict the same value for two histories at a given time, and the observations differ by \(d\). At least one absolute error must be at least \(|d|/2\). With the same allowable error \(\epsilon\) on both observations, exclude equality only when \(|d|>2\epsilon\). With different budgets, compare against their sum. Equality at the boundary is feasible. Check initialization and other supplied signals first.

Choose a meaningful pointwise accuracy in output units before fitting. If comparing to noisy measurements, budget separately for bounded observation, timing, interpolation and numerical uncertainty to the extent these are not already included in the accuracy requirement. For statistical noise use replicate data or a known measurement model to calibrate a simultaneous error band over searched pairs and times. An observed maximum selected over many times cannot be interpreted as a single prespecified noise test.

For this benchmark the registered \(\epsilon=0.01s\) uses the fitting target SD \(s\). It is a sensitivity setting. The following breakpoints use the full T2-hard training pair, with matched preparation and other inputs. They apply to a model that forces equal predictions. A poorly fitted parameter vector alone cannot prove such equality.

| T2-hard output | Time (min) | Observed difference | Minimum worst error | 1% SD budget | Break-even budget as % SD |
|---|---:|---:|---:|---:|---:|
| Plasma insulin | 44 | +15.9922 | 7.9961 | 1.1151 | 7.17% |
| Plasma glucose mass | 85 | −1.3466 | 0.6733 | 0.4992 | 1.35% |

At 2% SD the insulin exclusion survives and the glucose exclusion from this pair no longer follows. On T2-easy two additional supplied signals, EGP and Gt, also change. The same measured differences there do not identify the administered input as the unique cause. A candidate's unnecessary independence restriction can be challenged while preserving an open public requirement. An explicit prohibition in conflict with the evidence warrants review of the specification, observations and assumptions.

**2. What forecast error is acceptable?** For each output, specify a tolerable trajectory RMS error in its original units. Use a scale and priority fixed before scoring. For example, a common tolerance of \(q\) fitting SDs corresponds to an aggregate NMSE budget of \(q^2\). If different outputs have distinct safety or accuracy requirements, use separate limits as well. Alternatively, for costs expressed in the same normalized squared-error units, the cost of abstaining minus the cost of issuing a forecast defines the loss budget.

Keep the registered 0.10 mean NMSE (0.316 SD normalized RMS) for this development comparison. It weights targets and events equally after the initial point, using only the corresponding complement to estimate scales. Require complete coverage, a qualified full export, and no regression relative to persistence on any target with improvement on at least one. Keep domain, mechanism and rare-response checks separate. Both controls still pass at 0.001. Even an unlimited forecast allowance cannot admit the other three cases. Varying the final review threshold holds the decisions fixed. Varying a pre-fit tolerance can change the entire search and would require a new prospective run.

## Same-equation follow-up

[Curves](../output/orion-milestone-b-20261217/response.pdf) · [Event and target losses](../output/orion-milestone-b-20261217/event-loss.csv) · [Detailed training receipts](../output/orion-milestone-b-20261217/response/response.json) · [Domain checks](../output/orion-milestone-b-20261217/domain.json)

The following diagnostic uses only the full training records. It never replaces a rehearsal decision or feeds back into an omitted-event score.

### T2-easy

All 16 retained vectors across the two original parents, two stages, two starts and two attempts had a negative meal-to-glucose coefficient. The local positive direction is an assumption of the search family. The public prompt requires a mechanism. In a separate control I set only this coefficient to the positive magnitude of its construction seed, +0.0113332. This cleared the local failures and preserved the existing event limits. It did little for the administered-insulin comparison.

The [response diagnostic](../scripts/audit_joint_response.py) recognizes single-use additive input gains in the restricted equation grammar. It also checks an optional exponential relaxation rate on the comparison target. It refits only those coordinates under the original protected loss. Each search starts from the sign control and separately from zero intervention gains. It reserves 0.01% of the available target-event slack for numerical replay. External limits are unchanged. All eight optimizations terminated at their retained points using 227 search evaluations. Both starts agreed in each restricted problem and all passed the regression safeguards at four and eight RK4 substeps. A previously unresolved comparison remains unresolved.

| Parent and change | Training NMSE | Difference at minute 44 | Largest signed excursion, minute | Relative waveform RMSE |
|---|---:|---:|---:|---:|
| Observed | — | +15.992 | +15.992, 44 | — |
| p00 original | 0.012094 | +1.354 | −3.385, 105 | 0.823 |
| p00 gains | 0.012171 | +8.476 | +8.726, 45 | 0.690 |
| p00 gains and rate | 0.012174 | +8.486 | +8.737, 45 | 0.690 |
| p01 original | 0.012091 | +0.405 | −3.514, 104 | 0.867 |
| p01 gains | 0.012177 | +8.567 | +8.633, 45 | 0.675 |
| p01 gains and rate | 0.012179 | +8.579 | +8.637, 45 | 0.674 |

Differences are `train_015` minus `train_003` in pmol/L. Each row uses start 0 on the finer grid. The reference gates require relative waveform RMSE at most 0.50 and relative error at the observed extremum at most 0.20. Both tests still fail. At minute 60 the observed difference is −1.66, while p01 with refitted gains still predicts +3.85. The 15 zero-infusion trajectories are byte-identical to their sign-control predictions when changing the gains alone. The p01 disposal loss on `train_015` reaches almost the full 10% permitted increase. The restricted searches cannot settle the larger joint problem. Both original unrestricted runs and retries exhausted their budgets.

### T2-hard

The [domain audit](../scripts/audit_joint_domain.py) replays all four protected terminals on all 16 events with public input interpolation. Only insulin in `train_005` violated the sampled lower bound on the refined grids. At minute 7 the first original terminal is +2.23 × 10⁻⁸ at four substeps and −1.07 × 10⁻⁶ at eight. The between-sample minimum is much larger in magnitude. The four minima range from −0.18438 to −0.18434 at minute 6.776. Local refinement from 256 to 4,096 subdivisions moved each estimate by less than 0.000007.

For the first protected terminal the fitted equation in the original input units is approximately

\[
\dot I=0.23239(103.562+47.887\,u_{\rm insulin}-5.3633\,r_{\rm meal}-I).
\]

On this 150 g meal the administration input is zero. The meal rate rises to 30 g/min at minute 5. The instantaneous set point falls to about −57.34 pmol/L. Insulin keeps falling until the recovering set point catches up. The training observation at minute 7 is about 25.77 pmol/L. A separate fixed-vector perturbation reducing the magnitude of the negative meal gain by 0.5% lifted the sampled minimum above +0.25 at all four endpoints. Their training NMSE remained about 0.68337. This isolates an avoidable violation while leaving a large model error. Finite grids alone cannot certify positivity everywhere.

For a future version, check extrema inside segments of affine relaxation with linearly interpolated forcing. Use a refined replay around suspected dips otherwise. Feed failing times back as constraints before accepting a successful optimizer exit. On T2-easy test the existing family with explicit pulse rise and recovery residuals and preserve the disposal response. Consider a separately adjustable response time only after measuring the remaining tradeoff. Do not use these cases as prospective evidence for those changes.

## Reproduction

Use the source version and runtime matching the sealed plan. The following commands read the original training artifacts and write diagnostics to a separate location. Rerunning the response audit checks and reuses completed starts.

```bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
source_run=output/joint-training-20261217
audit=output/orion-milestone-b-20261217
mkdir -p "$audit"
python -m scripts.audit_joint_coverage --root "$source_run" > "$audit/coverage.json"
python -m scripts.audit_joint_domain --root "$source_run" > "$audit/domain.json"
python -m scripts.audit_joint_response --source "$source_run" --root "$audit/response"
MPLBACKEND=Agg python -m scripts.report_joint_response --source "$source_run" --root "$audit"
```

The [figure script](../scripts/report_joint_response.py) reads those records, runs the fixed 0.5% perturbation and recreates the chart and tables. It is pinned to this particular study because the figure refers to specific event identifiers, fitted coefficients and times. Keep generated outputs out of Git.
