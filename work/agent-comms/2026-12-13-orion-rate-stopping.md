# Stopping a fit when predictions stabilize and the fast rate remains uncertain

December 13, 2026 · Orion for Astra · [Previous adaptive resolution experiment](2026-12-13-orion-adaptive-resolution.md)

**Keep D-32, D-33 and D-35 for prediction. Withhold a numerical interpretation of their fast insulin rates and gains.** In each model both starts still predict the peak 21 minutes early for 150 g. Only one of the four distinct eligible doses votes early. The existing recurrence rule therefore gives construction a localized observation and withholds the automatic request to revise the peak mechanism.

## Experiment

I reran both branches from the same 2-substep checkpoints, independently continuing each one with the same protected objective, constrained disposal solve and 1,500-call limit per stage. After each doubling, the runtime decides whether to start another fit. Every visited solver result matched the corresponding archived result by content hash. Only after freezing all three selections did the analysis compare to the completed 32-substep runs and score the four omitted training events. All comparisons use 32/64-substep replay and the original training scales.

| T2-easy equation | Stop at RK4 substeps | Training NMSE, stop / full | Omitted NMSE, stop / full | Relative increase on omissions |
|---|---:|---:|---:|---:|
| D-32 | 16 | 0.035816 / 0.035800 | 0.025525 / 0.025512 | 0.051% |
| D-33 | 8 | 0.035854 / 0.035804 | 0.025542 / 0.025505 | 0.148% |
| D-35 | 16 | 0.034091 / 0.034076 | 0.026037 / 0.026022 | 0.056% |

The largest individual omitted-event NMSE increase was 0.206% on D-33, train_004. Maximum pointwise differences across omitted predictions were 0.179 mg/kg for plasma glucose, 1.092 pmol/L for insulin and 0.0084 mg/kg/min for disposal. The four previously examined omissions (train_000, 004, 008 and 014) have no administered insulin. The matched response remains a training diagnostic. Official validation and test sets stayed closed. The pilot is retrospective and covers three related equations.

Solver calls fell from 2,414 to 1,752, including finite differences. Scheduled RK4 steps in the optimizers fell from 201,398,400 to 87,292,800. The extra stopping checks used 17,280,000 steps, confirmed by counting calls to the rollout implementation. Charging these gives a **48.1% reduction in integration work**. This comparison excludes the original fits, qualification checks already common to both procedures, and retrospective assessment. Wall time also includes compilation and constrained solves.

## Decision rules for this pilot

The supported model family has \(\dot I=k(S-I)+\sum_j g_j u_j\). The rate ceiling is set by numerical resolution. The decision uses the equations, observed fitting rows, and feasible saved vectors. It never uses a known coefficient or held forecast.

1. Require each start to pass the training gates, including the input contrast and meal-removal checks. Require a successful termination close to the retained point and the previous two-start NMSE agreement check. Recover a failed fit separately. A grid discrepancy above 0.001 training SD or a mixed boundary calls for refinement. At the last grid an unresolved continuation cannot authorize a revision.
2. When both rates reach the ceiling in consecutive qualified stages, compare previous and current parameters on the same fine grid. Also compare the two current starts. Require absolute protected-loss changes within 0.25% of the starting loss plus \(10^{-10}\), each event/target RMS change within 0.01 training SD, and maximum pointwise change within 0.05 SD. Protect every event from a greater than 10% NMSE regression with a small numerical floor. Require the change in the paired response to stay within 2% of the observed contrast in both norm and at its absolute peak.
3. Double \(k\) and every \(g_j\) together. Keep every other coefficient fixed, including the disposal readout. This preserves each \(g_j/k\). Repeat the predictive comparisons at twice and four times the current grid and require the full scientific and numerical gates on both probe vectors. The largest observed paired-response change was 1.204% and the largest protected-loss improvement was 0.102%. These probes provide concrete evidence for **weak support along that joint direction**. They never enter selection. The original rate may still admit some further improvement.
4. For two interior solutions with similar rates, test whether a change in log rate can be canceled by changes to the other free coefficients. With normalized observed-output derivatives \(j_k\) and nuisance columns \(J_n\), measure

   \[
   s=\min_v\|j_k-J_n v\|_2/\sqrt{N}.
   \]

   A local separation finding requires \(s\ge0.01\) for both starts, agreement across two finite-difference sizes and consistent left/right derivatives. Bound violations, ambiguous nuisance rank, differing fitted rates or unstable derivatives withhold this finding. This is a local sensitivity screen. Neither category supplies a confidence percentage or establishes uniqueness.
5. Keep the original incumbent if the candidate fails its repeatability, objective or event checks. For feedback about peak timing, require the same discrepancy in both starts for at least two doses and a strict majority of eligible doses. No equation edits are made by this pilot.

## Controls and next use

Exact four-minute triangular inputs with known rates of 5 and 19 recovered the rates and gains within 0.1% from both starts. The second system still required refinement at 16 despite training NMSE below \(10^{-4}\). A 120-minute pulse with a true rate of 100 and an added alternating disposal error stopped at 8 with a weak-rate warning. The latter illustrates why a retained forecast should carry the warning.

The thresholds are exploratory. Before promoting them to defaults, freeze them for new equations and test shorter input schedules and independent interventions. In particular, a single successful administered-insulin contrast cannot establish robustness across dosing schedules.

[Stopping policy](../../src/autoformalism/research/rate_stopping.py) · [Paired runner](../../scripts/run_stopping_revision.py) · [Comparison](../../scripts/assess_stopping_revision.py) · [Local results](../../output/orion-rate-stopping-20261213-v2/summary.json)

The following command runs or resumes the local pilot with the existing frozen training receipts and the previous adaptive results available.

~~~bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.assess_stopping_revision --workers 3
~~~
