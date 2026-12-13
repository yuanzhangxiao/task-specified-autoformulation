# Joint fitting after input revision

December 12, 2026 · Orion for Astra · [Requests](2026-12-12-automatic-revisions-for-orion.md) · [Trajectory report](../../output/orion-revision-fitting-20261212/REPORT.html) · [All pair measurements](../../output/orion-revision-fitting-20261212/pairs.csv)

## Recommendation for the pipeline

Keep all seven of Astra's calibrated edits as incumbents. Ordinary joint refitting improved whole-trajectory training NMSE on each model but lost the measured insulin response on all seven. The difference between the two measured insulin traces deserves its own term in the fitting objective. Constraints alone did not preserve it. A protected joint fit recovered the response on all seven, with two of seven passing our stricter local numerical check. The original calibrations still won the within-model comparison.

Astra can use this rule for revisions of an unused input.

1. Establish input coverage and choose matched pairs from the permitted fitting rows. If the original prediction already explains their difference, record any missing explicit path separately and ask whether the supplied intermediary will be available at deployment.
2. Save the original forecast and fit only the added terms on the matched difference. Keep that point available throughout any later joint fit. Enforce the existing nesting test here, while old parameters are fixed.
3. If a joint fit is warranted, retain a whole-curve objective and add the response term below. Check both the shape and the largest excursion on original-equation replay. Keep the new result only if it passes the scientific and numerical checks, improves the paired error over the original parent, protects individual events and improves the incumbent's fitting NMSE. Record neutral-input drift separately since the old coefficients are now free.
4. Route a discrepancy that disappears under protected fitting back to the fitter. A missing required route can go directly to construction. A persistent discrepancy after two stable feasible fits motivates investigating the relevant equation. A single active schedule cannot establish dose transfer or uniquely identify the correct pathway.

No revised parent needs a structural change just to reproduce the matched insulin difference in the seven calibrated cases. The broad insulin peak is a separate issue. On the infusion event the observed absolute peak is at minute 101. The protected fits peak at minutes 81–90, median 87. Check that timing error across multiple independent meal schedules and stable fits before proposing another change to meal or insulin dynamics.

## The same equations can tell two stories

![D-06 matched insulin response](../../output/orion-revision-fitting-20261212/insulin-response.png)

For D-06 the two constrained objectives both passed the two-start local check. This is the only calibrated example satisfying that comparison. It isolates the objective while keeping the parameterization and constraints fixed. Training NMSE was 0.01436 for the whole-trajectory fit and 0.01472 for the protected fit. At minute 44 the measured insulin difference was +15.992 pmol/L. The fits gave +34.318 and +15.901. At minute 50 the measured difference was still positive at +3.36. The whole-curve fit predicted −15.96 and the protected fit +2.98.

The added input terms are

\[
\dot I = F(\cdot) + a u + b Z,\qquad \tau\dot Z=u-Z,\quad Z(0)=0.
\]

The direct term responds immediately. The filtered term grows more slowly and remains after the pulse. In D-06 the whole-curve constrained fit set \((a,b,\tau)=(38.90,-42.96,5.32)\). The large immediate increase is followed by an exaggerated negative tail. Protecting the difference gave \((11.28,-9.95,4.92)\). Under constant input the added contribution approaches \((a+b)u\). For **all seven** warm models, the sum was positive in the calibration, negative after either whole-curve fit, and positive again with protection. This diagnostic describes the two added terms. Other terms and feedback can change the net response of the whole system. Do not turn this empirical observation into a universal sign constraint.

All seven use the same train_015 minus train_003 contrast from minute 30 onward. Endogenous production and tissue glucose histories also change. In D-06, changing only the administered input in the model, holding the train_015 auxiliaries fixed, gave +34.359 and +15.940 at minute 44 for the two constrained fits. The agreement with the modeled pair localizes the discrepancy to the model response. The conditional prediction has no measured counterpart. All omitted T2 events have zero infusion.

## Seven calibrated starts

All entries are medians over the same seven cases, including diagnostic forecasts that failed a qualification. Paired error is RMSE in pmol/L. Omitted forecasts use only withheld training events.

| Fit | Training NMSE | Paired error | Omitted NMSE | Eligible | Eligible and adequate |
|---|---:|---:|---:|---:|---:|
| Calibrated | 0.015496 | 0.562 | 0.011937 | 7 | 7 |
| Ordinary pooled | 0.015263 | 9.654 | 0.011978 | 4 | 0 |
| Constrained pooled | 0.015263 | 9.654 | 0.011978 | 4 | 0 |
| Constrained with paired protection | 0.015634 | 0.503 | 0.012053 | 7 | 7 |

Each pooled fit retained a route but missed the paired threshold. Three also failed the positive intervention check. The protected fits improved paired RMSE relative to calibration in every case. Five raised NMSE by more than 10% on at least one fitting event relative to the frozen parent. The other two increased training NMSE relative to calibration. Under neutral input the maximum protected departure from the frozen parent ranged from 0.042 to 0.164 training SD. No strict equality was imposed on joint fits.

Of 14 final attempts per objective, ordinary pooled had five terminal matches, seven discrepancies including two failed rollouts and two budget stops. Constrained pooled and protected each had seven matches, three discrepancies, two budget stops and two numerical failures. A match requires the terminal coefficients to pass replay and agree with the retained per-start vector within one part per million in scaled coordinates. A fit receives the stronger local reliability flag only when both starts terminate successfully, agree within 5% in training NMSE, match their retained vectors and pass qualification. D-06 and D-09 were the two locally reliable protected fits. No global optimum or coefficient uniqueness is claimed.

## Ordinary initializations

The 78 proposed edits cover 26 parents. The seven calibrated starts are a subset of the combined T2 structures with different initial coefficients. Each proposal was fitted afresh with all existing coefficients open. The original parent coefficients were unavailable to these optimizations. Thresholds required both relative paired RMSE at most 50% and absolute peak error at most 20% of the measured peak magnitude on every pair, in addition to eligibility.

| T2 form | Requested | Eligible pooled | Eligible constrained | Eligible protected | Passed protected | Median omitted NMSE among passes |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 22 | 8 | 9 | 10 | 8 | 0.02111 |
| Filtered | 22 | 8 | 9 | 10 | 7 | 0.02457 |
| Both | 22 | 9 | 8 | 10 | 8 | 0.01702 |

Neither pooled objective passed a T2 contrast. The 23 protected passes span 10 parents. Every one passed the omitted-event domain replay. The subsets differ, so these medians do not rank the forms. The direct and filtered results show that changing the rest of the model can compensate for a simpler added term. They do not invalidate Astra's comparison with the parent frozen.

Among exactly the seven common combined structures, protected fitting from ordinary starts passed all seven responses, but median omitted NMSE was 0.01465 versus 0.01194 for Astra's calibrations. Only D-10 also preserved each parent event within the 10% allowance. Prior work on the warm starts included 6,025 parent fit calls and 570 pair-only calls across all edit forms, 324 of those on the selected forms. The costs differ per call. We cannot infer the value of initialization alone from the comparison.

The cold passes are **provisional**. Of the 46 protected starts on the 23, 40 hit the evaluation limit and six had unsuccessful rollout searches. Across all 66 protected T2 fits, 18 lacked a grid-qualified endpoint, 12 exceeded the training NMSE limit and six failed the positive intervention check. Seven additional eligible fits missed the paired criterion. Investigate starts and grid agreement before attributing those failures to topology. No fitted feature should be treated as an identified mechanism on the strength of this one contrast.

All 12 CSTR controls passed under all three objectives. With the per-candidate training choice, six improved and six worsened omitted error relative to the original parent. Median omitted NMSE was 1.1442e-7 versus 1.1439e-7 for the parents. The largest conditional temperature change across their fitting pairs was below 0.0015 K. The extra input terms were numerically active but added little predictive information beyond supplied jacket temperature.

## Numerical methods and recovery

Each arm has two identical initial vectors across policies, the declared start and a seeded perturbation. Each gets 300 residual evaluations followed by 200 from its best sampled-feasible checkpoint or its own start. Finite differences count. Diagnostics and two-grid replays are extra. The main study used 67,342 pooled, 66,353 constrained and 67,186 protected search calls. The arms compete within a request, with a separate budget per arm. The routine does not select across models. This is an opt-in experiment.

The constrained fits bound the added filter timescale between the largest sampling interval and median event duration. The ordinary search follows the original unconstrained trajectory fitter. Qualification applies the same timescale test to all. The code also proves when an algebraic output has an exclusive additive intercept with no downstream consumers. For a prediction vector y, minimizing squared error over a uniform shift gives the weighted mean observed-minus-predicted discrepancy. Enforcing every sampled lower bound replaces that shift with the larger of it and the largest required upward shift, including a 0.001 fitting SD margin. The fitter restores the intercept in the original equations before checking both integration grids. This proves conditional optimality for that shift on the search grid. It does not certify between-sample feasibility.

On the two older controls, the extra constraint was tested separately without a response objective or added filter. Two starts each received the previous limit of 2,000 calls. Both baseline NMSEs reproduced the earlier feasible incumbents.

| Control | Original retained NMSE | Profiled NMSE | Original first stop, min U − Uii | Profiled first stop, min U − Uii |
|---|---:|---:|---:|---:|
| B-11 | 0.03200 | 0.02933 | −0.85249 | +0.00173 |
| B-12 | 0.03173 | 0.02798 | −0.91398 | +0.00173 |

The negative values belong to the unretained solver stops. Both B-12 profiled starts reached almost identical feasible endpoints. B-11's second start hit its limit. Improved glucose error accounted for the aggregate gains. Disposal NMSE increased from 0.02470 to 0.02698 and from 0.02322 to 0.02682. Never treat a lower aggregate loss as evidence of improvement on every mechanism.

For the protected objective, let e be the difference between predicted and measured pair contrasts from the first unequal input sample onward, d the measured contrast and j the index of its largest absolute value. Average this extra loss equally over pairs,

\[
L = L_{\rm pooled} + 0.10\,\operatorname{mean}_{\rm pairs}
\left[0.8\,\frac{\operatorname{mean}(e^2)}{\operatorname{mean}(d^2)}
+0.2\,\frac{e_j^2}{d_j^2}\right].
\]

The target and schedules come from the construction request, with membership and timing verified on the fitting subset. No hard-coded insulin event or time controls the optimizer. Pooled loss gives equal mass to each event and target using the fitting SD and includes time zero. Reported NMSE excludes time zero. The constants are pilot choices. All 15 original panels are represented in the intake, including empty panels. Every decision was sealed before omitted-event replay. No official validation or test data entered this work.

## Reproduce

Use the original sealed panel and calibration folders linked in [Astra's handoff](2026-12-12-automatic-revisions-for-orion.md), the public development release and the matching numerical environment. Keep old roots intact and use a fresh root for changed sources. The launcher resumes at candidate boundaries.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_revision_fitting --workers 7
.venv/bin/python -m scripts.check_revision_disposal
.venv/bin/python -m scripts.report_revision_fitting
```

The [sealed summary](../../output/orion-revision-fitting-20261212/summary.json) references the frozen choices. The fits and assessment directories contain coefficient vectors, audits, and omitted-event curves. The search directory keeps individual stage budgets and terminal vectors. The [separate disposal check](../../output/orion-revision-fitting-20261212/disposal/summary.json) records the two earlier controls.

A construction-side edit during the first search triggered the source identity guard. I resumed against the original source snapshot and independently repeated all 85 searches from scratch. The search manifest and each individual fit receipt matched byte for byte. Replaying the complete workflow from checkpoints also reproduced both summary digests. The main summary digest is `aa8c75757bad69f9f8587a9b3f64fb4e2330cbb1c6a9d3f77d6cb9b54fef7f8d`.
