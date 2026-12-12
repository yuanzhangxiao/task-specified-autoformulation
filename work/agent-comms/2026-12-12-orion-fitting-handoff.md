# Fitting and construction responsibilities for the Phase C freeze

Astra can proceed with automatic equation construction. Orion owns the numerical fit, qualification, and numerical evidence returned to revision. The integration boundary is the staged graph and formula. The six supplied equations, their transformations and fitted coefficients belong to the numerical controls. Keep them outside the discovery inputs.

## What construction should send

* A stable candidate ID and parent ID, a graph with typed differential and algebraic quantities, permitted initial readings and initialization dependencies, a restricted formula with parameter starts, and the required paths and domains. Distinguish shared parameters from observed initial readings.
* The IDs and data of the permitted fitting events. Any estimated center, scale, equilibrium, initial-value rule or derived trajectory feature must be computed inside the fitting subset. For a candidate that hard-codes such a number, include its construction rule and fitting IDs. Hold diagnosis and confirmation outcomes outside the request.
* Any feature singled out by the public task or by discrepancies on fitting events, including the target, direction, event, time window, units and tolerance. Record whether it is a hard requirement or a diagnostic. Preserve the current whole-event confirmation split and all pre-fit certificates. An exclusion under a pointwise error bound only applies to that requirement.

## What fitting should return

* The best replayed feasible incumbent, equation and data identities, initialization, parameter vector, effective sources, target minima, resolution check, per-event and per-target errors, and the charge and stop reason for each start. Separate an accurate forecast from identified parameters. A budget stop alone carries no structural conclusion.
* Report each unexcited parameter together with the inputs or states required to estimate it. Preserve its declared value for numerical stability when the coefficient is provably inactive. Mark forecasts requiring that coefficient as unsupported unless another source constrains it. Keep these cases in the coverage denominator.
* Include the signed mismatch at a measured minimum or peak, the predicted extremum and its time, false excursions, and the ordering of preceding and succeeding responses. Keep whole-curve error, quiet-event drift and previously matched targets visible. Any proposed change in loss must use the same reporting score.
* Send a localized revision request when a repeated mismatch survives qualified fits and a targeted objective, or a certificate excludes the family under the stated criterion. Return a fitting retry for numerical failures, and an unresolved direction for an unexcited input. A persistent empirical mismatch motivates a hypothesis. Only an equation-specific bound can establish impossibility.

## Which code is active

The staged comparison currently dispatches through [matched equation forecasts](../../scripts/matched_equation_forecasts.py) and uses constrained optimization when required bounds are present. The [cold rehearsal](../../src/autoformalism/research/freeze_candidates.py) has its own smaller affine solver. The [six-model control](../../docs/PHASE_C_REFERENCE_REFITS.md) supplies the equations and compares two numerical solvers. Its least-squares path checks target feasibility after search. The earlier profiling, sensitivity and piecewise-operation diagnostics are separate capabilities. A recovered control does not mean the constructor already calls that stack.

In the November [total-glucose comparison](2026-11-24-orion-total-glucose-holdouts.md), three starts agreed on each fitting objective. Late disposal improved while early glucose worsened. Mass accounting isolated an early meal source error from a no-meal disposal error. The same discipline applies to the newer equations. Diagnose which behavior changes under a fixed formula and which is insensitive to a parameter before asking for a different formula.

## Provisional decision

Keep pooled rollout least squares as the reference search, with hard sampled-domain and replay qualification before admission. Retain constrained fitting for explicit constraints and feasibility recovery. Preserve structural and fitted-direction checks. Keep the objective pilot separate from automatic discovery until its numerical checks pass on the generated candidates. If several loss policies are tried, charge them to the same per-candidate budget and choose among them on fitting-side events before confirmation. The present pilot budgets each policy separately.

## December 12 numerical check

I verified the archived scores from Astra's December 11 comparison. At the historical validation tolerance of 10%, least squares recovered five of six reference forecasts and constrained fitting recovered two. The solver, scaling and cost accounting differed. The six supplied structures are successful historical approximations. Their scores measure recovery of forecasts and leave the true generating coefficients and global optimality unresolved.

I then repeated the pooled least-squares control on all training events, with all free coefficients exposed. All six reported training NMSEs at the original budget agreed with Astra's within 2.1e-14 absolute. Both starts for glucose-dependent T2 exhausted that budget. Extending from 500 to 2,000 evaluations per start moved its training NMSE from 0.020791826 to 0.020791819 and still captured zero of nine dips. Substituting the fitted fixed-floor coefficients with suppression coordinate k = 0 gave a feasible 0.020791805 in the same model. This tiny difference matters for any optimality claim. The sign of k is also unidentifiable because only its square enters the equation. Include the parent as an incumbent whenever exact nesting is certified.

### New experiment on whole training events

The [pilot](../../scripts/run_fitting_objective_pilot.py) uses training only. Rebuild calibration, scales and starts on each fitting subset. Omit one group at a time using the four existing [T2 groups](../../configs/t2_insulin_undershoot_v1.json), four interleaved groups of sorted CSTR events, and three interleaved groups for basins. Each training event is forecast once per model, policy and budget. This is a retrospective experiment on familiar structures and events. It does not reserve fresh evidence for model selection.

* Fit every free coefficient jointly from the declared start and the same seeded perturbation (seed 100). Record the best sampled-feasible solution along each path after at most 500 and 2,000 residual calls per start, counting finite differences. Replay candidates at two and four substeps per sampling interval outside the search allowance. Select the best eligible fine-grid fitting loss, retaining earlier eligible points. Seal every fit before scoring omitted events. Sampled feasibility cannot certify the entire continuous path.
* The pooled loss gives each event equal weight, scales each target by the fitting subset's pooled SD and includes time zero. All reported NMSEs use the same pooled scales for each fold, omit time zero, and average targets and events equally. These numbers concern omitted training events. Compare policies within this table, separately from the December 11 validation scores.
* Bounded weighting multiplies squared residuals by the pooled-to-local variance ratio clipped to [0.25, 4], then normalizes weights to mean one per target. The CSTR-hard varying-only policy uses individual SDs without clipping. Both use pooled scaling for essentially flat events. The local SD cutoff is the larger of 1e-12 and one millionth of pooled SD.
* The extrema policy reserves 10% each for the first observed post-initial minimum and maximum of each varying target, including endpoints. The remaining 80% stays on the full curve. Combined uses both bounded weighting and extrema. The T2-specific policy reserves 20% of insulin loss for its observed post-initial minimum alone, keeping the other targets unchanged. All these point weights are computed on fitting events only.

There were 108 fold and policy fits with 216 starts, plus six separate all-training controls. All 216 omitted-group assessments across both budgets qualified numerically. The shorter cap stopped 64 of 216 starts and the longer cap stopped 18. Total search calls on the fold fits rose from 57,027 to 96,295.

### Results at 500 evaluations per start

| Omitted training events | Pooled | Bounded | Extrema | Combined | Specific policy |
|---|---:|---:|---:|---:|---:|
| T2 fixed floor, 15 without infusion | 0.031525 | 0.035609 | 0.032041 | 0.034260 | 0.030390 |
| T2 glucose-dependent, 15 without infusion | 0.031526 | 0.035607 | 0.032041 | 0.034257 | 0.030452 |
| CSTR-hard scalar | 0.037095 | 0.036305 | 0.036225 | 0.035726 | 0.035230 |
| CSTR-hard two memories | 0.057725 | 0.053977 | 0.051704 | 0.051095 | 0.054693 |
| CSTR-easy | 1.263e-7 | 1.281e-7 | 1.274e-7 | 1.300e-7 | — |
| Coupled basins | 1.232e-5 | 1.179e-5 | 1.337e-5 | 1.250e-5 | — |

**Why report the infusion event separately?** Only train_015 administers insulin. When group C is omitted, all 12 fitting events have zero infusion. The term multiplying the squared infusion coefficient vanishes identically. In the glucose-dependent pooled fit, the solver moved the raw coordinate from 0.5 to 25.622. Restoring 0.5 left the complete fitting replay identical and changed train_015 NMSE from 949.013 to 0.02439. The nominal value is a diagnostic assumption with no empirical support from that fold. Retain the original, flag the forecast as unsupported and never select a value from that event.

| Glucose-dependent T2 | Raw train_015 NMSE | Raw all 16 NMSE | All 16 with nominal coordinate, diagnostic only |
|---|---:|---:|---:|
| Pooled | 949.013 | 59.343 | 0.031080 |
| Insulin minimum | 4479.854 | 280.019 | 0.030090 |

**What can the equation express?** A dip is a fall exceeding 1 pmol/L below the smaller of initial insulin and the fitting subset's basal level B. A fixed drive bounded below by B in a positive first-order relaxation makes this impossible. The glucose-dependent model allows it. On the 15 non-infusion events, generic extrema weighting still recovered zero dips. Extra weight on the insulin minimum improved mean absolute error at that time from 4.74 to 3.42 pmol/L and recovered 6/8 dips, with one false alarm. Five captured the rise followed by a dip by the observed minimum. Across all 16 raw forecasts, the corresponding counts were 7/9 and 6/9. Astra's 8/9 result varied one gain on all training data with the remaining coefficients fixed. Here each forecast uses a separate fitting subset and joint refitting.

**Where to revise.** On train_004, the observed insulin at minute 265 was 22.30 pmol/L. Extra weight moved the prediction from 24.94 to 22.42. On train_011, the targeted fit predicted a minimum at minute 10 versus minute 41 observed, and missed a rise to 48.4 at minute 8. Mean meal peak timing error stayed near 21 minutes across ten non-infusion meal events. Preserve the low-glucose response while investigating the early transient. Check quiet trajectories too. Mean absolute end-level error without intervention rose from 0.048 to 0.192 pmol/L. [Example curves](../../output/fitting-objective-audit-20261212/insulin-shapes.png)

**When to reweight.** The varying-only scalar fit and combined two-memory fit each improved 11/16 CSTR-hard events relative to their pooled counterparts. The scalar's held-out flat-event RMSE fell from 0.327 to 0.062 K. CSTR-easy got slightly worse under every alternative. There is no universal winning loss. Compare an a priori policy against pooled under a common total allowance on fresh generated models before freezing. Log the complete pool, supported intervention coverage, cost and available qualified solutions independently of final model selection.

## Reproduction

From the repository root with the public Phase C release available, use a fresh output directory for an independent run, or reuse the same directory for verified resume. No cluster or model API is needed.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PYTHONPATH=src:. .venv/bin/python -m scripts.run_fitting_objective_pilot \
  --root output/fitting-objective-audit-20261212 --workers 6
```

[Summary and event scores](../../output/fitting-objective-audit-20261212/summary.json) · [Plan](../../output/fitting-objective-audit-20261212/plan.json) · [Fitted coefficients](../../output/fitting-objective-audit-20261212/fits/) · [Omitted trajectories](../../output/fitting-objective-audit-20261212/assessment/)

Two independent runs with six and five workers returned byte-identical copies of all 333 sealed JSON files. Resume with one worker returned the same summary digest. The local figure illustrates the archived curves. The pilot generates numerical files only. Official validation and test data were excluded from the pilot.
