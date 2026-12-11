# Public pathways in trajectory-informed construction

The staged constructor's reviewed public mechanisms and variable declarations are the starting point for mechanistic discovery. The December 6 forecast rehearsal is a separate numerical reference, tagged `phase-c-public-forecast-rehearsal-v1`. A low forecast error on that reference can coexist with a missing public mechanism. This development milestone connects the existing methods at two points.

| Starting point | Construction and admission | What the experiment tests |
| --- | --- | --- |
| Earlier algorithm-generated and 20B-repaired graphs on declared inventories | Replay the complete graph, including differential and algebraic roles, assigned memory, initialization, public paths and measured-variable checks. Use the trajectory-informed function constructor on that graph. Recheck each complete equation set before fitting. | Compatibility of earlier scientific declarations with newer equation nomination and rejection. The six input graphs were selected before this replay. |
| Public T2-easy and CSTR-hard packets | Read the staged mechanism and target-composition profiles. Enumerate public routes first, then rank compatible equation supports by interval error. Check the compiled equations before fitting, after fitting, and before any all-training refit. | Cold construction with a deliberately small candidate and fit budget. This branch declares observed targets differential and supports one additional dynamic memory. |

The cold branch grounds the profile against the public prompt and records the profile hashes. In T2, this restores three obligations: the meal input reaches plasma glucose, plasma insulin reaches disposal through the assigned memory, and supplied insulin-independent utilization reaches total disposal. Each admitted candidate records its actual route. A fitted coefficient of zero can break a route. An arbitrarily small live coefficient or an effect with the wrong sign can pass connectivity. CSTR's reviewed balance requires scientific interpretation of feed transport, reaction heat generation and jacket exchange. Its profile does not prescribe individual graph edges.

## Algorithm used in the cold run

1. Read only the public requirements, channel declarations, initialization policy and training events. Split whole training events into eight for initial fitting, four for diagnosis and four for confirmation.
2. Enumerate direct and one-intermediate ways to realize the required paths, reserving an initialized memory for a delayed clause. For each feasible routing, retain its required rate dependencies while ranking supports by integrated training-interval error. Shortlist up to two joint systems in each of two vocabularies: levels and same-unit differences, with optional changes in supplied signals in the second vocabulary. The four-term base limit and single-memory limit are computational choices, not scientific assertions.
3. Screen every proposed system for graph and route validity and contradictions in the fitting trajectories. Equal upstream initial conditions and inputs imply equal predicted trajectories. The checks can also bound worst sampled error using obligate superposition, incompatible driver ordering, or too many turns under constant forcing. Each proof has an applicability condition. The pointwise tolerance is 0.01 fitting standard deviations per target; the separate mean NMSE criterion is 0.10. A certificate at the former threshold does not exclude a low average NMSE.
4. Fit surviving equations jointly. Use repeated shape errors on the diagnosis events to choose the receiving equation. If the scalar family itself is excluded by its limited number of turns under constant inputs, nominate a memory before considering nonlinear forcing. Rank single added squares and pairwise products of supplied signals by interval error on alternating halves of the eight fitting events. Check each of up to two revisions at the same pre-fit gate. The ODE evaluates each product on continuously interpolated inputs, with exact quadratic forcing between knots.
5. On confirmation events require finite trajectories, sampled target domains and the registered mean NMSE. To accept a revision prompted by a shape error, it must also repair the diagnosed shape on at least two confirmation events and preserve previous successes. Refit candidates on all training events only after a second admission check. A diagnostic refit may relax forecast selection criteria, but can never bypass a known structural or certified data contradiction. Recheck the effective fitted equations and the sampled domain before selection.
6. Seal training decisions for both tasks before opening either public validation file. Keep predictions from any diagnostic separate from an accepted forecast. Both tasks may abstain. The public validation data have been used in earlier studies; blind data remain closed.

## December 11 results

All six unfitted December 6 T2 candidates omitted the meal-to-glucose path. Archival replay dispatched zero optimizer or rollout calls. The new run produced four distinct T2 base systems and two revisions. All six preserved the three routes through the first fit. A repeated error in the number of insulin turns triggered the revisions. Adding a product of endogenous glucose production and tissue glucose to the insulin equation reduced the parent's confirmation NMSE from **0.23885 to 0.10824**. On three confirmation events it corrected the insulin turn count, while on `train_011` it lost a previously correct disposal turn. Glucose accounted for most of the remaining confirmation error (target NMSE 0.26658). No T2 candidate passed the full acceptance rule.

The diagnostic all-training fit reached public validation NMSE **0.03277**. Its glucose equation exposes a mechanistic defect. Holding the other supplied signals and initial conditions fixed, a 90 g meal changes its final predicted glucose mass by **−30.49 mg/kg**. This is the model's conditional meal effect. In the release, supplied physiological signals can also vary with meal schedules. Low error given those signals does not identify a credible direct meal response. The [earlier independent mechanism assessment](../configs/mechanism_functional_v1.json) interprets the named meal source as a positive local response; that assessment is distinct from the staged connectivity check. The diagnostic sign is adverse even though the path survived.

CSTR admitted one revised fit on the initial eight events. It achieved fitting NMSE 0.00808 and confirmation NMSE 0.00611. The all-training superposition check then established a worst-event error of at least **0.815 K**, exceeding its **0.0622 K** pointwise tolerance. The gate stopped the refit. The earlier scalar's reported validation NMSE of 0.00219 remains a legitimate forecast reference under its original policy. Scientific attribution of reaction heat is still open.

The six earlier staged graphs all retained their required routes on replay. Of twelve complete equation sets, eight survived the applicable pre-fit checks: four T2 and four coupled-basin. Six of the eight survivors were nonlinear. The four rejected T2 equations had an insulin ordering contradiction giving a worst-observation error bound of 61.67 pmol/L. The eight surviving formulas went to the staged fitter with the same two-start, 1,000-evaluation ceiling per slot. Two T2 fits from the 20B-repaired graph returned nonnegative sampled predictions with training NMSEs of 0.854 and 0.787. The other two T2 slots yielded no verified feasible parameter vector in this search. The four basin fits reached training NMSEs of 0.430–1.068 with zero negative downstream-depth samples. This fitting replay uses the original sixteen T2 training events and six basin training events, separate from the cold run's development split. It measures trainability and keeps validation closed.

The first fitting-interface check uncovered a public constraint lost in translation: the older bounds reader recognized a “Target channels” list, whereas the basin prompt states its depth target and nonnegative storage in prose. The integration binds the reviewed statements to that public release and passes the depth bound to the constrained fitter. With the old reader all four fitted basin trajectories crossed below zero on at least one event. The corrected fits used the same formulas and budgets. Path preservation alone still cannot establish water balance or biological interpretation. [Staged graph and equation checks](../output/staged-shape-replay-20261211-r2/summary.json) · [Constrained training fits](../output/staged-shape-training-fit-20261211-r2/summary.json)

[Trajectory plots, equations and candidate decisions](../output/pathway-construction-rehearsal-20261211-r2/REPORT.html)

## Reproduction and scope

The new configuration selects the integrated branch of the public runner. The v1 profile remains available. To reproduce an older frozen export with its original numerical evaluator, use its recorded commit or tag.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.run_public_freeze_rehearsal --config configs/pathway_construction_rehearsal_v2.json --root output/pathway-construction-rehearsal-20261211-r2
.venv/bin/python -m scripts.report_pathway_rehearsal --root output/pathway-construction-rehearsal-20261211-r2
.venv/bin/python -m scripts.replay_staged_shape_bridge --root output/staged-shape-replay-20261211-r2
.venv/bin/python -m scripts.fit_staged_shape_bridge --replay output/staged-shape-replay-20261211-r2 --root output/staged-shape-training-fit-20261211-r2 --workers 4
```

The report's archived replay needs the original local December 6 receipts. The staged replay needs the registered historical training intake and graph archive. Raw evidence, fitted models and plots stay in local experiment outputs. Construction in this run used no new LLM calls or hand-chosen equations. The cold protocol still has a limited variable inventory, equation vocabulary and shared memory initialization. It checks sign on sampled forecasts; it has no general proof of nonnegativity or biological interpretation. The staged typed-inventory path supports hypotheses the cold branch cannot express, including algebraic disposal. A complete production freeze still needs a prospective end-to-end selection policy across these hypotheses.

## Fitted response direction in revision

The staged public runner can now use a fitted mechanism failure to choose the next equation edit. It can start from the public packet or resume from the original fitting receipts. This training-only mode stops after confirming or declining a repair. Its verdict covers the reviewed directions, tested public pathways and sampled forecast criteria. A prospective pipeline freeze still requires selecting and exporting a final model.

1. Construct the staged pathways, run the existing pre-fit screens, fit the equations and recheck their effective routes. Among the first fits with intact routes and finite, in-domain fitting trajectories, take the one with lowest fitting NMSE. The earlier diagnosis-guided shape edits participate in this pool.
2. Audit the fitted model on the diagnosis schedules. Use only directional interpretations already reviewed against the public specification. Compute the leading local response of the executable equations with the other supplied signals held fixed. For an assigned memory, also isolate the effect passing through that memory by comparing with the memory held fixed. A faster direct route can mask the memory's sign. A vanishing or numerically unresolved effect cannot establish a positive response. The sign convention has a human-reviewed scientific basis. Reusing it in construction means it cannot serve as independent evidence of recovery.
3. Try the shortest failing route for which a repair is implemented. The current repair supports an observed receiving equation driven by supplied signals with one direct level term for the source. It holds the other equations fixed. Compare the original structure with its coefficients unrestricted and with the direct gain constrained to the reviewed half-line, including zero. Consider one added supplied level, square or product, and one removable term. The deletion option was introduced after the fitting-event pilot found that additions could produce zero gain. The algorithm chooses the specific terms using alternating halves of the fitting events, preferring a live gain on both halves and then lower held-out interval error. Both selected supports go through the same public admission screens.
4. For each support, the whole-system forecast is affine in the edited coefficients under these restrictions. Use unit-coefficient rollouts to construct the joint least-squares problem over all targets and fitting events. If the unconstrained gain violates the half-line, solve on its boundary. Recheck the result with the original simulator and audit the fitted paths. This solves the bounded coefficient problem for identifiable supports and the fixed downstream equations.
5. Lock the choice before scoring confirmation. Eligibility requires live public routes, passing reviewed directions, finite and in-domain forecasts, mean NMSE at most 0.10, preservation of successful trajectory features, and at most 0.01 mean NMSE increase per target relative to the parent. Within the eligible diagnosis panel's 0.01 margin, prefer fewer coefficients. The separate diagnostic illustration prioritizes the targeted direction and can never advance an ineligible model. If confirmation fails, the algorithm abstains.

### T2-easy development result

Eight training events supplied the coefficients, four guided diagnosis and four confirmed the locked decision. These confirmation events have appeared in earlier development experiments. The run read neither public validation nor blind test trajectories. Fresh construction and continuation from the archived eight-event fits produced identical models, predictions and decisions.

| Glucose equation | Effect of a 90 g meal, mg/kg | Fitting NMSE | Diagnosis NMSE | Confirmation NMSE |
| --- | ---: | ---: | ---: | ---: |
| Original | −22.64 | 0.04452 | 0.16688 | 0.10824 |
| Same terms, unrestricted refit | −22.64 | 0.04452 | 0.16688 | 0.10824 |
| Same terms, nonnegative meal gain | 0 | 0.04645 | 0.16676 | 0.11943 |
| Remove the term driven by changes in supplied EGP | +44.15 | 0.06324 | 0.17768 | 0.15567 |
| Add the level of supplied EGP | 0 | 0.03825 | 0.15080 | 0.07075 |

These equations integrate a single meal-rate term in the glucose equation. Holding initial conditions and the other supplied inputs fixed makes the final difference exactly the fitted gain times the dose. Removing the EGP-change term gave positive estimates on both fitting folds and kept all three structural routes in the joint fit. On confirmation it improved ten glucose shape checks and lost none, yet glucose NMSE increased by 0.13554. It also lost the previously correct terminal glucose level on diagnosis event `train_005`. Adding the EGP level lowered confirmation error and erased the direct meal path. Every candidate retained the parent's adverse delayed insulin-to-disposal contribution, even though the total response starts positive. The controller accepted zero candidates. [Training trajectories, fitted equations and directional evidence](../output/pathway-direction-repair-20261211/REPORT.html)

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.run_public_freeze_rehearsal --direction-repair --task t2-easy \
  --config configs/pathway_construction_rehearsal_v2.json --root output/pathway-direction-repair-cold-20261211
.venv/bin/python -m scripts.run_public_freeze_rehearsal --task t2-easy \
  --direction-repair-from output/pathway-construction-rehearsal-20261211-r2 --root output/pathway-direction-repair-20261211
.venv/bin/python -m scripts.report_fitted_direction_repair --root output/pathway-direction-repair-20261211
```

## Which earlier T2 equations preserve the fitted pathways?

We replayed the exact fitted parameters and the full rosters of two staged T2-easy experiments. For each fit, we reproduced the per-target and aggregate training NMSE, the sampled nonnegativity check and the effective graph. We carried prior pointwise contradictions forward. The two reviewed directions are a positive local glucose response to a meal and a positive local disposal response to insulin through the assigned memory. The audit uses the compiled equations, including algebraic substitutions. It sums the contributions at the first possible derivative order and certifies a sign when that gain is constant and numerically resolved. A state-dependent gain or a cancellation at that order can leave the result unresolved.

| Archived T2 experiment | Formula slots | Verified fits | Passed pre-fit and fitted graph checks | Passed both directions among those | Also had training NMSE ≤0.10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| November matched graph comparison | 96 | 96 | 65 | 29 | 0 |
| December trajectory-informed formulas | 8 | 2 | 2 | 1 | 0 |

In November, 14 of the 96 slots already had a pointwise contradiction. Of the 82 remaining, 17 lost a required connection or failed the fitted graph checks. Of the 65 that reached the direction checks, 29 passed both, 29 failed and seven remained unresolved. The 29 include five equations with algebraic disposal and 24 with differential disposal. Both graph-generation methods contributed. In December, four of eight slots were excluded before fitting and two returned no feasible fitted vector. The two remaining fits used the same disposal equation form. Their coefficients gave opposite directions for both pathways. On the 90 g meal in `train_003`, holding the other supplied signals fixed and removing the meal from the same initial state changed the terminal glucose predictions by +0.163 and −0.154 mg/kg respectively (recorded meal minus zero meal).

The best training NMSE among the 29 November fits was 0.50856. On the 150 g training meal it predicted peak insulin of 302 pmol/L at minute 131. The observed peak was 583 pmol/L at minute 95. This error is visible in training even after both local directions pass. The 0.10 figure in the table is a training reference. Prospective forecast qualification uses separate events. Both archives used all 16 training events for fitting, and their inventories overlap. This replay used zero new fits or proposer calls and opened neither validation nor test. [Fitted equations, training curves and all slot decisions](../output/staged-direction-replay-20261211/REPORT.html)

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.audit_staged_directions --root output/staged-direction-replay-20261211
.venv/bin/python -m scripts.report_staged_directions --root output/staged-direction-replay-20261211
```

## Endpoint for freezing the integrated pipeline

The December 6 tag freezes the two-task forecast rehearsal under its original rules. The integrated pipeline has added reviewed public pathways, pre-fit contradictions, trajectory-informed equation proposals and fitted-direction checks. It still needs a prospective run that applies these components from public input through final export. Earlier validation scores and models fitted on all training events cannot establish that endpoint.

1. Register one bounded policy for T2-easy and CSTR-hard. Specify the allowed variable inventories (including algebraic and differential targets where permitted), equation families, equal fit budgets, training-only revision and stopping rules. Permit one targeted revision of the receiving equation or its assigned memory. Fix how the policy selects a model, retains indistinguishable hypotheses or abstains. Each task uses only its public requirements and the observations its contract permits.
2. Run the registered policy from scratch. Seal the candidate roster before validation selection, recheck public pathways and domains at the final fitted parameters, and export reproducible forecasts or an explicit abstention for each task. Verify that a clean run and a resumed run agree. Record coverage and forecast quality separately. Tag the policy and results before any blind scoring.

This sets a stopping point even when a task abstains. A claim that the method forecasts either benchmark successfully requires a qualifying forecast on that benchmark. Extending coverage to the rest of the suite is a separate evaluation.
