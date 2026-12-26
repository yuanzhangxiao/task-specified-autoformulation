# Nine-system transfer pilot

26 December 2026. Companion to [efficient assessment](PHASE_C_EFFICIENT_ASSESSMENT.md).

**Decision.** Retain the common constructor for the next comparison. Resolve the export inconsistency and the gap between graph reachability and scientific meaning before freezing the integrated pipeline. All nine full training sets yielded equations. Seven systems had complete forecasts for the two held-out halves and beat both controls on mean error. The remaining two account for all 24 missing predictions. See the [results table](#results-after-sealing-all-predictions) and [mechanism audit](#which-fitted-mechanisms-held-up).

## Scope fixed before scoring

Orion reviewed benchmark expansion v2.1 and ran the registered deterministic model builder with its existing budget. The local PLAN.md and AUDIT_PLAN.md set the primary comparison and diagnostics before forecasts. This document records an additional descriptive check after construction had begun and before the forecast batch was scored.

The population consists of all nine clean, named, hard canonical systems from `f503d9fc`. Each task supplies one formal interpretation and 16 training events of 601 knots. The review used the public design, including system names. The numerical engine receives the public training task, canonical numerical channel names and the supplied interpretation. No new LLM calls, trajectory-specific edits or system-specific rules. No validation, test, private schedules, hidden trajectories, or noisy evaluation.

- Fit the model from scratch to all 16 events and replay it on the same schedules. This is reconstruction.
- Fit even positions and forecast odd positions, then reverse. This is a training robustness test. Start positions are zero-based. Every event appears once in each comparison. The two halves can contain different information.
- Compare with a fitted linear model using filtered signals and with persistence of the initial value. Use the same fit events and measured starts in each arm. Scale errors on the 600 subsequent samples by the fitting population SD per target including starts, then average squared errors over times, targets, events and systems in turn. One missing forecast withholds the corresponding mean. Give counts, mark any common-subset comparisons and distinguish primary curves from fallbacks. No fit selects a model on its omitted observations.

## Additional check on the full training replay

For every requirement, use the strongest already recorded training contrast from [the independent check](../scripts/efficient_assessment/witnesses.py). The selection uses measured signals only. Rank witnesses by their minimum unavoidable absolute error in units of the observed target SD. The packet roster digest is `3f3b30a700fbf5abc59353caf676e3a0ace42c0f611753fb4eca2691180af9c3`. The recorded evidence file digest is `7155a06497d215fd60905f6741ef10f74e16bbd517728e56dc4fb2ad5dacf627`.

Compare each measured difference to the forecast difference at its original time. In the order reversal check, compare **both** extrema of the measured difference at the original times within the interval of common forcing. Count strict sign agreement at all of those times. Report amplitudes separately. A small correct sign can hide a large magnitude error. Withhold a model-level comparison if either forecast is missing, replaced by a fallback or belongs to a different model. Report unresolved clauses separately. The support calculation and the replay comparison answer different questions.

This is a descriptive diagnostic on a previously inspected training design. It changes neither the models nor the decision rule. It does not establish that the fitted internal mechanism is unique, that its scientific interpretation is right, or that the same relation generalizes.

## Interpreting the new systems

The roster comprises nine systems with seven groups for a related-systems sensitivity analysis. A1/A5 and A2/A4 have related laws. A1–A6 also share the same general experiment design. All but the two-output binocular-rivalry task ask the construction interface for a delayed route. This is useful transfer across different response dynamics. It is a narrow test of whether a new specification can be expressed. The pilot assumes a formal reading, so it does not establish reliability of free-text interpretation.

The [independent assessment](../scripts/efficient_assessment/transfer.py) could build compliant and competing equations for eight systems. Its grammar cannot compile cycles between observed outputs. This leaves A7 without that comparison. It does not prevent the separate forecasting engine from modeling A7.

For known measured starts, identical hidden preparation, accurate inputs, deterministic common dynamics and unique solutions, the recorded matched comparisons support 19 of 22 formal requirements and all the clauses together in 7 of 9 systems. These are conditional deductions, not empirical posterior probabilities. The experiment reports the maximum per-reading error below which each comparison forces its conclusion.

1. **Glycolysis.** The 16-event design contains two rows (13 and 14, counting from one) with common supply from time 24 through 63.8. The difference in ADP changes from −0.66362 at 24 to +0.56964 at 27.8. With a single scalar output carrying all the memory, both solutions would have to coincide after meeting. Any model of that class misses one of the four endpoint samples by at least 0.28482. A separate dynamic quantity is indicated. These observations do not tell us its physical identity. In the reduced diagnostic the competing model had slightly lower omitted NMSE (0.196 vs 0.204), illustrating why just choosing the lowest mean error can give the wrong mechanistic conclusion.
2. **Binocular rivalry.** Half A permits a matched comparison isolating memory of the right input. Half B permits one for the left input. Each supports three of six requirements. Pooling supports four. The two cross-target pathways remain unresolved. Changing the starting value of either output affects the other at fixed inputs, but initial dependence alone does not establish ongoing inhibition. Also, neither alternating half preserves either of the complete two-input factorial experiments in the 16-event set.
3. **Chemotaxis.** The supplied input has a detectable effect and the response contains memory. The algebra of those matched observations does not require a separate hidden dynamic state. No observed order reversal means this particular check is silent on that stronger claim.

Our diagnostic evaluates one fixed, small family of rival equations separately from the production forecast. Its numerical comparison uses its own fitting scale. Sign warnings in A8 and chemotaxis further qualify the reduced comparison. The main pilot below uses one normalization across all three arms.

## Review of the benchmark implementation

The independent pilot confirmed the public packet digests for all nine training problems against the v2.1 return. Its review of the shape scorer used invented inputs only. A negative vertical shift can preserve every checked feature while violating the sign and initial-observation requirements. Also, numeric conversion can hide a Boolean inside an otherwise numeric sequence. A complete interface should validate the event roster, times, channel names, numeric types, finiteness, starts and sign domains before scoring a shape. The [independent checker](../scripts/efficient_assessment/pilot_check.py) does this for the present protocol without changing the official scorer.

Keep the current two-input task. Introduce a different stimulus range separately if the benchmark team wants a stronger nonlinear challenge. Keep the primary comparison training-selected, with distinct rules for historical baselines that require a validation budget. Use fresh, independently held schedules for any blind evaluation. The 136 expansion conditions include 37 clean cases, 81 noisy versions and 18 cases with sparse observations. This pilot examined exactly nine of the clean cases. Test the sparse adapter, noise model and the distinction between interpretations separately. A task that really needs only the measured state would also test whether the constructor adds unnecessary memory.


## Results after sealing all predictions

**The procedure built equations from scratch on all nine full training sets. It did not establish that all nine equations satisfied the scientific prose.** On the other training halves it improved the mean error over the two controls in each of the seven complete systems. Two systems had missing forecasts.

| System | Full fit | Full linear | Omitted forecasts | Omitted pipeline | Omitted linear | Omitted persistence | Events lower than linear |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 Glycolysis | 0.08792 | 0.1119 | 16/16 | 0.08991 | 0.1688 | 1.114 | 15/16 |
| A2 CIMA reaction | 0.04010 | 0.2274 | 16/16 | 0.04125 | 0.3515 | 1.131 | 16/16 |
| A3 Josephson junction | 0.10965 | 0.4108 | 16/16 | 0.32207 | 14.4270 | 15.434 | 16/16 |
| A4 Respiration | 0.20435 | 0.2249 | 16/16 | 0.25055 | 0.3231 | 1.072 | 12/16 |
| A5 Schnakenberg reaction | 0.00291 | 0.00816 | 16/16 | 0.00311 | 0.1363 | 1.318 | 16/16 |
| A6 Laser | 0.00370 | 0.05017 | 16/16 | 0.01285 | 0.09237 | 1.263 | 16/16 |
| A7 Binocular rivalry | 0.04552 | 0.00159 | 16/16 | 0.07506 | 0.09113 | 1.538 | 2/16 |
| A8 Epidemic | 1.02419 | 0.3984 | 0/16 | — | 0.5452 | 1.689 | — |
| Chemotaxis | 1.16125 | 0.4214 | 8/16 | — | 0.9849 | 1.314 | 0/8 |
| Nine-system mean | 0.29773 | 0.20608 | 120/144 | — | 1.90225 | 2.87490 | — |

The last column counts strict wins among paired events. All eight chemotaxis predictions were the numerical reference itself, tied to the linear control at mean NMSE 1.52829 on that half. Their full-system mean is withheld. The linear and persistence means in the table use every available control prediction, including curves that violated signs. The pipeline never filled a missing event with a baseline.

- **Full data.** Nine full models, 144/144 numerical replays, all paths represented and all nine scientific verdicts unresolved in the original pipeline. Five equations expanded during revision, three fits changed coefficients and one original parent remained. The pipeline improved on linear in six systems, on persistence in eight. The median of the nine system means was 0.08792 against 0.22488 for linear. The worse overall mean reflects large errors in A8 and chemotaxis.
- **Complete paired comparisons.** A1–A7 contributed 112 omitted forecasts with represented paths. The pipeline averaged 0.11354, linear 2.22717 and persistence 3.26733. The pipeline won 93/112 event comparisons with linear. A3 dominates the numerical gap. In the two shifted-start A3 events, linear errors exceeded 107. Omitting A3 only as a sensitivity analysis gives 0.07879 vs 0.19387 across the other six complete systems. Conversely, A7's lower mean depends entirely on the two shifted starts. Linear won each of the other 14 omitted events.
- **Other denominators.** Including the eight chemotaxis ties, the 120 paired events averaged 0.20786 vs 2.18058. This is an event-weighted comparison that omits a system and half of another. Grouping related laws first gives 0.35885 vs 0.22408 on seven groups for full fitting, and 0.12048 vs 3.02006 on five complete groups for omissions. None of these is a nine-system forecast estimate for the pipeline.
- **Validity.** No issued pipeline forecast changed the measured start or violated a declared sign on the sampled grid. Linear violated a sign on 19 full replays and 18 omitted events, all on A8 or chemotaxis. All raw control scores remain visible.

### Why 24 forecasts were missing

Both A8 half fits and chemotaxis fit B selected a numerical response reference. Their preliminary prediction logic used persistence on 8/8, 8/8 and 4/8 fitting events respectively after domain violations. The [frozen assembler](../scripts/shape_screen/assemble.py) then tried to reproduce every fitting row using the first model alone. It could not export any of the three fits, preventing issuance for 24 scheduled events. These are operational failures. No healthy model is implied by the existence of a backup. No method was changed or given a second chance on those events.

### Which fitted mechanisms held up?

The predeclared replay comparison got the direction right on all 12 single contrasts and both signs right on 6/7 order reversals. The linear control matched 12/12 and 4/7. These 19 contrasts are the strongest available examples for the supported clauses. Three clauses have no witness. The comparison is silent on those three. Single-event amplitude, a specified inhibition sign and exclusive mediation need separate checks.

- **Josephson junction.** The measured voltage difference went from +0.52287 to −0.17562. The full fit gave +0.528 and +0.00633 at those same times. Both methods missed the second sign.
- **Epidemic.** The strongest input difference elicited +0.10942 in infectious fraction. The fitted response was +0.01026. It matched both signs of a separate reversal, but its positive difference was only +0.000084 vs +0.03006. The prose requires transmission to pass through incubation. The fitted infectious-fraction derivative nevertheless had a direct contact-level coefficient of +0.00373027. A delayed route existed alongside this bypass.
- **Chemotaxis.** The largest input contrast gave +0.98690 vs +0.13325 fitted. Across the ten matched input pairs with a common final segment, the fitted sign at the largest measured difference in that segment was wrong in seven. This broader planned comparison asks a different question from the single strongest contrast.
- **Binocular rivalry.** The rate of the left percept has partial derivative +0.15747 with respect to the right percept. The reverse derivative is −1.25910. The task requires mutual inhibition. At time 1, lowering only the right start at identical stimuli (training event 10 minus 7) raised the observed left percept by 0.005085, while the model lowered it by 0.000237. The graph contains both arrows but one acts oppositely. This is evidence against the fitted realization. It does not refute the scientific request.

Across the nine selected state equations, the 16 fitted memory variables had no dependence on an observed target in their rate equations. In A2, for instance, the requested evolving inhibitor should respond to iodide. Both fitted memory equations respond to the supplied feed rate instead. This is a descriptive reading of the selected coordinates. It is neither an identification theorem about physical states nor proof that no other representation fits.

### A bound on an equation class

Orion additionally asked how well a single affine system could possibly recover these 16 training responses. Group by observed starts, initial commands and fixed covariates. At each post-start sample, a causal affine prediction across events in a group lies in the span of a constant and all supplied input columns up to that time. Projection onto that span permits different coefficients at every time and in every group, relaxing ODE consistency. The sum of squared orthogonal residuals gives a lower bound under shared preparation and piecewise-linear inputs. The result does not apply to arbitrary nonlinear dynamics, free event-specific hidden starts, or the union of two different half fits.

Orion computed the residual energy using exact rational arithmetic on the recorded binary inputs. A second implementation used exact row reduction and numerical orthogonal projection. Every rank agreed and target NMSE bounds differed by less than 6 × 10⁻¹⁷. A8's lower bound of 0.03190 is far below the selected affine model's 1.02419. It cannot establish that the whole gap is due to linearity or that the bound is attainable. The chemotaxis model already contains a nonlinear term.

## Decision before an integrated freeze

1. Preserve the original results. Make a future export replay exactly the procedure that generated the forecasts. Keep non-issuance, a numerical fallback and a single scientific equation distinct.
2. Test additional general graph predicates for sign, necessary mediation and feedback, only when the formal task calls for them. Check removal of the mediator for exclusive routes and distinguish formal support from reproduction of the response magnitude.
3. Use a bounded training-only comparison of refitting and graph revision under the same budgets on all nine cases. Include the strong cases as regression controls. The present run provides no basis to tune on future evaluation outcomes.

## Reproduction

Local working folders are `output/efficient-assessment-20261226` and `output/orion-expansion-pilot-20261226`. The pilot plans, executable reproduction instructions, equation exports, review, curves, raw records and source are in the accompanying local study bundle. They require access to the corresponding inputs and repository. Generated outputs are not tracked in Git.

- Registered construction revision `528de3e0ba0edaa6f777313ca339d9b82367ad38`. The engine identity covered 2,991 registered files.
- 27 fit attempts, 24 verified archives and three recorded failures. 9,435.01 worker CPU seconds. The revision records of the 24 complete exports count 413 attempts, 978 audits and 9,923 objective calls. The macOS timer could not read a system clock parameter after the workers finished. A separate collector checked each completion receipt, the registered code identities and the first complete timing log, retaining the three actual export stops.
- Issuance digest `102c367427bcd0d11027d4d93ddfc4bf1a964a709218157801a9d083908e9408`. Score digest `d68d9d1d8be3909097855e1e1252a263498316d50c40f1f8c5802858dabc878b`.
- The raw-byte pins below differ from the internal checksums. They bind the original public intake and the complete row index. The independent audit checked 288 event records across three methods, including the 24 explicit absences. Repeating it produced the same digest `2f30b2f1e7b129ce35c6628e0605a72ced9ee0a082a8fcc4f2b0da877f0b9265`.

~~~bash
export PYTHONPATH=src:. PYTHONHASHSEED=0
source_dir=output/orion-expansion-pilot-20261226
dest=output/efficient-assessment-20261226
packet=3f3b30a700fbf5abc59353caf676e3a0ace42c0f611753fb4eca2691180af9c3
rows=3c50247ace2c42715f24eb4a673435a1db0d83afc6c75f2a194d660791114c0f
python -m scripts.efficient_assessment.transfer "$source_dir" "$packet" "$dest/intake"
python -m scripts.efficient_assessment.witnesses "$source_dir" "$packet" "$dest/witnesses"
python -m scripts.efficient_assessment.pilot_check "$source_dir" "$packet" "$rows" "$dest/verified"
~~~

These commands check the previous pilot. For a newly generated roster, supply its new external pins. To avoid mixing runs, use a separate output directory.
