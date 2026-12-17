# When a fitted model can remain a hypothesis

December 17, 2026 · [Training results with equations and plots](../output/revision-rehearsal-20261217/REPORT.html) · [Clause decisions](PHASE_C_SPECIFICATION_REVISION.md) · [Orion’s delayed pathway study](PHASE_C_TRANSFER_PANEL.md)

## What unresolved means

The evidence can leave a scientific requirement open even when the optimization converges. Keep a declared requirement as a condition of the search. Keep an omitted requirement optional unless a matched comparison rules out independence. Never certify a scientific premise because one model happens to fit.

For a qualifying model, return its equations, initializers, fitted coefficients, assumptions and unconfirmed inputs. Keep every distinct qualifying model in the revised shortlist, ordered by state count, coefficient count and training NMSE. The decision file also maps each surviving reading to the compatible models in that shortlist. An empty list means no example qualified in this search. It does not exclude the reading.

When essential channel roles are missing, the initialization convention prevents the comparison, the data conflict under that convention, or the constructor cannot honor a restriction, abstain. Also abstain if all fitted models fail. A numerical abstention has no bearing on whether an interpretation is true.

## Training experiment

We used the existing deterministic public reader on the released prompt and training events for three tasks. Four synthetic systems entered with structured contracts. Construction received no saved model, fitted parameters, independent evaluator labels, validation observations, test observations or LLM replies. Benchmark names select files only. The existing reader and constructor have a limited vocabulary. These runs only test the supported roles and families.

1. Examine each external input and target. Assume causal dynamics with unique solutions, identical supplied prefixes apart from the tested input, and a shared initialization rule. Let ε be 0.01 times the pooled training standard deviation of the target, with a scale floor of 10⁻⁸. If independence forces identical predictions but two measured values differ by more than 2ε, at least one error exceeds ε. When the current input values agree too, a current-value-only effect is insufficient. Evidence for history does not determine a unique hidden state. If another supplied signal also changed, the comparison alone cannot force this response.
2. Pass necessary reachability requirements into the common mechanism-aware constructor. Preserve all original paths. Omit redundant additional demands when one required route already implies another. Recheck every required effect after fitting including its direction in the recorded comparison, fitted dependencies and numerical sensitivity to changing the input. A required response need not be a direct edge.
3. Compare two slots from the original constructor with two from the revised constructor. For an applicable delayed path between measured quantities, try a minimal graph with an uncentered nonnegative source, a consistently initialized lag and private upstream parameters. Reserve at most one slot if Orion’s recognizer accepts that path and the complete proposal passes the checks. This makes the diagnostic possible. It does not apply a source swap or authorize replacing an equation. When no slot is reserved and an unassigned mandatory input changes together with other signals, a high normalized difference can nominate an optional nested direct term. Preflight the whole child. The experiment does not compare every possible reading or perform a second equation search after fitting.
4. Lock both lists, then use the same public objective and seed 100. Each candidate has two starts with up to 100 search calls each and one continuation through Orion’s candidate recovery when requested. Its additional upper bound is 5,600 calls. Charge each search stage, and record sensitivity probes separately. Share exact duplicate fits across arms. Verify the actual graph, mechanism checks and replay independently.
5. Require the fitter to retain the candidate and reproduce the strongest recorded differences for each excluded reading with the correct sign and at most 2ε absolute error in the difference. A measurement that rules out two readings counts once in the report. The tolerance is a study choice. It is not a measured noise level. Seal decisions before comparing the fitted pathways with the independently reviewed public requirements.

The implementation tests hypothetical bans on each input-to-target response. It can add positive obligations. It does not silently overturn a public prohibition. Global prohibitions and isolated-system contracts require separate restricted construction and cause an abstention in this rehearsal. The five alternative readings are recorded for analysis. We did not run five different constructors per clause.

## Outcomes

| Task | Conditional models, original | Conditional models, revised | Lowest training NMSE, original → revised | Interpretation |
|---|---:|---:|---:|---|
| T2-easy | 0/2 | 0/2 | 0.01323 → 0.01308 | Two inputs unresolved. All three unique fits fail the positive meal response. |
| CSTR-hard | 0/2 | 0/2 | 0.00655 → 0.00655 | Identical proposals. One passed recovery but missed five strict difference limits. |
| T2-hard stress test | 0/2 | 0/2 | 0.11384 → 0.36494 | All four required effects inferred. The original shortlist fit better. |
| Linear control | 1/2 | 2/2 | <10⁻¹⁰ → <10⁻¹⁰ | Both revised graphs qualified. |
| Cascade control | 0/2 | 0/2 | 0.00202 → 0.00202 | All predicted directions correct. No settled fit. |
| Cooperative control | 0/2 | 0/2 | 0.02250 → 0.02265 | All predicted directions correct. No fit matched every magnitude. |
| Saturating control | 0/2 | 0/2 | 0.00385 → 0.00386 | All predicted directions correct. No fit matched every magnitude. |

The NMSE column includes diagnostic fits even if the model failed. Where a fit is unsettled, the recorded parameters need not be optimal. Of 28 placements there were 21 unique fits. The fitter retained two initially and five after recovery. Across unique fits, 18,762 search calls included 15,505 recovery calls. Both arms faced the same limits. Actual search calls including shared candidates were 11,727 and 11,828 respectively. One eligible delayed diagnostic entered every synthetic shortlist and T2-hard. This was a comparison of a package of changes with a width of two, so it cannot identify the contribution of each change separately.

On **T2-easy**, EGP and Gt also change between train_003 and train_015. The training difference in insulin at minute 44 was +15.99 pmol/L. The original product model predicted +11.60. Adding a direct infusion term to its insulin equation gave +12.06. Neither fit qualified. The direct coefficient multiplying meal rate in the plasma glucose equation was negative in all three unique fits. Independent review found the meal pathway present with the wrong local sign, while delayed insulin action passed. This is a fitted-equation failure under the signed requirement. The evidence does not identify the true direct infusion mechanism.

On **CSTR-hard**, the accepted numerical fit got the directions of all six temperature differences right. It matched one within 0.124 K. Errors ranged from 0.117 to 0.817 K for observed magnitudes of 15.64 to 25.78 K. The maximum mismatch corresponds to approximately 0.066 standard deviations per measurement under the two-error bound. This is a diagnostic calculation only. The decision still uses 0.01. A future study should separate the tolerance for excluding an impossible equality from the accuracy needed to recommend a useful approximation. Set both before running that study.

## Same targets, different evidence

We reused one linear control, withholding its input requirement in half of the cases and adding a measured signal that varied between events in half. This changed the available explanations while preserving every target trajectory.

| Input requirement | Other signal | Decision | Revised hypotheses |
|---|---|---|---:|
| Declared | Fixed | Required effect supported under the assumptions | 2 |
| Omitted | Fixed | Restored input → source. The declared delay already reaches the receiver. | 2 |
| Declared | Varies | Unresolved. Keep the declared requirement conditional. | 2 |
| Omitted | Varies | Unresolved. No new mandatory effect. | 1 |

These four conditions are a controlled example on one system, not an accuracy estimate on independent tasks.

## Implications for the shared pipeline

Orion’s [parallel training policy](PHASE_C_INTEGRATED_TRAINING.md) uses a different recovery budget and treats the quantitative comparison as a diagnostic. Keep its results separate. The concrete items to preserve from this rehearsal are the conditional reading attached to every model, the extra reachability checks on the fitted graph and the simple delayed candidate when eligible. The data-driven endpoint constraint should not eliminate more flexible parents merely because they route the same effect through a different intermediate.

For the next experiment, keep the logical exclusion rule fixed and independently register a forecast criterion. At a replay allowance of 0.1 training standard deviations per observation, the CSTR-hard candidate would match 6/6 of the same differences. The two T2 tasks would still have no numerically retained candidate. This calculation changes no selection. An unresolved scientific reading should not become an assertion of causality even if a model predicts accurately.

### What happens to an exported forecast

The [decision reader](../scripts/explain_integrated_decision.py) checks the sealed decision, intake, fit receipts and model digest. It attaches the actual fitted formula, input paths, conditional inferences, unconfirmed inputs and measured differences without rerunning selection. An abstention never supplies a model. An explicit conflict carries the evidence for review.

In Orion’s separate five engineering runs, the coupled basins and CSTR-easy selected models with unresolved input attribution. In CSTR-easy, jacket-feed temperature reaches the predicted temperature through a generated intermediate. In the basins, upstream inflow reaches downstream depth through upstream depth. These are descriptions of fitted hypotheses. Matching the observed trajectories does not establish that these are the only pathways. CSTR-hard and both T2 cases abstained. These five runs do not enter the two-arm comparison above.

## Reproduce

Run in the project environment. A fresh directory gives an independent run. Identical commands verify and resume completed candidates in an existing directory. The code and runtime hashes in the plan must match for a resume. The original local run used the fitter in candidate_fitting.py from Orion’s 92d4e440 with SHA-256 84388e005034043abba909c4ac5f99a1e149aed1ad7e1cc635a71b0836104a0d and its default options.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
run=output/revision-rehearsal-local
python -m scripts.run_revision_rehearsal --root "$run" --workers 5
python -m scripts.score_revision_rehearsal --root "$run" --review
python -m scripts.check_revision_uncertainty --root "$run/uncertainty"
python -m scripts.report_revision_rehearsal --root "$run"
```

Optionally add the separate integrated decisions to the report. The paths below reference the five existing training runs. Other directories containing completed integrated decisions can be used in their place.

```bash
python -m scripts.explain_integrated_decision --out "$run/integrated.json" output/orion-integration-20261217/engineering-*
python -m scripts.report_revision_rehearsal --root "$run"
```

The experiment writes an immutable plan, both candidate lists, one checkpoint per unique fit, conditional recommendations in selection.json, an independent review in review.json, the controlled comparison and a standalone HTML report. The completed run and its single-worker resume gave identical fit, selection and review digests.
