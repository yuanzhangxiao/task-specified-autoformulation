# Revising a fallible input requirement

[Training report](../output/specification-revision-20261216/REPORT.html) · [Prior interpretation study](PHASE_C_PUBLIC_INTERPRETATION.md) · [Vega's premises](VEGA_FALLIBLE_SPECIFICATIONS_HANDOFF.md) · [Orion's upstream alternatives](PHASE_C_UPSTREAM_RECOVERY.md)

## Question

Can observations reveal a mistake in an interpreted requirement before the mistake rules out every suitable model? This pilot treats a claim about one input's effect on the predictions as fallible. Input availability, the observed variables, the permitted initialization and the training partition stay fixed. We retain the original claim and propose a revision for review. No changes are made to public tasks, scoring or promotion.

The unit of analysis is **one input in one task**. We project the existing instruction to use that input onto effective behavior at the targets. The pilot does not edit several interacting clauses in a full natural-language specification. A requirement for a particular internal path would need its own consistency check.

### Generate five variants systematically

Hold time, context, initial data, other external inputs and supplied auxiliary histories fixed. Distinguish three classes of deterministic input-to-output maps.

- **Independent** means changing this input cannot change any target.
- **Current only** means some change is possible, but identical current values of this input always produce identical predictions under the conditions above.
- **History matters** means earlier differences can affect a target even after the input values coincide. An observed differential state can itself carry memory. An additional latent state is not implied.

| Operation | Hypothesis or readings supplied | Example proposal when history is necessary |
| --- | --- | --- |
| Reference | Require some response, allowing either form | Keep the requirement and record the history constraint |
| Incomplete | Leave use unspecified | Add a required response |
| Incorrect | Prohibit any response | Withdraw the prohibition and require a response |
| Over-restrictive | Require a current-only response | Relax the current-only restriction |
| Ambiguous | Offer current-only and history-dependent readings separately | Retain the history-dependent reading |

The names describe the operation on the reference. They are **not ground truth labels**. For instance, the current-only alternative can be adequate elsewhere. The ambiguous and reference versions have the same union of possibilities. The former asks whether the alternatives can be distinguished. The decision code receives only a typed clause and the evidence. It never receives the operation name, expected answer or benchmark identity.

## Evidence and actions

For a matched pair \(j,k\), let \(d=y_j(t)-y_k(t)\). Any model forced to give the same prediction at this time incurs a maximum absolute error of at least \(|d|/2\) on the pair. This follows from the triangle inequality. With an allowed absolute residual \(\epsilon_y\) for each observation, reject equality only when \(|d|>2\epsilon_y\). A strict comparison protects the boundary. We use exact rational comparisons of the supplied finite numbers for this step.

1. Check every target and all pairs of training events with identical clocks, context, observed starts and other input schedules. The tested input must change between the runs. For a deduction all supplied auxiliary histories must also agree through the time in question. Equal samples imply equal supplied paths under the declared interpolation convention.
2. Check the shared-start premise. The rule assumes deterministic, causal, unique predictions from shared parameters and common hidden preparation or a shared map of equal initial data. Unknown or separately estimated hidden starts block deductions. Contradictory measurements before any supplied signal differs trigger review of the data or initialization.
3. Evaluate independence after the input first differs. Evaluate current-only dependence when its value coincides again. Save the strongest qualifying pair for each target and restriction. If \(E\) is the set of excluded classes, replace each reading \(R\) by \(R\setminus E\). Discard empty readings and keep every surviving alternative. If none survives, propose the full remaining set of classes, preserving the rejected clause in the record. A surviving reading has passed a necessary check. Existence of an adequate ODE remains open.
4. Seal deductions before opening any fitted model. For each eligible upstream fit, a predicted pair difference \(\hat d\) must satisfy \(|\hat d-d|\leq 2\epsilon_y\) to have a chance of meeting the pointwise tolerance. Missing this bound diagnoses a particular fit. It cannot refute the family.
5. Separately, use the existing training-only [input revision procedure](PHASE_C_INPUT_ROUTES.md) on every eligible parent with one omitted external input. Locate the receiving equation from unexplained differences. Fit the direct, exponentially filtered and combined additions, keeping parent parameters fixed. Recheck the original requirements, paired errors, other events and the neutral-input replay. Keep all passing alternatives and record parents that already explain the contrast. Each receipt binds the complete graph, initialization rules, formula, fitted parameter names and values, and training reference. This follows Orion’s advice to preserve upstream alternatives. The pilot does not run Orion’s separate delayed-transfer optimizer.

**Confidence is attached to each claim.** A conditional deduction rules out a class under the stated assumptions. Numerical support suggests testing a particular change when a fitted alternative recovers the contrast. Unresolved means there is insufficient evidence to decide. Multiple successful fits on the same events do not supply independent evidence. No fit can upgrade a numerical suggestion to a proof. These labels are evidence categories, not calibrated probabilities.

### Cost

For \(n\) trajectories on a common grid of length \(L\), \(p\) external inputs, \(a\) supplied auxiliaries and \(q\) targets, the paired scan costs \(O(n^2 p L(p+a+q))\) operations with fixed-precision observations and fixed context size. The five decisions reuse that scan. Pair lists require at most quadratic space per input. This bound excludes fitting. The separate replay tries at most three forms per qualifying parent with up to 100 residual evaluations per form.

## December 16 training results

The original construction interpreter supported 11 of 28 released variants. Its other 17 abstentions remain outside this pilot. The analysis covered 19 input obligations and 95 generated clauses. **Three inputs** in CSTR-hard had identifying pairs, yielding 15 conditional decisions across the five variants. The other 80 clause decisions remained unresolved. There were no isolated pairs for the other tasks at the tested tolerances. The two coupled basin variants had no matched schedules. Elsewhere auxiliary signals changed. The three inputs share one task, and the five variants per input reuse observations. This is a small diagnostic study, not an accuracy estimate across 95 independent cases.

### One actual interpreter error, two different kinds of evidence

We also verified and replayed the input fields of the saved December 12 single-call 20B interpreter. The remaining fields, including preparation, came from the established construction protocol. Of 19 fields, 15 required input use, three prohibited it and one was unclear. The three prohibitions came from just two distinct replies.

- **CSTR-hard.** Reply `p02` forbade feed concentration \(C_f\). In `train_001` and `train_002` only this input differed. At time 25 both values were 1.0, but reactor temperatures were 376.791 and 354.211 K. The earlier input difference must be allowed to matter. For this pair, equality forces at least 11.290 K error on one event. The result leaves the physical mechanism open.
- **T2-easy.** Reply `p16` prohibited administered insulin and was reused for both variants. The infusion pair also changed supplied EGP and tissue glucose. The data do not identify an obligatory direct pathway. On four canonical and four perturbed upstream fits the combined immediate and filtered addition passed every existing training guard. Neither component alone passed on any of the eight. On the canonical variant the observed insulin difference at minute 44 was 15.992 pmol/L. The four predictions moved from −0.043 to −0.011 before revision to 15.459–15.952 after revision. This is a hypothesis for review.
- **CSTR-easy.** Reply `p01` was unclear about jacket-feed temperature. Supplied auxiliary signals changed. The eligible parent with a missing explicit route already accounted for the measured contrast. The analysis leaves the interpretation open.

| CSTR-hard input | Largest observed difference once current values agree | Unavoidable absolute error under current-only response |
| --- | ---: | ---: |
| Feed concentration | 22.580 K | 11.290 K |
| Feed temperature | 15.644 K | 7.822 K |
| Jacket-feed temperature | 25.515 K | 12.757 K |

The primary pilot tolerance is 0.01 times each target's pooled training standard deviation. It is an experimental sensitivity setting, separate from existing admission criteria. The same classes were excluded at 0.1 and 0.5 standard deviations. All 20 eligible CSTR-hard parents got the directions right. The number meeting all six necessary difference bounds was 0, 11 and 20 respectively. This illustrates why failing to fit a magnitude does not invalidate a hypothesis about which input matters.

The archived pool contains 248 parents. Prior checks blocked 119, 120 already had routes for all inputs and nine had one missing route. We refitted 24 edits of eight parents and retained the ninth as already explaining the contrast. The parent search had access to the original contract. This is a replay after fitting, not a blind construction experiment under 95 alternative prompts. We used no held-out trajectories or new LLM calls.

## Reproduction

From the checkout with the project environment active, run the data-only study in a new output folder.

```bash
PYTHONPATH=src:. python -m scripts.run_specification_revision --observations-only --root output/specification-observations
```

With the archived training fits and interpreter receipts available, run the full study and render the [report](../output/specification-revision-20261216/REPORT.html).

```bash
PYTHONPATH=src:. python -m scripts.run_specification_revision --source output/input-routes-20261212-final --replies output/public-interpretation-20b-20261212
PYTHONPATH=src:. python -m scripts.report_specification_revision
```

The runner verifies upstream identities and reuses sealed task and branch checkpoints. Use a new root after changing the code, inputs or experiment mode. The report contains plots, the saved disagreements, the five decisions per input and links to the machine-readable audit. The next evaluation should withhold the interpretation during candidate generation and exercise several interacting clauses, including genuinely irrelevant inputs.
