# Interpreting public requirements before equation search

December 13, 2026 · [Report and trajectories](../output/role-constraints-20261213/REPORT.html) · [Previous comparison](PHASE_C_PUBLIC_INTERPRETATION.md) · [Selected training models](../output/role-constraints-20261213/training_models.json)

**All eight requested variants reached fitting.** Four gained a verified forecast. The four T2-hard variants stopped at training checks. Every one of the 16 previous forecasts reproduced exactly. Across the 28 development variants, 20 now have verified forecasts, four have a contract with no qualifying fit, and four still lack an executable interpretation.

A verified forecast is a training winner that passes the independent mechanism checks and a numerical validation replay. Validation NMSE is reported without a cutoff. The test partition stayed closed. Several variants share the same specification, schedules or measurements.

## What does a correct interpretation require?

Keep three decisions separate.

1. **What the text says.** Identify the supplied inputs, observed quantities, required relationships, prohibitions and rules for initialization. The experiment interprets an instruction to use the supplied inputs as requiring every listed external input, subject to explicit exclusions.
2. **What the words refer to.** Bind each role to a declared channel or an explicitly required quantity that must be generated. Reject contradictions. Abstain when there is no unique assignment for the supported representation.
3. **Which model to try.** Leave unspecified dependencies open. An input-use requirement does not assign an equation. A supplied baseline-like rate suggests trying an additive decomposition. That decomposition is a modeling assumption. A failure to supply it can prevent the current constructor from running even when the text is understood.

For example, the named hard T2 task mentions how insulin regulates disposal. Insulin is the regulator, glucose mass is the quantity being depleted, and the total disposal rate is absent from the measured targets. A model has to represent this quantity internally. Routing insulin to glucose without representing the required disposal mechanism loses that distinction. The separate input-use instruction leaves the destination of administered insulin open. Training responses can test proposed choices without turning one into an extra textual requirement.

The disconnected storage task explicitly rules out transfer and says which local input drives the observed level. It supplies fixed quantities for two locations. The model needs the local area to convert volume to depth. Matching location tokens is a convention for binding identifiers. If several areas have the same location tag, this interpreter abstains. It never breaks a tie by the order of columns.

### How the experiment works

- Reuse the earlier deterministic interpreter first. On abstention, read the channel groups and descriptions from the public packet. The new interpreter does not inspect measured values, release identifiers, fitted models or reviewed mappings.
- Match explicit symbols and unique noun phrases to channel groups. Distinguish an ordinary influence from an explicit delay. For a delayed removal, enumerate the product of possible regulators, removal endpoints, affected stocks and supplied baseline terms. Require distinct roles, respect explicit symbols and keep a measured endpoint whenever supplied. If the rate is unmeasured, allow an internal rate. Accept only one binding. Multiple baseline options cause the current constructor to abstain.
- For an isolated store, require explicit evidence of local supply, disconnection, no transfer, nonnegative storage, threshold behavior and an available initial observation. Validate the local geometry against the public channel names. These conditions define what the current implementation supports.
- Compile the constraints, then use the unchanged equation search, fitter and revision policy. The primary budget permits up to 24 parents per variant with two starts sharing 1,000 residual evaluations per parent. The storage library has six alternatives. For each parent, prefer a smaller passing edit. Rank eligible candidates by training NMSE. Lock all choices before independent review and validation.
- Check all old candidates and ranks against the earlier receipts. Compare effective winning equations with the independent specifications. Never switch to a runner-up after review.

This is a controlled grammar developed with the previous failures in view. It has no new tests of benchmark identity or channel constants such as a prescribed glucose or inflow name. It does encode concepts such as delayed removal and threshold storage, particular wording patterns, and naming conventions. Tests cover renamed symbols, reordered channels, invented tasks, missing roles, duplicate choices and conflicting statements. Success on these variants does not establish general language understanding. Two anonymous transport balances and two nonlinear feedback tasks remain unsupported.

A practical boundary for using a rule is whether we can identify its textual evidence, describe a counterexample it must reject, and test it under renaming and changes of order. If that requires a growing list of exceptions, ask a language model for the meaning of the relevant phrase and supporting evidence. Check the proposed binding mechanically. If the specification genuinely leaves several equation designs open, carry the alternatives into construction. If the meaning of a mandatory requirement remains unresolved, report it rather than inventing the author's intent.

## What 20B actually read

The previous experiment used one request per distinct public packet with the full task, channel groups and numbered clauses. All 18 responses were structured correctly. Nine matched all independent fields. The earlier 17 abstentions originated in the deterministic interpreter.

The new ACES job 2529363 asked GPT-OSS-20B about the 12 still unresolved variants, which share eight distinct prompts. Each call retained the full text and channel names. One question per prompt asked about input use and initialization. Eleven more questions each highlighted one mechanism. All 19 responses passed schema validation. We merged disjoint answers without correcting them. The responses were compared independently and had no influence on training or selection.

| Exact agreement by distinct prompt | Single call | Staged 20B | Deterministic rules |
|---|---:|---:|---:|
| Six T2 variants and two disconnected basins | 0/4 | 0/4 | 4/4 |
| All 12 earlier abstentions | 3/8 | 3/8 | 4/8 |

The four focus prompts had **13 field disagreements before and eight after staging**. Input-use disagreements fell from two to zero, initialization stayed at one, and mechanism disagreements fell from ten to seven. The instructions and allowed options changed as well, so the contribution of splitting the call cannot be isolated.

| Public prompt | Staged 20B reading | What would be needed |
|---|---|---|
| Anonymous T2 easy | Identified both inputs, delayed removal and the measured rate. Omitted the affected stock. | Bind the sole stored quantity to that role. |
| Anonymous T2 hard | Identified the regulator as its own removal endpoint and assumed common hidden preparation. | Generate the unmeasured rate and retain the permitted causal initialization policy. |
| Named T2 hard | Represented a delayed influence on glucose. | Keep the intermediate disposal role and its separate baseline candidate. |
| Disconnected storage | Excluded the remote input and found the local inlet, target and threshold. Omitted area. | Bind the unique local area for the volume balance. |

Two prompts only required filling a missing field to agree with the rules. This observation is retrospective. A single clause can produce several field differences. The score includes implementation assumptions, so a field mismatch need not mean scientific misunderstanding. The three exact staged readings outside the focus group named requirements the constructor could not implement.

## Results with the same fitting and revision rules

| Development variants | Qualified parents including repairs | Validation NMSE of the training winner |
|---|---:|---:|
| Anonymous T2 easy, canonical | 10/24 | 0.012010 |
| Anonymous T2 easy, perturbed | 8/24 | 0.019455 |
| Anonymous T2 hard, canonical and perturbed | 0/48 | No selection |
| Named T2 hard, canonical and perturbed | 0/48 | No selection |
| Disconnected storage, clean | 6/6 | 0.00002772 |
| Disconnected storage, noisy | 6/6 | 0.00011529 |

The run reproduced all 352 previously evaluated parent records and all 16 earlier winners, including validation trajectories and scores. The 156 additional parents yielded 30 qualifying candidates. All 18 qualifying anonymous T2-easy candidates used a direct and a filtered response. For the minute 44 training contrast, the two winners predicted 15.87 and 15.40 against 15.99 and 15.19 pmol/L, respectively. Supplied auxiliaries also changed. The contrast does not establish a unique causal explanation.

**The T2-hard failure is downstream of reading the task.** Counting the first recorded failure per parent, 36 missed the intervention response, 35 exceeded the training mean error limit and 25 failed a domain check. All 36 with a failed intervention already used the input somewhere. The current revision step stopped there and proposed no repair. For example, anonymous canonical parent 11 predicted −5.10 pmol/L at minute 44 for a measured change of +15.99. The two training events were train_015 and train_003. No supplied auxiliary changed in this hard variant. This is a reason to reopen a fitted response even when the input already has a path. It is not evidence that all 36 can be repaired.

## Why the earlier seven term additions failed

The earlier 20B experiment allowed one transformation on an existing driver of a selected equation. All seven usable replies chose a hyperbolic tangent. The eighth response reached its token limit. We replayed the archived vectors, including the unchanged-equation refit and every event check deferred after an earlier rejection.

| Model | Passed the training safeguards |
|---|---:|
| Original equations and saved parameters | 7/7 |
| Same equations after another fit | 4/7 |
| Added term after another fit | 0/7 |

The new coefficient started at zero, so the original predictions remained attainable. Fitting minimized an aggregate objective and could move all coefficients. Each expanded fit lowered mean training NMSE relative to its original. The first rejection was an event regression twice, unresolved local direction three times and loss of the infusion contrast twice. Replaying the event checks separately revealed that **every expanded fit** exceeded the allowed error on at least one event and target. The limit was the larger of 1.1 times the incumbent event-target NMSE and 0.0001. All seven stopped before the 5% improvement requirement.

In canonical T2 easy the minute 44 insulin difference was +15.99 pmol/L. The original model predicted +15.86, the unchanged refit +35.87 and the expansion +35.56. Refitting accounts for most of the discrepancy here. In the perturbed T2 experiment, the added term used glucose in the **glucose** equation. The [earlier note](PHASE_C_PUBLIC_INTERPRETATION.md) has been corrected.

The direction check was conservative. For \(b x+a\tanh((x-\mu)/s)\), with a positive scale \(s\), the partial derivative lies between \(b\) and \(b+a/s\). Of the three unresolved cases, this interval was strictly positive twice and negative once. None cleared the separate event safeguard. No decisions changed.

### When would a family proposal help?

An evaluation-only example is the [device simulator](../src/autoformalism/benchmarks/phase_c_oracles.py), with terms \(a\tanh(bz_i)\tanh(cz_j)\) involving two states. Its forcing schedules can include sinusoids. The product of two saturating responses is outside the initial vocabulary and the single-driver extensions. The reactor simulator also uses concentration times an exponential in inverse temperature. Neither simulator was supplied to construction. A smaller approximate model can still forecast well.

A useful next experiment would first require a reproducible failure on training events after a matched refit. Then ask 20B to propose a family and its assumptions. Let the algorithm enumerate compatible variables and submodels, fit coefficients, and compare against both the unchanged fit and an equal-budget deterministic extension. Preserve earlier successful event responses and keep the original vector available. This experiment has not been run.

## Relation to Orion’s timing result

[Orion’s recovery study](../work/agent-comms/2026-12-12-orion-revision-recovery.md) concerns a different set of T2 models. Eleven of 13 locally qualified fits repeatedly peaked early on meals without infusion. Extra timing weight reduced the median error from 18.25 to 15 minutes. None cleared both the timing and event preservation checks. A-15 predicted minute 86 instead of 101, while reproducing the added infusion response to within 0.05 pmol/L at minute 44.

The next controlled revision should distinguish a missing input, a used input with an incorrect response, and a meal timing error with a successful infusion response. For the third case, compare an unchanged refit with a fast response, an additional delayed response and their combination, holding the successful intervention and event checks fixed. This is a construction experiment. No new peak revision was included here.

## Reproduce the experiment

The local study requires the December 12 sealed comparison, available development releases and the same numerical environment. The previous study is used for regression checks, the cohort definition and the separate refit replay. Its replies and model choices are excluded from the deterministic proposal process. The local run used the source tree of de3f81e plus the new role interpreter. The recorded Python source digest is fb6f7bce8e14b5b8785485f7bb80a7f5158822535f00f573b20b4faab7f257f5. Source changes require a separate experiment directory.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
root=output/staged-roles-20b-20261213
.venv/bin/python -m scripts.staged_interpretation_20b prepare
.venv/bin/python -m scripts.prompt_20b_transport submit --root "$root"
.venv/bin/python -m scripts.run_role_constraints freeze --workers 7
.venv/bin/python -m scripts.run_role_constraints verify
.venv/bin/python -m scripts.score_role_constraints
.venv/bin/python -m scripts.audit_extension_refits
.venv/bin/python -m scripts.prompt_20b_transport status --root "$root"
# Once the generation job finishes
.venv/bin/python -m scripts.prompt_20b_transport fetch --root "$root"
.venv/bin/python -m scripts.staged_interpretation_20b review
.venv/bin/python -m scripts.report_role_constraints
```

To review the completed run, open the local HTML report directly. The generation manifest, cached receipts, per-parent checkpoints, frozen selections, validation results and event diagnostics stay outside Git.
