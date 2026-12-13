# Public instructions, sequential reading and model choices

[Question-by-question report](../output/sequence-public-contract-20261213/REPORT.html) · [Earlier field and forecast audit](PHASE_C_ROLE_CONSTRAINTS.md) · [Earlier implementation](PHASE_C_PUBLIC_INTERPRETATION.md)

[Completed comparison, replay and basin plots](../output/interpretation-analysis-20261213/REPORT.html)

## What can be shortened?

The 28 development variants have 18 distinct public texts. For 24 variants, covering 16 texts, the part from section C through F is byte-identical. It occupies 46,896 of 81,896 characters across those 16 texts. This is a character count. The original prompts remain unchanged.

| Information | Where the text puts it | What the reader needs |
|---|---|---|
| Targets, supplied channels, task-specific mechanisms | A and B of the standard format | Retain the channel lists and the scientific task. |
| Preparation shared across runs | B for the device and reactor tasks | A shared hidden preparation can coexist with different measured initial values. |
| General initialization | C.3 and C.4 | Equations and parameters are shared. Initialization must use causally available information. These clauses do not require every state to start at the same value. |
| Other requirements | Remaining C and D | Keep these for construction and verification even if the role reader does not repeat them. |
| Linked stores | Geometry and initialization in C, mechanisms in D | Keep the scientific clauses beyond A and B. |
| Independent stores | Unnumbered prose | Keep the full text once. Include the exclusion and the initial observation near the end. |

The shortening in this pilot is restricted to the inspected format. A production reader should preserve unfamiliar or modified clauses as unresolved until classified. A user can place an important condition anywhere in a free-form prompt.

## What did the previous 20B reader do?

The first experiment sent one call per distinct prompt. The next experiment asked about input use and initialization together and issued separate questions for each mechanism. All 19 requests were fixed before the first response. Every call included the full text and the grouped channel names. The process did not ask the model to discover an inventory. For the unnumbered storage task the mechanism question repeated the complete text.

The previous model returned a short classification that the runtime attempted to compile into a construction contract. The fields mix instructions from the text with choices needed by particular constructors. The following four texts account for eight variants.

| Prompt | Parallel 20B errors | Interpretation |
|---|---|---|
| Anonymous T2 easy | Left the affected stock blank | The primary stored quantity is the unique candidate under this representation. |
| Anonymous T2 hard | Asked for common hidden preparation and used the regulator as the removal endpoint | Sharing parameters is insufficient evidence for shared initials. The removal rate is generated internally. |
| Named T2 hard | Chose a generic delayed path to glucose, omitted the stock and a possible baseline, and assigned glucose to the endpoint | A delayed influence on glucose is reasonable but discards the explicit disposal mechanism. One conceptual decision changed four fields. |
| Isolated storage | Left the area blank | The constructor needs a local area to translate volume into depth. The public text lists the geometry. |

For these texts, the single-call reader matched 36/49 fields and the parallel reader matched 41/49. Both had 0/4 entirely correct records. The latter recovered all input-use fields. Among the other four earlier abstentions, both matched 31/32 fields. The single-call reader missed common preparation in the anonymous hard balance. The parallel reader recovered that rule but missed common preparation in the opaque hard device. Classification and downstream equation support must be scored separately.

The controlled reader uses regular expressions, explicit symbol and noun phrase matching, channel types, exclusions and uniqueness tests. It has no learned language model. A reviewed representation is built into these rules and into the operational labels. A close match on familiar wording is expected. Two manually chosen counterexamples change “Predict” to “Forecast” and “through which plasma insulin regulates” to “in which plasma insulin controls”. Both cause the rule-based reader to abstain. These observations motivated two stress tests. They cannot estimate a general paraphrase failure rate.

## A sequential experiment

GPT-OSS-20B reads the same eight original prompts and two wording probes under a fixed sampling policy. Each step runs only after the previous receipts arrive. Each request contains the relevant text and allowed identifiers. The staging code does not use a prior answer, a reviewed mapping or any trajectory values to assign a role. Within this experiment, the later steps see the earlier answers from the same reading.

1. Classify the **ungrouped** column names as targets, supplied auxiliaries, fixed quantities or external inputs with their use policy. This is the public inventory. Latent state design and whether every observed output is a differential state remain construction choices.
2. Read the initialization policy using the returned inventory, available preparation details and shared initialization rules. The runtime reports any inconsistency with the factual column groups, keeping the original errors in the score. An explicit unresolved response is possible.
3. Pass those decisions to each mechanism question. Name applicable roles and the possible values in the request itself. Questions for different mechanisms at this stage are independent.
4. Assemble and validate the record. Preserve missing, unsupported and incorrect answers. Seal decisions before comparing with the independent labels. A contract that compiles is still subject to downstream scientific checks.

The run uses up to 10 inventory calls, 10 initialization calls and 14 mechanism calls. It holds the previously selected models fixed. The comparison changes context, wording, visible field definitions and the prior information passed to each step. It evaluates the combination. Tests using simulated replies verify execution and resume only.

**Inventory result from ACES job 2531260.** All ten replies were valid JSON. Across the eight original prompts, the model classified all 42 column types correctly. Fourteen of 16 external input decisions agreed with the operational labels. In both anonymous T2 prompts it marked the second input as unclear despite the instruction to use the supplied inputs. On the storage rewording it classified the remote inflow and its initial depth as auxiliaries. The data interface identifies them as an external input and a fixed covariate. The named hard T2 rewording retained the correct inventory. These are two targeted probes with one draw each.

## Results on December 13

The three ACES jobs (2531260, 2531288, 2531315) returned all 34 structured answers. We count each of the eight distinct original prompts once, covering twelve development variants. The two deliberately edited texts account for another seven calls and 10,233 tokens outside this comparison. There was one draw per question.

| Reader | Calls | Total tokens | Input use | Initialization | Complete mechanisms | All fields | Exact records |
|---|---:|---:|---:|---:|---:|---:|---:|
| One call per text | 8 | 18,665 | 14/16 | 6/8 | 7/11 | 67/81 | 3/8 |
| Independent questions | 19 | 45,216 | 16/16 | 6/8 | 7/11 | 72/81 | 3/8 |
| Sequential questions | 27 | 39,406 | 14/16 | 5/8 | 9/11 | 72/81 | 4/8 |

All fields for a mechanism must agree for it to count. On the three T2 texts and disconnected storage, complete mechanisms rose from 3/7 with independent questions to 5/7 with sequential questions. All four records still differed from the labels. The four exact records outside this group require either coupled nonlinear feedback or the drivers of a three-part balance. The constructor lacks that support. Only the disconnected store could proceed directly from a raw sequential response.

### Which differences matter?

In a retrospective replay, we separated the public text, observed data availability, scientific interpretation, constructor assumptions and numerical safeguards. The script freezes changes before comparison with operational labels. We designed these checks **after** observing the errors. They are exploratory.

- Both anonymous T2 answers marked the second input unclear. Under the existing convention, an unqualified instruction to use the supplied inputs includes that input. Its destination remains open.
- All three T2 answers chose observed initial values. The training targets have measurements at time zero. The explicit causal initialization rule also applies to unobserved quantities. Record availability, shared preparation and permissible estimation separately in future interfaces.
- The storage answer returned the same measured level for the stock and endpoint. Compiling both representations verified that the duplicate had no effect.

These changes recovered 7/8 exact records, with three executable contracts. A second, optional step specialized a delayed influence in named T2-hard. The public text describes delayed regulation of disposal. The role rules identified the removal of glucose with insulin as regulator. The use of an additive baseline is a family assumption. With that interpretation, all eight records agreed with the labels and four compiled. The same procedure applied to the older answers left each reader at 3/8 exact and zero executable.

The four executable inputs matched the earlier rule-based search inputs apart from explanatory notes. Coverage stays at [20/28 verified development forecasts](PHASE_C_ROLE_CONSTRAINTS.md). The replay leaves the remaining four T2-hard fits and four unsupported variants unresolved. On the reworded T2 prompt the LLM recovered the disposal role and the initialization correction sufficed. The reworded basin still failed the inventory check. A blind test on independently written requirements is needed before adopting the replay rules.

## What do the low basin errors show?

The [basin development design](PHASE_C_DATASET_READINESS.md#basin-benchmark) retained its earlier prompts. Both configurations supply geometry, inflows and initial levels, and specify whether the stores are connected. The existing outlet family closely approximates the piecewise-linear rating table. With 1% noise relative to training standard deviation the squared normalized noise scale is about 0.0001.

We refitted six outlet choices after removing transfer from the coupled model, a deliberately invalid control. We froze the lowest training NMSE separately for clean and noisy data. Each condition shares the same six training and three validation schedules. The comparison uses existing training-selected reference forecasts. Errors exclude the supplied initial observation and use the task's pooled training variance.

| Model on development validation | Clean NMSE | Clean RMSE (mm) | Noisy NMSE | Noisy RMSE (mm) |
|---|---:|---:|---:|---:|
| Coupled | 0.00002683 | 1.64 | 0.00011718 | 3.43 |
| Transfer removed, refitted on coupled storms | 1.21072 | 348.41 | 1.21051 | 348.31 |
| Independent | 0.00002772 | 1.07 | 0.00011529 | 2.18 |

For fixed area \(A\), known starting depth, local runoff alone and nonnegative discharge, even closing the outlet gives at most

\[
h(t)\le h(0)+A^{-1}\int_0^t Q_{\mathrm{local}}(s)\,ds.
\]

Integrating linearly interpolated inflow gives 78/360 clean training and 43/180 clean validation samples above this limit in the coupled case. The mean squared positive excess divided by training variance bounds the corresponding NMSE below by 0.20795 and 0.55878 respectively. The independent case has zero violations. This rules out a local-only water budget under these assumptions. It leaves the precise additional inflow law open.

Keep the two tasks as controls. In a future version, standardize the presentation separately from changing difficulty. A discovery experiment could withhold the connection status in both prompts and test whether training observations support or exclude transfer. A harder prediction experiment could vary the local and upstream storms independently around outlet thresholds. This analysis leaves all benchmark texts, datasets, selected models and test partitions untouched.

## A useful boundary for the pipeline

| Evidence | What to record | What a trajectory discrepancy can change |
|---|---|---|
| Explicit instruction or prohibition | Text span and the required or prohibited relation | Keep the requirement. Flag a possible conflict if no supported model can meet it. |
| Data interface | Known measured columns and units | Reject a binding to an unavailable measured quantity. |
| Genuinely unspecified destination | Multiple admissible graphs | Compare training responses, keeping alternatives when they remain indistinguishable. |
| Constructor assumption | A chosen realization, such as using an optional auxiliary additively | Try a different realization. Preserve the original instruction. |
| Numerical safeguard | A tolerance or conditional simulation identified by its provenance | Investigate feasibility and numerical error separately. |

An example is an instruction to use supplied rates without naming the equation for each. A candidate can use an input and still predict the wrong response. The difference between two schedules tests that candidate. It cannot reveal what the author intended, prove a unique mechanism, or justify silently changing an explicit requirement. The earlier T2-hard study also identified a real limitation. An input already present in a graph could fail the response test and still receive no revision.

## Implications for revision

Canonical T2-easy retained its original fit. The unchanged-equation refit controlled for the extra optimization budget. Mean training NMSE fell from 0.013842 to 0.013616 while the predicted insulin difference at minute 44 rose from +15.86 to +35.87 pmol/L against +15.99 observed. The refit failed. A useful next safeguard would preserve the incumbent and constrain deterioration of the paired trajectory and its peak during fitting. Checking only the peak would ignore timing and recovery.

The old extension experiment offered both methods a finite menu. For an existing standardized driver \(z\), add one term \(a\sin z\), \(a\tanh z\) or \(a\exp(-z^2)\). The algorithm tested every combination on the nominated equations. The LLM selected from the same menu. A compositional search could generate a product or a delayed response from primitive operations and a complexity limit. It still needs a predefined vocabulary. Proposing a new family with 20B after a reproducible failure remains a separate experiment.

[Orion’s feasibility study](../work/agent-comms/2026-12-13-orion-revision-feasibility.md) recovered the remaining ten local checks, with recurrent early peaks in 18 of 23 related model and fold combinations. [Adaptive integration](../work/agent-comms/2026-12-13-orion-adaptive-resolution.md) left the 150 g peaks about 21 minutes early in D-32, D-33 and D-35. Their individual fast rates remain uncertain. The stronger disposal floor on hypothetical meal removal is an additional assumption. It increased disposal error while leaving glucose and insulin forecasts unchanged. Track it separately from public obligations.

The next equation experiment should preserve the paired intervention and test timing weighting on A-28, A-29, D-27 and D-29 before escalating to new families. No equation changes or additional fits are part of the interpretation experiment.

## Run and resume

The launcher requires the earlier staged input manifest, frozen comparison receipts, development public releases, a valid ACES login and the existing serving environment. Start from the project root.

```bash
export PYTHONPATH=src:.
root=output/sequence-public-contract-20261213
.venv/bin/python -m scripts.sequence_public_contract inventory
.venv/bin/python -m scripts.prompt_20b_transport submit --root "$root/inventory"
.venv/bin/python -m scripts.run_sequence_aces
```

The last command checks the submitted inventory and advances each subsequent stage at most once. A single controller holds the lock for up to six hours. Rerun it after an interruption. If an intent has an uncertain scheduler reply, inspect that stage before any new submission. Each content-addressed submission has its own remote intent. Completed response caches are verified before reuse. The report can also be rebuilt locally with the command below.

```bash
.venv/bin/python -m scripts.report_sequence_contract
```

With the archived one-call, independent, sequential and role-constraint runs present, rebuild the retrospective analysis locally. The basin diagnostic resumes from its saved fits. These commands send no new LLM requests.

```bash
export PYTHONPATH=src:.
.venv/bin/python -m scripts.audit_sequential_contracts
.venv/bin/python -m scripts.diagnose_basin_difficulty
.venv/bin/python -m scripts.report_interpretation_analysis
```
