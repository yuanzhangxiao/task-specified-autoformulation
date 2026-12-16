# Reading scientific requirements in a fixed language

December 16, 2026 · Phase C development · [Local results and exact decisions](../output/formal-reader-20261216/REPORT.html) · [Previous experiment](PHASE_C_CONSTRAINT_READER.md)

## What a pathway means

A scientific statement that one quantity affects another can involve inputs, observed quantities or hidden quantities. The previous reader used the term `path` for a specific input-to-prediction requirement. Other mechanisms, including delayed loss, had separate signatures. The restriction was in the reader and the constructor interface. It is not a mathematical restriction on first-order ODEs.

The new language can express a hidden quantity affecting another hidden quantity, or an observed output regulating another output. An observed target driving another equation means the **modelled** quantity is the source. It does not grant access to measured target values during a forecast. An influence can be realized by several steps. It does not by itself require a direct term in the target equation.

For the telescope, the previous first reading chose `U` and `Q` correctly and supplied no source lines for either. A re-reading replaced `U` with `J`. The sentence that identifies the elevation correction also mentions two other controls. A sentence number alone cannot distinguish the three. In this study the reader can point to “elevation correction [U]” and “vertical drift [Q]” separately.

## Representation

| Object | Information retained |
|---|---|
| Quantity | Public identifier, channel group or explicitly named hidden quantity, quoted description, sentence locations. Mathematical representation stays unspecified at this stage. |
| Claim | Supporting sentence or sentences and one of required, optional, forbidden, context or unclear. |
| Influence | Source, affected quantity, required delay if stated, and nonlinear feedback if stated. |
| Removal | Regulator, depleted stock, loss rate, available background component and delay. An available background measurement need not be used. |
| Storage | Local supply, level, area, threshold and whether a transfer is required or excluded. |
| Balance | Stock and separate flags for transport, internal production and exchange. |

The first relationship is general. The remaining signatures express recurring scientific structures in this study. The language is finite. For example, it does not yet distinguish excluding a direct interaction from excluding every indirect pathway. It cannot express arbitrary functional constraints. Discovery of additional latent states and choice of equations belong to construction.

## Procedure

1. Use only public text and channel names. Preserve numbered sentences and reject raw data columns. Ask 20B to supply each quantity's exact description and any explicitly named hidden quantities. In a separate call, classify the force of each statement. For new documents also locate the relevant sentences. Neither question sees the other's answer.
2. Validate the schema and the cited words. A description must occur in a sentence containing the symbol. Fall back to the symbol if the description fails this test. This is a lexical check. Several quantities can share a sentence, and mere co-occurrence cannot prove the association.
3. Ask one relationship question per active claim. Show the same public text, the highlighted sentences, the dictionary and any literal phrase matches. Constrain answers to the dictionary and to the form of the selected relationship. Do not require an input as the source or a target as the destination.
4. Map the chosen descriptions back to identifiers. Keep permissions and prohibitions explicit. Reject incompatible roles, missing decisions and conflicting obligations. Unclear readings stay unresolved. A relationship can be meaningful but outside the current equation constructor's capabilities.
5. Save the contracts before scoring model responses. For previously studied full tasks, project only representable mechanisms into the old constructor. Apply its original checks and preview up to 24 training candidates. Keep the prior input, sign and initialization policy readings as controls, suspending dependent decisions when a mechanism changes.

## Three controls

* **Reviewed statements.** Independently prepared intermediate records supply symbols, relationships and force. The runtime reproduced all 36 short answers and all 12 small documents, including the five intentionally unresolved answers. This is a check of the representation and compiler with the intended semantics supplied. It measures neither autonomous interpretation nor the truth of the scientific statements.
* **20B on 36 highlighted cases.** Reuse the two earlier sets of 16 and 20. The first questions test phrase extraction and force separately. A phrase match requires one of the independently recorded verbatim descriptions. The list is not exhaustive. The original positive-mechanism label treats both permission and prohibition as absence of a requirement. Report the force separately. A symbol-location hit may come from fallback to the bare symbol, so this also differs from a 20B citation.
* **Whole documents.** On 12 new short specifications, the only inputs are the text and the supplied channel inventory. An independent author wrote these cases and provided a separate answer key. No highlights, reviewed assignments or old readings enter their questions. Exact agreement requires all explicitly named hidden quantities and every effect, including its direction, delay and force. Missing and extra claims both count. Separately, on 16 existing full documents, replace just the relationship reader while holding the earlier staged extraction and policies fixed. This measures compatibility with that pipeline. It does not demonstrate reading a completely new full-length benchmark from scratch.

All model prompts are generated by common code. No case identifier, numeric trajectory, simulator equation or evaluation label enters a prompt. No fitting, official validation or test data are used. The study leaves the current production route unchanged.

## Findings

With the correct dictionary and relationships supplied, all 48 reviewed examples passed. This includes five ambiguous cases where the appropriate answer was to preserve uncertainty about participants. With live GPT-OSS-20B readings, the model got the obligation type right on 34 of 36 highlighted passages, and located and classified the operative sentences in all 12 new specifications. Of the 36 passages, 32 contain mandatory requirements. The high classification count alone is weak evidence of generality.

The first pass made two quite different errors.

* On 14 of the 15 highlighted influence statements, 20B selected both participants and the correct delay status. But across all four groups it marked **all 72** returned influences as needing nonlinear feedback, including the telescope. The schema allowed the alternative `unspecified` in each case. We do not know why it picked the same value every time.
* On the 36 short passages, 20B recognized **0 of 6** removal relationships, **0 of 6** storage relationships and **1 of 4** balances as their respective types. Describing a loss as one generic influence loses the stock, the loss rate and the distinction between the regulator and a supplied input. Clarifying the feedback field alone cannot recover them.

The 12 new documents contain only influences. Five documents explicitly declare hidden quantities. The initial dictionary was complete on three of these five. In the pupil example, 20B returned an empty hidden list despite the sentence “Both retinal activity (x) and muscle tension (y) are unobserved.” In the snowpack example, the missing symbol was the melt rate (f). These were valid JSON replies. Once the dictionary omitted x, y and f, none of the five affected relationships could be expressed correctly. All three variables were present in the separate reviewed control.

## Exploratory follow-up on the same cases

The follow-up asked 20B to decide only whether the text explicitly required nonlinear feedback, identify a supporting sentence when present and abstain if contradictory. It received the public text and the relevant sentence numbers. No participant, direction, delay or obligation could change. We designed this question after inspecting the first results. It needs a fresh evaluation before adoption.

| Cases | Previous reader | New reader | New reader with separate question |
|---|---:|---:|---:|
| Earlier highlighted passages | 11/16 | 3/16 | 7/16 |
| Later highlighted passages | 6/20 | 5/20 | 8/20 |
| New short specifications, without highlights | — | 0/12 | 10/12 |
| Existing full documents, holding earlier extraction and policies fixed | 15/16 | 6/16 | 5/16 |

All 53 additional responses were valid. The review marked the requirement absent 66 times and required six times, retaining all three explicit positive controls among the highlighted passages. In the telescope case the result was the required influence U → Q with delay and feedback both unspecified. That leaves direct and mediated realizations available.

On the new documents, 21 of 26 individual claims matched, including the intended supporting sentence. All five errors involved the three omitted hidden quantities. The 10/12 metric requires the correct effects and hidden inventory. Requiring every description to match a listed phrase as well would reduce it to 6/12. Alternative phrasing can be legitimate.

On the 36 short cases, the revised reading matched 13 of 15 influences, compared with 9 for the earlier reader. Across the other 21 cases it matched 2, compared with 8 previously. Of the 30 short answers it committed to, 16 were incorrect. This is a failure to preserve important distinctions even when the roles fit in the language.

One existing device task explicitly required “nonlinear feedback”. The review dropped that condition and left a delayed path. This produced the only nonempty construction preview after review, with five graphs under the wrong requirement. None was submitted for fitting. The original comparison had no nonempty previews with the new reader. Keep the earlier reader as the default.

For the next experiment, separate quantity coverage and mechanism type from participant selection. Require all explicitly introduced symbols to be accounted for or flagged before restricting the answer choices. Use the fixed vocabulary to distinguish a generic influence from a more specific balance, storage or loss statement, then ask only about its roles. Require review of an unsupported change to an obligation, especially when two readings disagree. Test these safeguards on new cases containing both simple influences and multi-part mechanisms.

## Replay

The local run directory contains the public cases, independently prepared reference files, ordered request manifests, cached ACES responses, decisions and score records. These artifacts are excluded from Git. Replaying the experiment requires those files and the earlier staged studies referenced by `scripts/run_formal_reader.py`. The source alone can run the unit tests.

From the project root with the virtual environment activated, the following commands verify and replay the local study without any new requests.

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.run_formal_reader --resolve
python -m scripts.compile_formal_reader --freeze
python -m scripts.score_formal_reader --control
python -m scripts.score_formal_reader
python -m scripts.audit_formal_feedback --score
python -m scripts.report_formal_reader
```

For a fresh run use a new directory containing the public cases and separately stored references. Pass the same `--root` to each study command. Prepare the first requests with `scripts.run_formal_reader` without `--resolve`. Submit its three read batches using `scripts.prompt_20b_transport submit --root "$root/read/batch0"` and similarly for batch1 and batch2. Run `scripts.follow_formal_reader` to collect replies, issue the dependent batches once and freeze. For the exploratory review run `scripts.audit_formal_feedback` without `--score`, then use the transport's submit, status and fetch commands on `"$root/feedback"` before scoring. Check the scheduler for an existing job if acknowledgment is uncertain. Never resubmit a running or completed batch.

The initial experiment used 128 dictionary and statement requests followed by 85 relationship requests. Three invalid responses stayed in the denominators. The separate review added 53 requests on affected documents, with one field per relevant relationship. These are different request budgets.
