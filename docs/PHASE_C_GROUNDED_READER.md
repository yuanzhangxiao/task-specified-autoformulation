# Checking what GPT-OSS-20B read in a public task

December 15, 2026 · Phase C development study · [Local report](../output/grounded-reader-20261215/REPORT.html)

The question is whether a language model can read the user's scientific requirements and a runtime can correct mistakes with evidence from the same text. Input use, a required mechanism and the particular equation implementing that mechanism are three separate decisions. A request to use a signal leaves its destination open unless the text also specifies that destination.

## How the reader works

1. Reuse the [staged 20B reading](PHASE_C_ROLE_READER.md) of the whole document. It extracts obligations, assigns each a relationship type, asks about individual roles and checks initialization, signs and input policies. It retains the earlier answers and passages.
2. Apply a deterministic check to the text and those receipts. A uniquely declared and cited baseline can be restored. An explicit sign on a bound storage level can be recorded. Parts of one numbered balance can be combined when all three facets have the same binding. An input list can support a collective instruction only when the list is complete, the instruction actually directs use and no detected exception changes its scope. An obligation for an external driver implies use of that input. The reverse inference is invalid.
3. If an alleged external route describes regulation without naming its proposed driver, suspend it. The earlier follow-up forced the reader to choose among external drivers. The new question lets it reconsider the type. It sees the public clauses, channel groups and highlighted text, without the old classification or expected answer. A response must name the cited channel on its own source line. A list containing two symbols alone cannot distinguish regulator from stock. For this narrow change of type, check the regulating subject against the target or its unique descriptor and require a delay and a loss.
4. Revalidate all assignments. Ambiguity can prevent construction. A second opinion is evidence, with no general authority to rewrite a prior interpretation. Record both readings and reasons for each correction. Run the unchanged training-only constructor in preview mode wherever supported. Freeze those decisions before scoring against the reviewed contracts and citation sets.

This experiment rechecks all 28 extracted relationships to measure disagreements, including ones already accepted. It adds two sign questions and one collective input question. A production version could ask fewer follow-ups. No fresh calls are necessary to run step 2.

## Replaying the same 16 documents

Eight development tasks each have an original and an independently reworded prompt. A full match covers the reviewed roles, input policies, initialization and target signs, with no unresolved issue. A citation match additionally requires all reviewed passages. Neither score tests whether the underlying scientific hypothesis is true.

| Reader | Original | Rewrite | All fields | With citations | Input decisions | Previews with a reading error |
|---|---:|---:|---:|---:|---:|---:|
| Prior staged 20B | 6/8 | 5/8 | 11/16 | 8/16 | 30/32 | 2/4 |
| Same replies with new checks | 8/8 | 5/8 | 13/16 | 13/16 | 31/32 | 0/4 |
| Add independent 20B follow-ups | 8/8 | 5/8 | 13/16 | 13/16 | 30/32 | 0/4 |
| Also complete a forced role, exploratory | 8/8 | 6/8 | 14/16 | 14/16 | 30/32 | 0/5 |

The two gains are the explicitly named baseline in anonymous T2-hard and the sign of the measured storage level in the disconnected system. The replay assigns 21 of 22 expected mechanisms correctly among 23 returned. It keeps all eleven previous complete matches.

The four previews changed membership. The runtime blocks a reworded task where a delayed action of a generated regulator was assigned to an external input. It restores a different task with the missing baseline. Seven other correct readings have relationship types that the inherited preview cannot construct. Two correct readings reach construction but yield no equations. Do not equate twelve empty previews with twelve reading failures.

Three rewrites remain unresolved in the saved-answer replay. One has conflicting readings about use of a listed input. One needs the regulator check. One separates a storage constraint from the measured quantity, identifies operating assumptions as additional mechanisms and misses an initialization policy. A question about a single relationship cannot settle all three problems in the last document.

## What the new replies changed

ACES job `2560020` returned 47 receipts. Four generations reached the 3,584-token limit and 43 produced valid replies. Two truncations occurred in each study. Every assigned role needs evidence. Among the 28 new full-document relationship questions, 13 passed the local checks with a definite answer, one explicitly abstained and 14 failed a check or lacked a complete answer. That is a measure of usability before interpretation, with no correctness guarantee.

The new reader preserved all 13 correct documents. It recovered the storage sign on the basin rewrite. The two unsupported balance claims and a missed initialization requirement still block a match there. The reader treated an instruction to explain channel choices as evidence of uncertainty about using all inputs on the anonymous balance rewrite. That displaced one correct input decision, so blanket re-reading has a cost.

On the T2-hard rewrite, the new answer correctly recognized delayed removal. It named plasma insulin as the regulator and glucose as the stock. It then assigned plasma insulin again as the total rate of removal. The earlier interface would have required an external input for the regulator, so reconsidering the type helped even though this reply still failed.

### Exploratory repair after seeing the results

Keep all original decisions. For a reply that fails only the distinct-role check, enumerate every legal change to a single role. Consider the entire type domain before testing the replacement's evidence. Accept a proposal only if exactly one assignment satisfies the constraints and that replacement is an unobserved quantity. Retain the ordinary text and citation checks. Where the regulator and stock occupy both measured targets, a third distinct role can only be unobserved. With another available target the same conclusion need not follow.

This changed two decisions. It repaired the T2-hard rewrite and the short weaving example. All 22 expected mechanisms now occur among 24 returned across the full documents. Both extras occur in the same basin rewrite. All five nonempty previews have correct readings. The 14/16 result needs replication on unseen texts.

| Independently written examples | Correct type and roles | Also cited | Incorrect positive assignments that passed symbol checks |
|---|---:|---:|---:|
| Independent 20B reading | 9/16 | 8/16 | 2 |
| Same answers with exploratory completion | 10/16 | 9/16 | 2 |

The two incorrect positives were an omitted independent filing service in an archive and a conveyor between stores interpreted as a transport, production and exchange balance. Both illustrate limits of checking whether a symbol appears on a line. The short examples supply one highlighted passage, so this measures only one step of interpretation. The second row reuses examples inspected during development.

## Scope and controls

The runtime receives no benchmark identifier, simulator, hand-authored role map or reviewed label. It uses a finite scientific vocabulary and conservative English patterns developed after inspecting errors on these tasks. Its scope is narrower than arbitrary scientific prose. A schema and citation can reject specific mistakes without proving a reading correct.

On each of the 16 cached readings, permutations of mapping keys, consistent channel renaming, adding a heading with corresponding citation shifts and the combined transformation preserved all decisions. This tests the runtime conditional on consistent answers. It says nothing about whether a fresh 20B call would be invariant.

A separate agent supplied 16 new examples in other settings without seeing the implementation. The new batch mixes these with the 31 follow-ups in order of public request hash. The examples include highlighted clauses. They test relationship assignment given an excerpt, omitting the earlier task of finding it. The scorer freezes predictions before loading their labels. Neither these examples nor the paired results choose forecasts. No official validation or test split is needed.

## Reproduction

Use the local paired prompts, previous role receipts, independent support review and separate example packet. These data and model replies remain outside Git. The existing script logs each call and binds the exact request order, worker and output to the batch. Reuse the original folder on resume.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_grounded_reader
.venv/bin/python -m scripts.check_grounded_invariance
.venv/bin/python -m scripts.finish_grounded_reader
# After the full batch has been scored, replay the exploratory correction.
.venv/bin/python -m scripts.complete_grounded_reader
.venv/bin/python -m scripts.finish_grounded_reader
```

The last command scores locally available replies and writes the report. For an existing ACES submission, add `--fetch` to collect completed answers, or `--wait-minutes 60` for a bounded wait. Neither option submits work. For a new study, submit the prepared directory only once with `.venv/bin/python -m scripts.prompt_20b_transport submit --root output/grounded-reader-20261215/review`. Use `status` to reconcile any missing scheduler reply.

The new reader remains separate from the default dispatcher. This preserves existing forecasts while we measure where the reader helps and where it must abstain. [Orion’s fitting study](PHASE_C_CANDIDATE_RECOVERY.md) retains the five provisional fits. A numerical discrepancy can motivate an equation change without changing what the prompt required.
