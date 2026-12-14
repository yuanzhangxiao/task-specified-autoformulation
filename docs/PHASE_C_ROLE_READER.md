# Reading a mechanism one role at a time

December 14, 2026 · [Paired results](../output/role-reader-20261214/REPORT.html) · [Saved replies with literal checks only](../output/role-reader-20261214/direct/REPORT.html) · [Earlier clause reader](PHASE_C_CLAUSE_READER.md)

## Decision under study

Can a language model read scientific instructions more reliably when it decides each role separately? The earlier reader sometimes used one quantity both as the regulator of a loss and as the quantity depleted. It also overlooked an explicit requirement to initialize states causally. These have different remedies. The first requires interpreting a relationship. The second can sometimes be settled by a direct reading of the instruction.

This is a research comparison. The existing deterministic readers keep priority. No new interpretation can replace a previously accepted contract or promote an equation to fitting here.

## Algorithm

1. Take a public document and the names and roles of the channels in its training interface. Verify the earlier extraction and type-first classification against those inputs and the original request manifests. Merge only identical typed claims with identical role assignments and ordered citations. Keep conflicting, differently cited or unresolved claims visible.
2. For each classified mechanism, get the allowed channel groups from its type. Keep roles that have only one legal choice. For each role with multiple possibilities, ask a fresh question with the whole text, the highlighted requirement, its proposed type, one role definition and the permitted names. Provide no previous role answer. Allow the model to decline the assignment. Require a clause ID and verify it against the document. Assemble the answers jointly. Reject collisions between distinct roles in the existing mechanism schema. Never silently substitute a remaining channel.
3. Revisit each input with unspecified use, an omitted initial measurement when the text mentions one, and signs when several positive claims cite the same clause or a sign instruction appears to have gone unassigned. Each question addresses one field. These questions do not prescribe where a required input enters a model.
4. Independently recognize simple direct instructions for causal initialization, common hidden preparation, supplied initial measurements, required or forbidden input use, and nonnegativity. Match literal channel symbols case-sensitively. Reject limited or conditional statements outside the grammar. Keep channel use separate from routing. An unrecognized instruction leaves the language reading in place. Conflict with an explicit finding blocks admission.
5. Project each provisional interpretation through the earlier consistency checks and the unchanged training-only constructor. Save hashes of up to 24 eligible models for each text. Freeze every comparison before evaluating it against reviewed contracts and citation sets. Count mistaken previews separately. Role citations are checked for existence, not independently scored for entailment.
6. Independently rebuild the previous dispatcher for all 28 releases and replay its frozen training decisions and validation forecasts. Do not use forecast scores to interpret any text. No test data are opened.

The new rules do not branch on benchmark identity, input spelling, target position, units, section letters, line numbers, training values or expected answers. The representation still has a finite list of relationship types developed on these tasks. The role constraints are definitions of those types. A system with self-regulated removal, for example, could require another type. The inherited scientific vocabulary and constructor remain limits on transfer.

## Comparison design

The same eight tasks each have an original and an independently reworded text. Some boilerplate, including the causal initialization requirement, is identical across 14 documents. Performance on that phrase is one repeated test of recognition. It cannot establish broad language coverage. In the ablation, all arms use the same saved classifications and duplicate removal. Individual role questions cost 40 requests, instruction follow-ups cost ten, and literal checks use no additional requests. All combinations reuse the same replies.

A separate agent wrote 64 short instructions without seeing the implementation. The policy grammar was frozen before inspecting its results. Each example tests one or two fields, for a total of 38 explicit requirements and 58 fields with no unconditional requirement. The language probe sorts examples by a hash of their public text and channel groups, sends two per request and asks about all policies. Only the designated fields are scored. Neither example IDs nor labels enter a request. This probe tests simple language understanding separately from full-document synthesis. It uses no mechanism questions. A silent rule is scored as unspecified for this diagnostic only.

## Reproduction

The local paired prompts, prior type-first receipts, independent citation review and short examples are required. No datasets or responses are checked into Git. The two new ACES batches have independent frozen requests and logged response receipts. Never launch a replacement batch for a lost scheduler reply. Query status for the original root.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
r=output/role-reader-20261214
.venv/bin/python -m scripts.run_role_reader
.venv/bin/python -m scripts.score_role_reader --direct-only
.venv/bin/python -m scripts.check_explicit_policies "$r/transfer-checks.json" --root "$r"
.venv/bin/python -m scripts.probe_policy_language prepare
.venv/bin/python -m scripts.prompt_20b_transport submit --root "$r/roles"
.venv/bin/python -m scripts.prompt_20b_transport submit --root "$r/language"
# After the jobs complete
.venv/bin/python -m scripts.prompt_20b_transport fetch --root "$r/roles"
.venv/bin/python -m scripts.prompt_20b_transport fetch --root "$r/language"
.venv/bin/python -m scripts.probe_policy_language assess
.venv/bin/python -m scripts.score_role_reader
.venv/bin/python -m scripts.report_role_reader
.venv/bin/python -m scripts.check_hybrid_reference --root "$r/reference"
```

To check existing jobs from either a partial or a complete run, use `PYTHONPATH=src:. .venv/bin/python -m scripts.finish_role_reader --fetch`. It only fetches completed jobs and never submits one. Omit `--fetch` for an offline replay. While role questions are pending, the command renders the comparison using only earlier answers and the new literal checks.

## Saved-answer results

After merging identical answers, three of 16 earlier readings matched all reviewed fields. Adding literal checks brought the count to seven (four originals and three rewrites). Four of those also cited every reviewed requirement. All 14 occurrences of the same causal initialization instruction were recorded, up from seven. Mechanism assignments stayed at 17 correct out of 22 expected and 26 returned. Both wordings of the named hard task produced 24 candidate equations in the preview. Only the original matched all fields. The rewrite treated delayed regulation of removal by an observed target as an external input driving another target. A schema-valid graph can still implement an incorrect interpretation.

In the separate short-instruction check, literal rules recognized one of 38 explicit requirements. They made no false assertions on the other 58 scored fields. The seven complete readings therefore show a useful repair to a recurring omission on these documents. The grammar alone has very limited coverage on unfamiliar instructions.

Replaying 508 fit receipts reproduced the prior 24 contracts, four abstentions and 20 selected validation forecasts. This protects the existing results by keeping the new readings separate. The comparison does not measure new forecast performance.

## Completed ACES results on December 14

The intended reader starts with an LLM interpretation of the document. The runtime checks the claims, makes only unambiguous corrections, asks narrow follow-up questions when needed and can abstain. The pilot runs separately from the existing dispatcher, which still gives the earlier deterministic readers priority.

Both scheduled batches completed. The comparison reused the 40 role replies and ten policy replies. The separate language probe used 32 replies for 64 short instructions.

| Reader on eight tasks in two wordings | All reviewed fields | All fields with reviewed citations |
|---|---:|---:|
| Earlier merged readings | 3/16 | 1/16 |
| Earlier readings with literal checks | 7/16 | 4/16 |
| Role questions, policy questions and literal checks | 11/16 | 8/16 |

The combined reader assigned 20 of 22 expected mechanisms correctly, among 26 returned. Six original and five reworded prompts matched all reviewed fields. Two of four construction previews still had an interpretation error. The rewritten task confused an external input with the internal regulator. The independent basin differed on which nonnegativity requirement was explicit. No preview was promoted to fitting.

On the separate short instructions, 20B matched 59 of 64 examples and recognized 37 of 38 explicit fields. It also asserted four of 58 requirements where the text was silent. The full-document comparison and short instructions test different abilities. A role can satisfy the schema and still have no textual support. Before promoting such a reading, check the source passage for the individual role and preserve uncertainty when it is unsupported.
