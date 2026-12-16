# How much can the runtime resolve after a 20B reading?

16 December 2026 · [Local comparison and decision log](../output/constraint-reader-20261216/REPORT.html) · [Previous reader](PHASE_C_GROUNDED_READER.md)

## Scope

The scientific prompt and named channel groups are the inputs to interpretation. A staged language model locates the relevant passages and suggests relationships. The runtime represents alternatives explicitly. The output is a proposed contract with evidence, or a reason to leave it unresolved. Using an input does not imply a particular destination for that input.

This is a research path running alongside the current dispatcher. The dispatcher and benchmark prompts are unchanged. Construction previews use the existing training data and constructor. No simulator, reviewed answers, official validation or test data inform the questions. There is no fitting in this comparison.

## Algorithm

1. Take the staged reader's extracted claims, proposed roles, input policies, initialization and signs. Preserve the public passages, earlier answers and any objections. A second experimental version includes the earlier independent review of every relationship.
2. For each claim, form a finite set of assignments. In the direct version a named role supported by a sentence may also refer to another compatible channel named there. An absent citation fixes no role. Reopen the type for a classification that gives too few roles to establish a link. In the reviewed version keep complete, checked hypotheses together when the two readings differ. Never splice a regulator from one alternative into another by voting.
3. Remove combinations that use forbidden drivers, invent channel identifiers, equate distinct roles or put a channel in the wrong group. Stop with an unresolved result if a claim would require more than 4,096 combinations or 128 valid alternatives. These are computational limits. The solver never chooses from a truncated list.
4. When each claim has alternatives, build a bipartite graph from claims to possible relationships. Give each contextual statement its own way to say “no required mechanism”. For each edge, fix it and try to match all other claims to distinct relationships. Remove the edge if no such matching exists. If any claim initially has no alternatives, retain the other local assignments for diagnosis and withhold approval of the document.
5. Resolve a singleton without another call. For multiple choices, ask 20B once about that claim. Show up to eight complete alternatives. For larger sets show the possible values for each role, then check the reply against the original joint alternatives. Require a citation to the highlighted passage. Uncertainty is allowed. An invalid or incomplete generation never counts as an explicit decision to abstain.
6. Check the resulting assignments together. A forced choice may not silently replace the sole explicitly named channel of its type in the claim. Suspend a dependent input or sign decision if its support disappears. Recheck earlier objections to confusing a regulator with an external driver. The existing constructor also rejects repeated or unresolved obligations. Keep the resulting interpretations and construction previews before consulting the comparison labels.

For a claim with role domain sizes $d_1,\ldots,d_p$, local enumeration visits at most $\prod_i d_i$ combinations per hypothesized type. For $n$ claims and $E$ surviving assignment edges, a simple augmenting-path implementation costs $O(nE)$ per forced edge, hence $O(nE^2)$ for the document after enumeration. Matching is exact for this distinctness constraint. An assignment can be unique under those constraints while being scientifically wrong. The initial classification may have omitted the correct type, and two different passages can restate the same obligation. These are limitations of the representation.

## Full documents

Eight development tasks have an original public prompt and an independent rewrite each. Follow-ups exclude the shared staged reader. Identical requests reuse the same verified reply. Both new variants use the same narrow rules for explicit collective input use and named first measurements.

| Reader | Follow-ups | Original | Reworded | All fields with citations | Correct mechanisms / expected | Extra | Input policies | Nonempty previews |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prior independent review | 31 | 8/8 | 6/8 | 14/16 | 22/22 | 2 | 30/32 | 5 |
| Targeted only | 15 | 6/8 | 6/8 | 12/16 | 19/22 | 1 | 32/32 | 2 |
| Independent review then targeted | 35 | 8/8 | 7/8 | 15/16 | 21/22 | 1 | 32/32 | 6 |

The direct version found 12 unique assignments and asked about 14 of 26 claims plus one sign. The reviewed version resolved 22 of 26 without another call and asked about four disagreements. All six nonempty previews in that version have correct readings. Four T2 previews still rely on a nonnegativity assumption supplied by the constructor. Counting previews measures compatibility with the current constructor, not equation quality or forecast accuracy.

* **Disconnected storage rewrite.** Free outlet discharge and negligible unmeasured gains or losses describe conditions. The follow-up removed two spurious balance obligations. The existing measured-initial-value rule then applied correctly. The earlier error involved the downstream interpretation of that first measurement.
* **Anonymous balance rewrite.** A complete list, universal quantification and explicit use directive recovered two input-use decisions without inventing paths. This gain comes from the runtime's scope rule.
* **Anonymous T2-easy rewrite.** The earlier reader identified `v05`. The follow-up chose no baseline. The text calls `v05` a “rate resembling baseline removal” and separately says “You can choose which auxiliaries, if any, to use.” Identifying the available baseline and requiring its use are different questions. The reference expects the former. This regression prevented use of the additive constructor for this reading. The earlier preview for this document was also empty.

The full-document result is a net change of one document. The new arm uses four more calls than the prior review and has one fewer correct mechanism assignment. This is insufficient evidence to replace the existing reader.

## Independent examples

Two short cohorts supply a highlighted scientific passage and the channel inventory. The answer keys were separate from the prompts. An independent agent wrote the fresh set without seeing the solver. These cases test interpretation given a passage. They do not test finding that passage or reading an entire unseen specification. The first-pass match compares type and named roles before checking citations. A correct explicit abstention counts as a match, while a missing or invalid generation never does. Acceptance includes a definite decision that no modelled relationship is required.

| Cohort | Reader | Type and roles | Also supported | Correct among accepted | Wrong claims | Wrong dismissals |
|---|---|---:|---:|---:|---:|---:|
| Earlier 16 | First reading | 9/16 | 8/16 | 7/10 | 2 | 1 |
| Earlier 16 | After clarification | 11/16 | 11/16 | 10/12 | 2 | 0 |
| Fresh 20 | First reading | 6/20 | 3/20 | 2/6 | 3 | 1 |
| Fresh 20 | After clarification | 6/20 | 6/20 | 5/10 | 5 | 0 |

On the new examples, one previously wrong answer became correct and one previously correct role assignment changed to a wrong one. Of 17 cases with a definite answer, 10 retained the correct option. Five were chosen correctly, four returned inconsistent role combinations and one chose the wrong option. Of the remaining seven, three initial responses exhausted the generation budget, one explicitly abstained and three selected a type that excluded the correct reading. There were three genuinely unresolved examples. One elicited an explicit abstention, one hit the generation limit and one received a wrong positive claim.

* **Two silos.** The clarified reader assigned the supply, cross section, threshold and level to the same silo. The first reading had mixed up roles.
* **Telescope.** The first reading identified the elevation correction and vertical drift but omitted their evidence. The clarification substituted the azimuth correction. Both controls appear on the same line. A valid pointer to that line does not establish the right role.
* **Carpet.** The text permits a history term “if that improves the fit”. A delayed path became the only type offered. Asking about its participants could no longer recover the correct decision that this term is optional.
* **Two rain gardens.** In the large menu the reader selected one quantity for both area and threshold. The runtime rejected the combination. The compact question exposed combinations that the exact enumeration had already ruled out.

No new automatic rule was selected on these results. The next experiment should bind a relationship to its exact wording and distinguish a requirement, permission, prohibition and uncertainty before assigning roles. For large sets, ask one role at a time and recompute the still possible choices after each answer. Keep optional availability separate from mandatory use. Test on new documents and include withheld decisions in the denominator.

## Replay and verification

The three ACES jobs were 2563254 (20 first readings), 2563299 (31 clarifications from the development cohorts) and 2563304 (14 fresh clarifications). All 65 requests returned receipts. Four fresh first readings consumed the full 3,584 completion tokens without valid output. No additional calls were spent on those cases.

The scripts require the existing study folders referenced by the [previous protocol](PHASE_C_GROUNDED_READER.md), plus the independent prompts and separate labels in the new local study folder. These artifacts and responses stay outside source control. The first command in each batch prepares an immutable plan. On a new cluster run, use the transport's `submit`, `status` and `fetch` actions in order on that batch before preparing dependent calls. Existing receipts allow the following offline replay.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.run_constraint_reader baseline
.venv/bin/python -m scripts.run_constraint_reader archive
.venv/bin/python -m scripts.run_constraint_reader fresh
.venv/bin/python -m scripts.score_constraint_reader archive
.venv/bin/python -m scripts.score_constraint_reader fresh
.venv/bin/python -m scripts.report_constraint_reader
```

The batch paths under `output/constraint-reader-20261216` are `baseline/review`, `archive` and `fresh`. For example, `.venv/bin/python -m scripts.prompt_20b_transport status --root output/constraint-reader-20261216/fresh` checks the last batch. Each score command also supports `--freeze-only` to record decisions without reading labels.
