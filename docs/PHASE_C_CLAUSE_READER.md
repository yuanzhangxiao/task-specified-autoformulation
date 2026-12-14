# Interpreting public requirements one clause at a time

December 14, 2026 · [Paired report](../output/clause-reader-20261214/REPORT.html) · [Previous reader and cohort](PHASE_C_HYBRID_PUBLIC_READING.md)

## Question

Can GPT-OSS-20B identify the right obligations in scientific prose before it assigns them mathematical roles? The previous reader filled three named slots, with an option to leave each unused. This experiment removes the named slots. It also changes segmentation, separates the policy questions and combines classification with assignment. A difference measures the package of changes. It cannot isolate any single cause.

The eight paired tasks are a development sample of difficult cases. The two wordings of each task share the same data and reference. The reference assumes that the rewrites preserved the requirements. There is one draw per question. We report original and rewritten texts separately.

## Algorithm

1. Read the public prompt and named channel groups from the training interface. Join wrapped prose and assign IDs to sentences and list items. Keep every section. No prompt lookup, numerical values, task identifier, previous answer from a different text or reference requirements enter the model requests.
2. Ask three independent questions for each text. Which clauses identify the concrete scientific relationships? Which external inputs must or must never drive the model? What does the text specify about initial conditions and signs? A claimed positive requirement needs a citation. The mechanism extractor can return an empty list and can group several clauses supporting a single obligation.
3. For each selected group, ask a fresh question with the group highlighted in context. Accept a typed relationship with the applicable channel roles, a decision that there is no requirement, or an unresolved answer. The response grammar restricts role names to the available channel groups. It does not require two different mentions to describe two mechanisms. Repeated identical relationships block admission. Preserve missing replies as failures.
4. Assemble a provisional interpretation and keep the established deterministic routes unchanged. Reject unresolved fields, missing references and inconsistent roles. Preserve the earlier distinction between input use and a particular input-to-target path. A task can require using an input without prescribing the equation that uses it.
5. Where the existing constructor supports the interpretation, preview up to 24 models using only training data. Run the same structural and data checks as in the previous comparison. Record the model hashes before scoring the interpretations. No new fitting, equation revision or model selection occurs.
6. Separately assess mechanism precision and recall, the input and initialization policies, full agreement with the existing labels and whether the constructor returned any models. Retain counts of incorrect interpretations that nevertheless produced models. A correct interpretation can still describe a family the constructor cannot express.
7. Optionally score citations against a separate review of the public texts. Another agent saw the texts and channel groups without the new readings or previous replies. It identified alternative supporting passages for each affirmative or prohibitive claim. A location match requires all the clauses of one alternative in one citation group. This score alone says nothing about the accuracy of the assigned roles. These annotations are evaluation data and are never used by the reader.

The typed vocabulary remains finite. The interpreter cannot certify the meaning of a citation or express arbitrary new mathematical requirements. The transport allows up to eight groups per text and eight citations per group. The 56-request cap on the second batch is a hard stop before submitting any follow-up if the total is excessive. The deterministic reader has priority even when the provisional interpretation differs.

## Reproduction

The earlier paired manifest, independent public rewrites and training packets are required. Local experiment artifacts and provider replies are kept outside Git. The optional citation assessment additionally requires the independent review JSON in the experiment directory.

```bash
export PYTHONPATH=src:.
root=output/clause-reader-20261214
.venv/bin/python -m scripts.run_clause_reader extract
.venv/bin/python -m scripts.prompt_20b_transport submit --root "$root/extract"
.venv/bin/python -m scripts.run_clause_reader follow
.venv/bin/python -m scripts.score_clause_reader --support-review "$root/support-review.json"
.venv/bin/python -m scripts.report_clause_reader
```

Use the same root to resume with `follow`. The first batch is submitted explicitly. The controller verifies all cached replies before preparing the second one. Each batch uses an immutable remote submission directory, and each generation reserves its receipt before calling the server. On uncertain scheduler acknowledgment, check `scripts.prompt_20b_transport status` with the original stage directory. Scoring can be repeated locally with no provider access. Omit `--support-review` to reproduce the primary comparison without the separate evidence assessment.

The regression check uses `scripts.check_hybrid_reference --root output/clause-reader-20261214/reference`. It rebuilds the existing decisions from saved training fits and verifies the resulting validation forecasts. Validation is excluded from the interpretation and construction experiments. The test partition stays closed.

## Exploratory replay

The first batch selected the same passage repeatedly in three texts. This suggested a secondary calculation before the classification replies arrived. When two resolved entries have the exact same ordered citation IDs, relationship type and complete channel assignment, count the relationship once. Keep different evidence, different roles and unresolved entries separate. Run the same checks on the reduced list. The original results remain the primary comparison. This replay uses no additional model calls and no new information about what the text should mean.

## Matched response-order control

The default request writer alphabetizes JSON object keys. In the primary run the response grammar consequently put `area` first for a storage claim, `baseline` first for a removal claim and `kind` first for abstention. None of the 36 answers selected a storage or delayed-removal type. This is a plausible interface effect. The comparison below was designed after seeing those answers.

Repeat just the role questions, moving `kind` to the front of every alternative. All other fields stay in their original order. The staging code checks that restoring the previous order reproduces the original serialized request. Ordered requests have an extra order-sensitive digest, and the internal receipt IDs differ across runs. The model never sees these IDs. Both runs use the same first-stage responses, prompts, choices, temperature, seed, model revision and token limit. A single comparison cannot exclude variation from the serving runtime.

```bash
.venv/bin/python -m scripts.run_clause_reader kind-first
.venv/bin/python -m scripts.prompt_20b_transport submit --root "$root/kind-first/resolve"
# Once the job completes
.venv/bin/python -m scripts.prompt_20b_transport fetch --root "$root/kind-first/resolve"
.venv/bin/python -m scripts.score_clause_reader --kind-first --support-review "$root/support-review.json"
.venv/bin/python -m scripts.report_clause_reader
```

The primary answer and its field scores remain unchanged. The HTML report shows both sets of role decisions. The repeat shares the cost of extraction with the primary run. Eight of the 36 follow-ups repeat a request because separate claims cited exactly the same passage. Each response has its own receipt. The repeated questions measure a failure mode of the proof-of-concept protocol and should not be treated as additional independent test cases.

## Results

All three ACES jobs finished successfully. All 120 responses passed schema validation. The 48 extraction calls used 122,814 tokens. The 36 original role questions used 97,972 tokens and the 36 ordered repeats used 103,557 tokens.

| Reader | Correct roles out of 22 | Correct roles among returned claims | All fields out of 16 | All fields after merging |
| --- | ---: | ---: | ---: | ---: |
| Previous fixed slots | 11 | 11/33 | 1 | Not measured |
| Clause extraction with alphabetical fields | 9 | 9/19 | 1 | 2 |
| Same extraction with type first | 17 | 17/34 | 1 | 3 |

The extractor located the reviewed evidence for 21 of 22 mechanisms. The three contributions to one balance were separately cited in one rewrite. The alphabetical run identified 10 of 22 mechanism types, the type-first control 21 of 22. The two counts of 21 measure different things. The latter gives credit for a correct type even if it was assigned to an incorrect excerpt or to the wrong variables.

The type-first reader correctly assigned both mechanisms on the original named T2-hard task. It still missed the causal initialization instruction. The identical sentence appears in 14 texts. The reader recognized it in seven and cited a reviewed supporting passage in only four. All eight statements of common hidden preparation were recognized and supported. Three delayed-removal assignments used the same variable as regulator and depleted stock. In both wordings of the disconnected storage task the reader identified the local mechanism but left the isolated input unspecified and missed the sign constraint.

Only the original anonymous hard balance passed the complete field check before merging. After merging, the type-first replay matched two more field records, both device rewrites. Only the balance also located all reviewed citations. The generic preview could not construct those mechanism types using the supplied roles. No additional models entered fitting. The separate regression check reconstructed all 24 existing contracts and four abstentions and reproduced all 20 validation forecasts from 508 archived fit receipts.

Keep the type-first order for future comparisons. The results support testing a separate decision about *which channel fills each role* after classification, with mutually exclusive roles encoded in the schema. An independently checked instruction about initialization should stay separate from evidence of hidden preparation. There is no evidence here for replacing the existing deterministic routes.
