# Choosing a reader for short scientific specifications

[Study report and individual interpretations](../output/selected-reader-v1/REPORT.html) · [Previous reading study](PHASE_C_STAGED_READER.md) · [Earlier sentence selector](PHASE_C_FORMAL_READER.md)

## Decision to make

Use one paired comparison of GPT-OSS-20B and GPT-OSS-120B to choose a reader for **short public descriptions of mechanisms with known channel roles**. Keep the established route for full benchmark documents. This experiment has no fitting stage, numerical trajectories or access to test data.

Each model reads the same 36 short specifications without highlighted requirements. Twelve older cases concern influences, twelve older cases mix processes and twelve further cases were written independently for this comparison. The first 24 informed development. Each group is reported separately. The fresh group has 20 reference statements, including permissions and prohibitions, and a document with no relationship requirements. It was prepared by another agent, without review by domain experts. The fresh prompt and answer files were fixed before either submission.

- Prompts SHA-256 `8d545af5f058d411f7a0afa2c84d90f85d2ba310097767b0997256aedcf24af3`
- Reference SHA-256 `237ea5cf6da36436b50f831cab42183d47e16b9498188fd34aca09d10d622b25`

The primary measure is the number of scientifically correct complete readings, including the inventory of explicitly named hidden quantities. Also report incorrect readings that would pass the runtime and those that would trigger review. Prefer the higher count on the 24 development cases, breaking ties in favor of fewer unflagged mistakes and then the smaller model. Use the fresh set to check transfer. With one sample per question and only twelve fresh cases this comparison is descriptive. Even a preferred reader can require user review.

## What each reader receives

1. Number the public sentences and pass them with the supplied channel names and roles to the earlier whole-document list question, unchanged. Request the sentence IDs and whether each effect is required, optional or forbidden. An explicit empty list is a valid decision. A missing or invalid reply triggers review.
2. Independently build the variable dictionary one sentence at a time, revisiting possible missing symbols. Keep explicit latent variables even if their first use precedes their definition.
3. In document order, classify the process for each selected passage. Show the complete dictionary, earlier decisions and only earlier context notes. In the previous experiment notes from later sentences could influence the classification of an earlier declaration. Qualify timing and feedback using wording in the selected passage.
4. Ask for the participants using the fixed vocabulary and available identifiers. Keep the staged reader's abstention options. Check the resulting records for incompatible roles, missing identifiers, unsupported qualifiers and conflicting obligations. A flag calls for clarification. There are no reference answers in this decision.

The selector was designed for directional effects. Some specifications ask for a storage or balance model. We retain the same question for all groups to measure this limitation. The method cannot identify every possible mechanism in free prose. It uses the existing vocabulary and supplied channel groups. Human review is especially useful if a statement is omitted, since a consistency check can miss omissions.

## What counts as a correct interpretation

A required delayed influence from x to y also satisfies the weaker requirement that x influence y. Repeating that weaker condition adds no scientific constraint. The score compares the sets of claims including these logical consequences. It does not infer a joint condition from two independently qualified paths. All other roles, delay and feedback requirements, optional effects and prohibitions must agree. A reversed arrow, a lost delay or an unsupported extra influence changes the result. Matching a hidden quantity requires its identifier. The evaluation does not demand the identical descriptive noun phrase.

Report separately the selected sentences, obligations, exact claim multiset and exact claims with matching evidence. Explicitly selecting no clauses when there are obligations is an incorrect answer. This treatment of an empty list is specific to interpreting natural language. It never relaxes construction admission rules.

## Reproduction

Both arms use the same seed 100, temperature 0.2, output schemas and limit of 3,584 completion tokens per call. There is a limit of 600 calls per model. The number of calls depends on the returned claims and any follow-up questions. The 20B server uses one H100 and the 120B server uses two. Checkpoint journals store reservations and final responses. A restart consumes saved responses and records an unfinished reservation as missing, without silently buying another call. A second submission for a known study is blocked by the remote intent. Only resume a stopped worker in its original directory, with the same manifest identity.

The original prompt sets and labels live under the earlier output directories and the new study's `fresh` directory. They are excluded from Git, as are the ACES receipts. From the repository root with the virtual environment active, run the following to replay a completed study locally.

```bash
export PYTHONPATH=src:.
python -m scripts.report_selected_reader
```

The report replays both journals, checks the completion hashes and freezes both sets of decisions before opening the answer files. An independent run requires the public inputs and the same code. Use `python -m scripts.run_selected_reader prepare 20b`, then the actions `submit`, `status` and `fetch`, and similarly for `120b`. The launcher is configured for the existing ACES project. An identical experiment reuses its recorded submission.

## Results and scope of the freeze

ACES jobs 2567182 and 2567185 completed. All 890 calls returned. Two 20B and four 120B completions reached the generation limit and stayed in the scores as invalid replies. All 72 document readings replayed locally with the same question bodies and runtime flags.

| Set | Model | Correct sentence set | Meaning correct, even if flagged | Correct and cleared | Wrong and cleared | Flagged for review |
|---|---|---:|---:|---:|---:|---:|
| Earlier influences | 20B | 9/12 | 6/12 | 5/12 | 2 | 5 |
| Earlier influences | 120B | 12/12 | 9/12 | 9/12 | 1 | 2 |
| Earlier mixed | 20B | 11/12 | 2/12 | 2/12 | 4 | 6 |
| Earlier mixed | 120B | 9/12 | 2/12 | 2/12 | 2 | 8 |
| Fresh mixed | 20B | 7/12 | 7/12 | 7/12 | 1 | 4 |
| Fresh mixed | 120B | 10/12 | 8/12 | 8/12 | 1 | 3 |
| All | 20B | 27/36 | 15/36 | 14/36 | 7 | 15 |
| All | 120B | 31/36 | 19/36 | 19/36 | 4 | 13 |

The list selector greatly reduced unsupported sentences. On the same 24 earlier documents, the previous sentence reader selected 50 of 50 relevant sentences and 62 extra sentences. With selection first, 20B still selected all 50 and added five. Its answers on the original twelve influence documents no longer reproduced the prior perfect location score despite the same selection messages and schema. The model revision and sampling seed do not ensure identical generation across serving runs.

The 120B reader won the development comparison with 11/24 correct and cleared, versus 7/24 for 20B. On the independent twelve, seven passed in both arms, one more passed only with 120B and four passed in neither. Both readers recovered 17 of 20 individual claims with their citations on that set. 20B returned 31 claims and 120B returned 27, including repeated claims. On the whole study, requiring exact claims with matching citations leaves 11/36 and 17/36 respectively.

**Pupil example.** Sentence 2 declares the hidden quantities x and y. Sentence 3 says y must respond to x with a delay. Both models selected only sentences 3 and 4 and extracted the exact two desired relations. The 20B dictionary initially appended “, unobserved” to each quoted name. Its follow-up returned the exact names. Two earlier warnings remained, explaining the one correct reading under review. This is a bookkeeping error, and its effect remains visible in the published counts.

**Limits.** On the earlier mixed set both readers passed only two cases. The selector sometimes split one multi-part requirement into several effects. The subsequent questions could not reliably distinguish those parts. In one unflagged 120B error it omitted a power station's energy balance while preserving an optional solar influence. In another, it turned “transfer time” into a delay requirement. A literal quote alone cannot establish that it supports an interpretation.

**Frozen use.** Use the GPT-OSS-120B setting in `autoformalism.research.short_specification` for draft short readings only. The `read(text, channels, ask)` entry point accepts the study's cached structured client interface. It returns the numbered text, interpreted contract and either `draft` or `clarification_required`. The 120B model revision is `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`. The paired manifest identities are `ede90177241d6643f097cb8caffbfdaa6cd3168af392d7c49597c424da942314` (20B) and `6c389491332a7d8084f1c8aee6de4a7da2d0f493400e24236c953e02dc571add` (120B). Four of the 23 unflagged 120B drafts were wrong. Show the extracted requirements to the scientist for confirmation before relying on them. The previous full-document interpreter and model construction routes are unchanged.
