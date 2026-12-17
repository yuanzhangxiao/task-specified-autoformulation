# Reading scientific requirements in four stages

December 16, 2026 · Phase C research · [Paired results and per-call records](../output/staged-reader-20261216/REPORT.html) · [Earlier interpretation study](PHASE_C_FORMAL_READER.md)

## What the interpreter has to preserve

A generic influence A → B requires a causal path. The path may be indirect. It does not specify a process, a sign or a formula. A mechanism requirement can identify additional participants and relations. For instance, when a regulator accelerates the loss of a stock after a delay, a graph with an arbitrary path from the regulator to the stock could implement increased production instead. A removal record identifies the regulator, the stock, the total loss rate if available, any independent component and the delay. A separate constructor and verifier must still give these quantities appropriate equations.

The finite language also represents threshold storage, balances with separate contributions and generic influences with timing and feedback qualifiers. A causal influence alone can be the entire requirement if the text says no more. The language does not capture every scientific distinction. For example, it cannot distinguish an exclusion of just the direct effect from an exclusion of every path.

## What changed

Both arms use the same public channel inventory and the same four logical stages. The inventory identifies measured targets, external inputs, supplied auxiliaries and fixed covariates. This experiment studies mechanism interpretation. It does not recover all column roles from unstructured text.

1. **Quantities.** Ask GPT-OSS-20B to identify each named quantity and quote its description. The runtime notices identifiers in parentheses, backticks and a few explicit declaration patterns. It asks about missing identifiers separately. A unit or a formatting convention may be dismissed. A hidden quantity must have a literal symbol and an associated quote in the same sentence. Keep unresolved declarations visible. This step allows an additional hidden quantity even if the pattern detector misses it.
2. **Obligation.** For each focus passage decide whether it requires, permits or forbids a relationship, only gives context, or is unclear. The reader may leave the participants undecided at this stage.
3. **Mechanism.** Ask which process the statement describes, allowing an unresolved answer. For influences and removals ask separately about time dependence. For influences also ask whether nonlinear feedback is specified. A quoted condition must occur in the focus passage. If the literal expression “nonlinear feedback” is dropped, flag the reading for review. This is a narrow vocabulary safeguard and does not detect arbitrary paraphrases or prove a quote is relevant.
4. **Participants.** Ask only for the roles needed by the chosen structure. Restrict identifiers to the current dictionary plus the applicable missing-role choices. Keep permissions and prohibitions. Check for incompatible assignments and conflicting obligations using the same compiler as before. Feed earlier decisions back into subsequent questions. The interpreter can abstain.

An extra question about a qualifier or a missing declaration is still a model call. The runtime never inserts an equation or picks a participant because the application belongs to a particular benchmark. The finite process vocabulary and English descriptions remain design assumptions.

## Two ways of supplying the text

The **whole** reader builds the dictionary from the document in one call. Each later request includes the whole document, the particular passage to interpret, the dictionary and preceding decisions.

The **sentence** reader makes two passes. First it reads each numbered unit in order, with a running dictionary. The first valid description is kept. The runtime can retain one exact context excerpt of at most 180 characters per unit, up to eight per document. The second pass sees only the current passage, completed dictionary, retained context and earlier decisions. The ledger stores force, evidence identifiers, mechanism and assigned roles. It is append-only. It cannot go back and reinterpret a previous choice.

This order allows a requirement at the start to refer to quantities defined later. It is deliberately less restrictive than irrevocably binding every role on first encounter. The original parser treats a heading or list item as a unit. A previously highlighted passage spanning several sentences stays together during the second pass. For documents without highlights, each numbered unit receives a separate obligation decision. The implementation assumes at most one relationship per such unit, with a ceiling of 12 active claims per document.

## Study design

* Sixteen earlier and twenty later short passages reuse the same supplied locations as the previous comparison. The stricter score checks the meaning of permissions and prohibitions as well as positive claims. Five passages intentionally leave participants unresolved.
* Twelve previous short specifications and twelve new ones supply no highlight. The earlier group contains only influences. Another agent wrote the new group with a mix of structures and supplied a separate answer key. Exact agreement requires every claim, no extra claims, the named hidden inventory and no unresolved issues. Evidence locations are checked separately.
* The sixteen existing long documents are eight original and rewritten pairs. We kept the earlier extraction of mechanism passages and the readings of other fields, including initialization and input use. The full score tests compatibility with that pipeline. We separately count previews in which the earlier constructor admitted a graph despite an incorrect reading. These are training-only previews. There is no numerical fitting.
* The two arms share the same structured decoder, model revision, temperature 0.2, seed 100 and maximum of 3,584 generated tokens per request. The number of calls differs. Only the new mixed group is a fresh assessment. The two arms are compared on identical cases. This is a paired pilot with one draw per call and correlated examples, including paraphrases. It cannot establish a general difference in model ability.

The job stages only numbered public text, channel names and any supplied passage locations under opaque identifiers. No reference labels, numerical trajectories, validation or test information are sent to ACES. The runtime validates every structured response, including during offline replay. The model's explanations are never executed. Missing or invalid responses remain in the results.

## Results and decision

The sentence reader used 1,756 calls and 2,051,874 recorded tokens. The whole reader used 710 calls and 941,280 tokens. Both identified the required U → Q telescope influence without adding a delay or nonlinear feedback. In the paired evaluation, neither reader recovered a single complete unhighlighted document.

| Cohort | Whole exact | Sentence exact | Whole exact without replacement pairs | Sentence exact without replacement pairs |
|---|---:|---:|---:|---:|
| Highlighted passages | 13/36 | 11/36 | 11/34 | 10/34 |
| Earlier unhighlighted influence documents | 0/12 | 0/12 | 0/8 | 0/8 |
| New unhighlighted mixed documents | 0/12 | 0/12 | 0/6 | 0/6 |
| Existing full documents | 6/16 | 5/16 | 3/5 | 1/5 |

Each reader selected all 50 required, optional or forbidden statements across the 24 unhighlighted documents. Each also selected 62 of the 64 other sentences. The whole reader labelled 60 of those 62 extra passages mandatory. The sentence reader labelled 61 mandatory. For example, both correctly extracted retinal activity x and muscle tension y as hidden variables, then interpreted their declaration as another required influence x → y. An accurate dictionary alone cannot prevent this error.

Scoring only the reference locations after the fact, the whole reader matched 35 of 50 complete claims, and the sentence reader matched 37. Ignoring extra lines and runtime flags while requiring the intended claims and hidden inventory left 12/24 and 15/24 respectively. This calculation uses the reference locations and never changes the frozen decisions. It cannot estimate performance when an automatic reader must find those locations. On the new mixed cases with replacement pairs excluded, both matched all intended claims and hidden quantities on only 2/6 by this diagnostic.

Separating type from assignment helped distinguish some processes. On the highlighted removal passages the initial mechanism choice was correct on 4/6 whole and 5/6 sentence readings. Neither produced a fully correct removal statement. A failed assignment can still leave the final record unresolved. For example, the whole version recovered every role on two removal problems but missed the required delay. The full-document preview admitted six graphs on one correctly interpreted disconnected-basin document in the whole arm and none in the sentence arm. Neither admitted a graph on a misinterpreted full document. The earlier reader matched 15/16 full documents. Its greater coverage justifies retaining it as the default.

Next, compare a whole-document list of operative sentence IDs against classifying every sentence in isolation. Require a short literal excerpt for each selected obligation. Keep an empty list valid. Test later role assignment on the selected text and include every extra or missing requirement in the score. The previous list-based approach succeeded on the earlier short influence documents. Its behavior on new multi-part processes remains an open question.

## Replay

From the checkout with the project environment activated, use the same working directory and retain the cached files from the previous studies. Public cases, independent references and ACES receipts stay outside Git.

```bash
export PYTHONPATH=src:.
python -m scripts.run_staged_reader
python -m scripts.staged_reader_aces replay
python -m scripts.run_staged_reader --freeze
python -m scripts.score_staged_reader
python -m scripts.report_staged_reader
```

The first command prepares a public packet. On a new run, use the transport's prepare, submit, status and fetch operations after preparing it. Fetch performs replay. A submission directory prevents duplicate jobs in the event of lost Slurm acknowledgment. Each generation has a reservation and a receipt. The worker verifies requests, schemas, code, case ordering and responses before reuse. A reservation with no response is counted as incomplete. The local freeze reconstructs both arms and records both sets of decisions before the separate scorer opens the answer keys. Do not launch again while a job with the same identity may still be running.

### Interruption and recovery for this run

Job 2565992 ran out of file slots. The first attempt saved 1,178 completed replies and 23 terminal reservations without answers. The responses were copied to the Mac mini. All 1,201 original files were also packed and verified byte for byte on group scratch before releasing their file slots. The archive is `af-checkpoint-8ecdf5b2/first-attempt-receipts.tar.gz` under the original ACES job directory.

The continuation used `scripts/recover_staged_reader.py` with the same model, seeds, inputs, code and schemas. It retained every completed response. Each original terminal reservation without an answer was separately recorded and given one identical replacement request. These 23 calls have unknown original token cost. Their replacements are included in the paired table. The report also excludes affected pairs as a sensitivity check. An interrupted reservation in the continuation is never retried automatically.

Job 2566339 used a copy of the verified recovery bundle at `/scratch/user/u.yx126462/af-checkpoint-8ecdf5b2` because the default remote home directory could not create a submission folder. The scheduler time limit was reduced to 21 minutes while pending. The continuation completed in 15 minutes 33 seconds. The compute node kept transient files locally and appended records to `progress.jsonl` on shared storage. The combined study has 2,466 final responses including 18 invalid answers. At most 2,489 physical calls could have reached the server. The first attempt and the reconstructed study have separate local directories. To replay this completed study, use the following commands instead of launching a new job.

```bash
export PYTHONPATH=src:.
r=output/staged-reader-20261216/recovery
python -m scripts.staged_reader_aces replay --root "$r"
python -m scripts.run_staged_reader --freeze --root "$r"
python -m scripts.score_staged_reader --root "$r"
python -m scripts.report_staged_reader --root "$r"
```
