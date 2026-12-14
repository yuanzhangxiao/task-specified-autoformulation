# Does the interpreter survive a change of wording?

December 13, 2026 · [Task pairs, model responses and prior forecast replay](../output/hybrid-public-reading-20261213/REPORT.html) · [Previous sequential experiment](PHASE_C_SEQUENTIAL_INTERPRETATION.md)

## Scope

One writer, a separate Codex agent, received the eight distinct original public texts and instructions to preserve their meaning. The writer had no conversation history, interpreter code, model results, labels or training observations. The writer changed the organization and wording of the scientific tasks and data descriptions and retained the standard C–F appendix where present. The experimental copies live outside the releases. The independent storage task received a complete rewrite.

The prompts represent 12 development variants that had previously exhausted one reader. This is a deliberately difficult sample. Each original and its rewrite share a task and a training set. There is one draw per question. A rewrite that changes the role of a measurement or the meaning of a requirement would invalidate the comparison. The archived operational labels presume the same meaning. Readers can inspect each text pair in the report.

## Decision procedure

1. **Preserve supported interpretations.** Try the two previous deterministic readers in their original order. Return an established contract if either succeeds. Measure 20B on all 16 texts to avoid testing only on the remaining failures.
2. **Read the text.** Give GPT-OSS-20B the entire numbered text and the column groups from the training interface. Do not send measured values, previous outputs from other texts, task identifiers, or reviewed mappings. For each external input distinguish required use from availability and exclusion. Ask separately about measured initial readings, hidden preparation, causal initialization, explicit target signs and up to three required scientific relations. Every positive claim needs a line reference. An unsupported or unresolvable obligation should be marked unresolved.
3. **Bind each relation.** Use the first answer to generate a separate question for each active relation. The schema permits only roles relevant to that relation. For example, a delayed removal has a regulator, a quantity depleted, a rate and a possible supplied baseline. A model may represent the rate internally. A use requirement alone creates no destination edge.
4. **Validate and keep provenance.** Check receipt identities, structured answers, references, channel categories, duplicate relations, role distinctness, availability at time zero, and selected contradictions. Store the source text, measured facts, constructor assumptions and numerical policy separately. A cited line can be irrelevant. The runtime does not certify entailment in general prose.
5. **Preview equations.** The fallback proposes a provisional construction input. Run the existing constructor on training data alone, allowing at most 24 shortlisted models per text. Filter by the existing structural and training checks. Also require the proposed removal rate to reach its depleted quantity, even when the rate is measured. This dependency check leaves sign and magnitude unverified. Constrain positive filtered rates and additive baselines as family choices. Do not infer compatible units from similar words. This conservative preview disables equal-unit differences. All previous decisions retain priority.
6. **Seal and audit.** Freeze both answers and the hashes of constructed candidates before reading reference labels. Compare the unordered collection of relationships, including duplicates. A wrong extra claim prevents exact agreement. Report agreement with the earlier representation and the expanded assessment separately. The latter requires the sign and initialization checks and no unresolved or uncited mandatory claims. Mark as a new recovery only a rule abstention with expanded agreement and at least one surviving model. Report mismatched previews too. No new forecasts are selected in this experiment.

The extended assessment derives sign and preparation labels from the original texts after construction. The measured starting value is explicit for the common-preparation and local storage tasks in this cohort. The storage prompt implies causal access and does not explicitly demand a causal latent map, so its causal-initialization field is excluded from the expanded comparison. Legacy exact agreement includes the optional baseline role. The details show the result when this convention is excluded.

## Controls

The original dispatcher returned 11 contracts through the first reader and 13 through the second, with four abstentions. Rebuilding all public inputs and replaying 508 archived fit receipts reproduced the same 20 selected models. Reintegrating with the saved parameter vectors reproduced their complete validation curves, NMSEs and independent mechanism audits. The source digest differs from the earlier build. The numerical runtime, budgets and inputs matched. No refitting occurred and the test partition stayed closed.

On the eight paired tasks the deterministic readers accepted four original texts and abstained on every rewrite. The rule-only control was frozen independently of the LLM results. The scientific interpretation and the equation constructor can fail separately. A correct description of nonlinear feedback or a three-part balance may still leave the constructor without an appropriate family or specific drivers.

## Execution and resume

The local development packets, archived training receipts, staged cohort manifest and eight independent copies are required. The copies and cached responses are experiment artifacts, excluded from Git. The report includes the numbered texts. The first job contains 16 calls. The dependent batch has at most 48 calls. The immutable remote submission directory and local stage lock prevent duplicate submissions. Commands below are for a fresh run or resumption with the same inputs.

```bash
export PYTHONPATH=src:.
root=output/hybrid-public-reading-20261213
.venv/bin/python -m scripts.check_hybrid_reference
.venv/bin/python -m scripts.run_prose_reader reading
.venv/bin/python -m scripts.prompt_20b_transport submit --root "$root/reading"
.venv/bin/python -m scripts.run_prose_reader finish
```

The finish command waits for any previous controller to release the experiment lock, then checks cached receipts before requesting any follow-up work. A pending first job needs no resubmission. If a transfer was interrupted after writing a local intent, check the corresponding stage using `scripts.prompt_20b_transport status` and reconcile with the same immutable submission directory. Do not create a replacement run for an uncertain scheduler reply. Only the matching response receipts can complete a batch.

For offline inspection use the following commands after both batches arrive.

```bash
.venv/bin/python -m scripts.score_prose_reader
.venv/bin/python -m scripts.report_prose_reader
```

The report can also be rendered with `--pending` before any responses arrive. If the source tree changes between regressions, use a fresh regression output directory with `scripts.check_hybrid_reference --root` and pass that path to the report with `--reference`. Keep the archived fits and selections intact.
