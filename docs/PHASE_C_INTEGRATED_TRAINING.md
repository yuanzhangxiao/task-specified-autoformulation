# Phase C · Integrated training and specification checks

December 17, 2026 · Milestone A · Development policy `integrated-training-1`

[Integration criteria](PHASE_C_INTEGRATION_STATUS.md) · [Fitter](PHASE_C_CANDIDATE_FITTING.md) · [Astra's disputed clauses](PHASE_C_BLIND_PATHWAY_REVISION.md) · [Graph controls](PHASE_C_TRANSFER_PANEL.md)

The [command](../scripts/run_integrated_training.py) starts with public prose and a training fold. It outputs a decision for that fold. A selection also produces a model that can forecast from initial readings and declared signals. A review request or unresolved fit can end in abstention. This is a development candidate for the next rehearsal. The earlier frozen reference remains available.

## Reproduce one decision

Run from the project root with the project environment active. These are reduced engineering settings.

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m scripts.run_integrated_training \
  --task cstr-easy --limit 2 --calls 150 \
  --root output/integrated-training-dev/cstr-easy
```

The other aliases are `cstr-hard`, `t2-easy`, `t2-hard` and `basin`. A full public release directory **name** is also accepted. The task name locates the files. All decisions use contract fields, measurements, graph properties and numerical evidence. Neither a supplied equation nor a historical fit is accepted. There is no network or LLM stage.

Use a new root for each task, policy or fold. Repeat `--omit train_...` for each event to exclude. The complement alone enters interpretation, matched comparisons, graph construction, initial guesses, scaling, all fits and selection. The command never scores omitted events. The full-training default omits none. Leave-one-event-out scoring and development scoring belong to a separate locked evaluation.

Rerun with identical arguments to verify completed records and resume at the first incomplete stage. The lock allows one writer. The plan binds runtime versions, package source, launcher code, prompt, fold and policy. Source edits, a changed fold, or a broken digest stop execution. If a process dies inside a fit, that fit starts over. Each completed parent, continuation, revision list and child has its own checkpoint. Only a valid terminal `decision.json` authorizes using an export.

## Which evidence can stop the workflow?

The deterministic [reader](../src/autoformalism/research/prose_reader.py) tries the common interpretation and then the role-based interpretation. Unsupported interpretations abstain. The [specification check](../src/autoformalism/research/integrated_specification.py) preserves the reader's contract and distinguishes three outcomes.

| Finding | Action |
|---|---|
| Contradictory declared roles, incompatible identical histories, a measured response prohibited by the contract, or an isolated store exceeding its physical ceiling | Save witnesses in `intake.json`. Stop before construction with `review_specification_or_data`. |
| A matched response or checkable storage ceiling with no conflict | Continue. This is a limited check of those observations. |
| Insufficient variation, no identifying contrast, or a preparation outside the assumptions | Record uncertainty. Continue under the original specification if the remaining interfaces support it. |

For matched starts and otherwise identical supplied histories, a ban forces the two predictions at a target to coincide. If observations differ by \(g\), at least one absolute error must be at least \(g/2\). The diagnostic allowance is 1% of that target's pooled training standard deviation. The check assumes common causal preparation, accurate supplied histories, common interpolation and this point allowance. A discrepancy could instead reflect an incorrect initial-state assumption, an omitted input or data error. The ceiling for an isolated constant-area store uses the initial level plus integrated local inflow divided by area, assuming nonnegative discharge. Failure to exceed the ceiling cannot establish isolation.

A structured `forbidden_inputs` list bans every use of the named inputs. A `forbidden_paths` entry such as `{"source":"u","target":"y"}` bans even indirect influence on that target. An effect on another target alone cannot refute it. The graph check also screens time-zero dependencies. A missing instruction, a local sign or a required delay never creates a ban. These optional fields are available to structured readers. Arbitrary negated prose still requires competent interpretation.

The runtime never amends a prompt, deletes a required mechanism, or diagnoses the cause of a conflict from prediction error alone. Numerical comparisons may generate hypotheses. They have no authority to change the scientific task. The common fitter currently requires positive or nonnegative target domains. An unspecified domain is reported separately as `unsupported_target_domain`.

## One bounded policy

1. **Construct.** Keep up to two parents by default (allowed range 1–24). Use the [ordinary constructor](PHASE_C_COMMON_CONSTRUCTION.md) and reserve up to one slot for an isolated measured source driving a delayed response. Require a suitable nonnegative varying level, an actual graph binding and a private upstream coefficient. Try the prescribed routes first. Additional driver connections need a matched training contrast and remain hypotheses. For coupled storage, consider the 36 outlet combinations and diversify the measured outlet exponent before filling remaining slots. Record the shortlist, exclusions and placement in `roster.json`.
2. **Check before optimizing.** Each graph must pass the required-route and history checks. The structural NMSE lower bound is separate evidence. It can hold even when a numerical fit is unresolved. A failed required route spends zero optimizer calls and may trigger a route repair.
3. **Fit.** Use the declared start and one seeded perturbation (seed 100), or a single replay for fixed parameters. The default per-start ceiling is 1,500 search evaluations (allowed range 6–1,500). Reserve one third, rounded down, for the protected objective. Initial fitting uses equal event weights and each target's pooled training SD. The protected fit gives rare events four times the event weight, reserves 20% of a marked event-target's mass for its landmarks and incorporates missed intervention contrasts. The reported NMSE averages squared standardized errors after time zero equally by target and event. See the [exact stopping and safeguard rules](PHASE_C_CANDIDATE_FITTING.md).
4. **Recover once.** Only `continue_fit` or `check_numerics` opens [one retry](../src/autoformalism/research/integrated_recovery.py). Continue each pooled start separately on twice the finest attempted pooled resolution. If the two warm vectors coincide, use the original starts. Each receives at most the smaller of 500 and the original allowance. The optimizer can reserve room for measured grid differences. External checks keep their original limits. A failed retry preserves the unresolved parent. A successful retry still needs admission.
5. **Revise once.** Seal the menus for all parents before fitting any child. Allow at most five trials per parent, including a same-equation restart when the parent can be fitted. Apply the identical fit and retry ceilings to each trial. An ineligible parent cannot win by default. No child generates a further round.
6. **Select or abstain.** Require `retain`, independent terminal agreement where applicable, resolved numerical diagnostics, supported mandatory contrasts, public compliance, an independent replay and a training mean NMSE at most 0.1. Weak sensitivity is disclosed and allows a prediction, without making the parameter vector unique. Preserve previously satisfactory responses. Rank passing trials within a lineage by added parameter count, then NMSE, then identifier. Keep an admissible parent when its error is no higher than the selected trial's. Across lineages minimize training NMSE, then parameter count, then identifier. Record one decision even if no candidate qualifies.

With default settings the upper bound on counted optimizer calls is \(2\times6\times2\times(1500+500)=48{,}000\). Search counts include retry calls. Local sensitivity work is counted separately. Construction proxies, diagnostic calculations, independent replays and elapsed time are outside this count.

## How the workflow chooses an edit

The [revision dispatcher](../scripts/integrated_revision.py) uses the graph and evidence in the fitted record. It preserves typed storage balances.

- A required input without a route can prompt direct, delayed or combined effects, or a generated intermediate when a supplied trajectory already explains the response. The original graph is structurally ineligible. The child must reproduce the observed contrast.
- A certified conflict between a common decay rate and the required isolated response permits an independent rate trial. This deduction can precede numerical convergence. A control-only conflict cannot justify this edit.
- For a recognized delayed path, require satisfactory upstream behavior, the same downstream peak errors in the same direction across starts and a two-grid exclusion of the fixed-rate gain repair. Try a cascade and parallel linear, saturating or cooperative responses. Refit the full graph. Check the nominated contrasts and verify that cutting the transfer gain removes the matched response. The earlier diagnostic's fitted vectors and artificial stress cases never enter the shortlist.
- Otherwise a settled, repeated feature miss can trigger a bounded search over added memories. Recheck the originally nominated points even if the child detects different ones. Require more than 10% reduction in standardized point MSE and compliance with the original point tolerances.

Compare edits against the parent on a common resolution and protect the actual exported trajectories too. Preserve each target's worst event, prior reversals and adequate contrasts. Other event and target errors have the fitter's 10% allowance, with 5% on overall NMSE and the existing roundoff tolerance. An edit can fail despite improving the mean. Conditional proofs authorize trials only.

## Forecast interface

```python
from pathlib import Path
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.integrated_forecast import predict

root = Path("output/integrated-training-dev/cstr-easy")
decision = sealed_read(root / "decision.json")
if decision["status"] == "selected":
    model = sealed_read(root / "model.json")
    assert decision["model"] == model["artifact_sha256"]
    forecasts = predict(model, events)
```

Each element of `events` contains `time`, `inputs`, `auxiliaries`, `covariates` and one scalar per target under `initial`. Supplying a future target array fails the interface check. Replay uses the original graph, formula and initializer bindings in `spec` and the final parameters in `fit.parameters`. The construction values in `spec.formula.parameters` are initial guesses. Prior to publication the resulting forecasts must match every saved training prediction exactly.


## Engineering results on December 17

The [local report](../output/orion-integration-20261217/REPORT.html) includes every training event for the exported model or for the lowest-error provisional parent after abstention. The runs used package source from `e8169f0e` plus this milestone's changes, excluding concurrent, unrelated development in the shared checkout. Full training sets, two parent slots, 150 calls per start and a retry ceiling of 150 were used throughout. Each of the five decisions reproduced on resume. For both selections an independent clean run reproduced the decision and byte-identical model export. No development validation or blind test data entered these checks.

| Public task | Decision | Training NMSE | Search calls, including retry | Retry subset |
|---|---|---:|---:|---:|
| Coupled basins, clean | Selected first graph | 8.2384e-6 | 64 | 0 |
| CSTR-easy | Selected measured-intermediate repair | 5.4088e-8 | 477 | 200 |
| CSTR-hard | Abstained | 0.006546 provisional | 1,066 | 466 |
| T2-easy | Abstained | 0.012662 provisional | 1,200 | 600 |
| T2-hard | Abstained | 0.179215 provisional | 1,000 | 500 |

Provisional values describe the lowest-error parent retained for inspection. Declined retry vectors remain visible in their receipts. All six parents on the last three tasks lacked confirmed independent terminal agreement. Several exhausted the reduced allowance. On the first CSTR-hard parent, both pooled starts terminated in the retry but both protected searches hit their ceilings. A low mean error cannot resolve this. The CSTR-easy repair added a state for the jacket temperature driven by the jacket-feed and reactor temperatures. This restored the omitted required input.

Across 28 public training packets, 24 had an executable interpretation. Seven had at least one applicable check with no conflict. The other 17 were inconclusive. No original interpretation triggered the conflict gate. Four unsupported readings and eight readable contracts with unspecified target domains received explicit abstentions without fitting. These results concern intake. No claim of 16 successful fits follows.

In a separate in-memory challenge on T2-hard, a hypothetical ban on administered insulin influencing measured insulin contradicted `train_003` and `train_015`. At minute 44 the two readings were 229.512 and 245.504. The implied minimum error of 7.996 exceeded the allowance of 1.115. This check preserved the original prompt and required paths. It demonstrates a disputed interpretation under assumptions. The data alone cannot identify the unique intervening mechanism.

### Comparing with Astra's rehearsal

Run the following after a terminal decision.

```bash
python -m scripts.audit_integrated_contrasts --root output/integrated-training-dev/cstr-easy
```

The [read-only audit](../scripts/audit_integrated_contrasts.py) applies the same recorded-difference calculation as Astra's [parallel rehearsal](../output/revision-rehearsal-20261217/REPORT.html). It reads only bound checkpoints and checks each distinct independence or current-value witness once. A match requires the same sign and an absolute error in the difference at most twice the per-point allowance. An empty comparison reports `no_witness`. The result describes a fitted vector. A miss cannot prove that every vector on that graph would fail.

Both provisional CSTR-hard parents got all six directions right and matched 1/6 recorded differences within tolerance. The T2-hard parents got 4/5 and 2/5 directions right respectively. Each matched 0/5 within tolerance. For example, the second T2-hard parent predicted a change of −22.14 versus +15.99 at minute 44. The remaining three tasks lacked this kind of identified contrast. In particular a strong T2-easy trajectory fit would still leave attribution open when other signals change alongside an intervention. The audit lists declared targets and unconfirmed input responses separately.

Astra's parallel implementation tests strengthened response paths, a distinct recovery strategy and stricter final contrast checks under its own budget. It also abstained on CSTR-hard and both T2 tasks. Keep the two experiments separate. The present audit is advisory. Decide before the next rehearsal whether a quantitative contrast tolerance should veto a forecast or prompt a targeted fit. The 1% setting has no noise calibration.

On four synthetic delayed-response controls the reserved graph entered fitting on every case. In the saturating case the diagnostic triggered an unchanged refit and four alternatives. At this small budget none qualified to replace the parent. The parent passed the ordinary forecast gate despite its local discrepancy. This illustrates why open scientific questions and forecast eligibility need separate fields.

**Next milestone.** Pin a common constructor, retry allowance, contrast policy and folds before the larger T2-easy and CSTR-hard rehearsal, with T2-hard as the stress case. Rebuild the whole pipeline inside every training complement. Keep official validation and test evaluation separate. Neither a global optimum nor end-to-end forecast coverage on the full roster has been established.
