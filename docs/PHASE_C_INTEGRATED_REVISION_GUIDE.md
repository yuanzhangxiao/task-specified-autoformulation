# Which checks can change an equation?

1 January 2027 · [Plan](PHASE_C_INTEGRATED_REVISION_PLAN.md) · [Local algorithm](PHASE_C_INTEGRATED_REVISION_METHOD.md) · [Initial screen](PHASE_C_INTEGRATED_REVISION_EARLY.md)

This is an experimental successor to the combined policy. The earlier releases remain reproducible under their own source locks. The successor can run as one policy without fitting all the comparison arms.

## Reading the inventory

The [original register](PHASE_C_INTEGRATION_AUDIT_REGISTER.md) asks 110 questions about checks and 68 about fitting. Some questions cover the same operation, some use mutually exclusive objectives, and some require information that a training-time decision must never have. [The disposition program](../scripts/information_revision/scope.py) assigns each question once. It rejects missing inactive items, duplicates and stale exceptions. Produce the searchable inventory with

```sh
python -m scripts.information_revision.scope --csv output/scope.csv
```

| Disposition | Checks | Fitting | Interpretation |
| --- | ---: | ---: | --- |
| Inherited | 49 | 26 | Existing consumer in its earlier scope, sometimes conditional or partial |
| Extended | 17 | 10 | An aspect of the question informs a new trigger, search, qualification or disclosure |
| Report | 8 | 2 | Can inform a reader without changing the trained model |
| Downstream assessment | 11 | 1 | Requires independent evidence or a scientific comparison kept out of selection |
| Specialist | 14 | 15 | Requires a different data or equation contract |
| Alternative | 11 | 14 | Competing policy, numerical approach or objective for a separate comparison |

Do not sum the first two rows to estimate how many tests executed in one fit. For example, checking for isolated parameters can conclude that none are eligible. Merely retaining a check is different from acting on it, and accepting a checkpoint is different from selecting it.

## New consumers and their boundaries

IDs refer to the register. In the experimental [source directory](../scripts/information_revision/), each decision has an inspectable result. The test links below cover the main success and rejection conditions. The limits are part of the interpretation.

| IDs | Consumer and consequence | What could remain unresolved | Regression tests |
| --- | --- | --- | --- |
| C10, C11, C35, C36, C94, C95 | [Evidence](../scripts/information_revision/evidence.py) constructs necessary groups of distinguishing histories. [Ports](../scripts/information_revision/ports.py) retains alternatives and blocks a graph invitation on a full-information conflict. | One rare contrast can suffice. It cannot identify a particular member of a tied group. Initial observations and covariates are matched exactly. No attempt is made to infer a more general initialization law. | [Information](../tests/test_integrated_revision_evidence.py), [paths](../tests/test_integrated_revision_ports.py) |
| C26 | [Catalogue](../scripts/information_revision/catalogue.py) tests the two initial streams. [Initial](../scripts/information_revision/initial.py) checks every realized start again before solving under either screened policy. [Regenerate](../scripts/information_revision/regenerate.py) can fill vacated positions. | Opt-in early arms. An empty shortlist is possible. The search does not enumerate the entire grammar. Later inherited stages use their own admission rules. | [Both streams](../tests/test_integrated_revision_catalogue.py), [alternate starts](../tests/test_integrated_revision_initial.py) |
| C30, C34, C37, C38 | [Stage inspection](../scripts/information_revision/stages.py), [local intervention](../scripts/information_revision/local.py) and [replay](../scripts/information_revision/checks.py) distinguish absent roots, failed activation and a silent fitted response. An outstanding structural contradiction can trigger a search without a mean-loss threshold. | An activation warning alone never establishes impossibility. No promise that the search finds or mandates a successful correction. The last model and warning survive if it fails. | [Cancellation](../tests/test_integrated_revision_checks.py), [local comparison](../tests/test_integrated_revision_local.py) |
| C31, C32, C33, C71, C96 | [Ports](../scripts/information_revision/ports.py) considers the source and simulated carriers, then upstream receivers. [Edits](../scripts/information_revision/edits.py) creates legal direct, interactive or filtered terms. It checks retained distinctions and mandatory routes after capacity cuts. | The derivative ranking may omit a useful nonlinear term, especially one silent to first order. A carrier must already receive the external information. | [Ranking](../tests/test_integrated_revision_ranking.py), [permutations](../tests/test_integrated_revision_invariance.py) |
| C39 | [Contribution](../scripts/information_revision/admission.py) requires a successful replay after deleting the introduced gain block with other fitted values fixed. | A failed deletion is an unavailable comparison, even if the generic reason contains `inactive`. Inspect the separate `active`, `issues` and `loss_change` fields. A positive deletion penalty cannot prove necessity under refitting. | [Failed deletion](../tests/test_integrated_revision_admission.py) |
| F21, F22, F23, F25 | [Ranking](../scripts/information_revision/ranking.py) projects through existing trajectory sensitivities. [Transport](../scripts/information_revision/edits.py) preserves parameter roles. The solver can optimize old and new coefficients together. | Linear residual fits across designs rank starts only. They do not establish generalization, admissibility or global convergence. | [Sensitivities](../tests/test_integrated_revision_ranking.py), [local recovery](../tests/test_integrated_revision_recovery.py) |
| F29, F33, F35 | [Response residuals](../scripts/information_revision/waveforms.py) give each affected target and distinct matched design weight. [Recovery](../scripts/information_revision/recovery.py) puts this loss in slot 2, counted from zero. It also penalizes excess error relative to protected levels. | Only available on a funded recovery slot with a contrast. Repeated pairs do not supply independent evidence. Full nonlinear vetoes remain decisive. | [Duplicate designs](../tests/test_integrated_revision_waveforms.py), [bounded fitting](../tests/test_integrated_revision_recovery.py) |
| F34, F49 | Slot 1 in [recovery](../scripts/information_revision/recovery.py) may restrict updates to private coordinates. [Admission](../scripts/information_revision/admission.py) requires exact companion replay in that case. | Conservatively disabled for shared affected outputs, uncertain parameter ancestry or changed base structure. | [Isolation](../tests/test_integrated_revision_recovery.py) |
| F42 | [Precision retry](../scripts/information_revision/resolution.py) reviews the same parameters with denser integration after a pure mesh failure. [Service](../scripts/information_revision/serve.py) honors that resolution. | Opt-in sensitivity for plain ODEs. A scalar addition, a quantitative limit or an opposing-recovery clause makes the denser review ineligible. No relaxed thresholds, retries for domain failures or increased fitting cap. See the [checkpoint correction](PHASE_C_INTEGRATED_REVISION_RECHECK.md). | [Mesh](../tests/test_integrated_revision_resolution.py), [binding](../tests/test_integrated_revision_recheck.py), [issuance](../tests/test_integrated_revision_serve.py) |

C54 and C97 are reporting-only. For known Gaussian marginal errors the radius for each of \(M\) post-start measurements is \(\sigma_i\Phi^{-1}(1-\alpha/(2M))\) plus a numerical allowance. A forced-equality pair separated by more than the sum of its two radii contradicts the model's mean restriction on the simultaneous event. A union bound covers all comparisons on that grid without requiring independent errors. It requires the stated marginal tails, exact matched starts, exact inputs and common preparation. It does not estimate a posterior probability of any graph. A declared bounded-error contract can substitute deterministic radii. The clean fitting path stays closed to noisy inputs.

[Interval masking](PHASE_C_INTEGRATED_REVISION_DIAGNOSTIC.md) is a separate diagnosis. It cannot change the primary estimator. The [follow-up](PHASE_C_INTEGRATED_REVISION_MASK_PLAN.md) uses this diagnosis only in an isolated development control, with no service or scores for new events.

## Running one task

Use the project's Python environment and a dense public training packet with its independently supplied, approved reading. The release supports shared coefficients, measured starts, common hidden preparation, linear interpolation of supplied signals, one or two measured outputs and the inherited safe role grammar. Unknown text and physical identity remain separate from formal support. No solver uses names, row positions, example-specific parameters or values from other assignments to choose a repair. A deterministic ordering can resolve numerical ties. Such a choice cannot identify the scientifically correct source.

```sh
python -m scripts.information_revision.single fit \
  --packet "$PACKET" --request "$READING" --root "$NEW"
python -m scripts.information_revision.single fit \
  --packet "$PACKET" --request "$READING" --root "$NEW" --verify
python -m scripts.information_revision.single predict \
  --packet "$PACKET" --request "$READING" --root "$NEW" \
  --pin "$PIN" --schedules "$INPUT_ONLY" --dest "$FORECAST"
```

Use the returned `pin` for prediction. The schedule batch carries measured starts and input histories. Predictions are verified in both orders. A failed model requests the next admissible complete forecast. A last-resort persistence curve repeats the measured start. No substituted trajectory earns a scientific endorsement.

The default is the joint late repair with the original initial streams, standard precision and no remote access. Use `--early screen` or `--early regenerate` to test a different initial policy or `--refine` for the mesh sensitivity, in separate directories. Keep options fixed on resume. These switches do not select among policies after evaluation.

With `--model` and a registered `--repetition`, the [offline interface](../scripts/information_revision/single.py) can emit an initial invitation. Submit only a response to that exact sealed plan via `--initial-reply FILE SHA256`. Resume with the same settings. If a later fitted residual triggers a function invitation, answer that particular request via `--function-reply FILE SHA256`. The second call depends on the earlier fit. The graph revision itself remains deterministic. No remote operation is performed here. [Offline test](../tests/test_integrated_revision_single.py).

## Keeping the two Python entry points separate

The original study package used the same import name as the older `scripts/integrated_revision.py`. The full project tests caught the shadowing. The older file is unchanged and handles its earlier workflow. Use **`scripts.information_revision`** for the experimental constructor, reports and new jobs. The change moved the 38 study files and updated three absolute import statements in `checks.py`. It changed no model, ranking rule, coefficient, numerical check, scoring function or policy.

Module names and source bytes participate in identity checks. The original executable has digest `1fc1bcc4a840de3206b9a4059cbdf3a2b740670640af36027e88499afed8f36b`. The standalone package in its new namespace has digest `4949c6f411311e910b75b055f20b06a518edec6b27f2389ffb4e7f0d3ac853ea` in the original environment. A new job needs its own directory. Historical receipts retain their original identity and must never be relabeled.

For exact study replication only, the local study's `verify-training.sh` and `verify-results.sh` run the archived 38 Python sources from Git commit `ae46d964`, tree `2109ccece0aa8e4fa6bcb85948f030b3cf5e32fc` at `scripts/integrated_revision/`. The import directory is isolated inside each verification process. Keep it off the ordinary Python path. Registration and checksum checks remain mandatory. The [namespace regression tests](../tests/test_integrated_revision_namespace.py) check source resolution, the legacy policy and receipt, and the new constructor together.

## Reading a trial

* `initial/menu.json` records before-shortlist statuses, retained slots and alternatives. `initial/receipts.json` records each distinct start, its charges and cache provenance.
* `groups/<digest>/chain.json` contains the four stage diagnoses, regressions, work and invitations. `late/starts.json` within that group records the parent, declined offers, ranking and funded starts.
* `late/arms/<arm>/slot-*.json` contains per-checkpoint reviews. Compare solver termination, activity, removal penalties and external vetoes with the final choice in `decision.json`. A replay receipt authenticates a numerical calculation, without claiming global optimality.
* `case.json` binds the exported model and replacement order. For the matched development comparison, the six local arms refer back to the original post-language parent in the corrected archive. The three upstream arms use their separate deterministic continuations.
* The [accounting tool](../scripts/information_revision/account.py) rechecks the decisions, then [activity](../scripts/information_revision/activity.py) counts invitations, slot use, failed removal tests, numerical retries and selected changes. A charged solve can be shared. Do not sum the physical work of all arms as if they ran independently.
* [Adaptive replay](../scripts/information_revision/adaptive_audit.py) checks the six local selections on training schedules for every assignment with a funded new proposal. The scalar interpreter uses physical latent levels and DOP853 restarted at every input knot. Its RMS and signed errors refer to measured outputs on the original grid. Scalar additions and absent ODEs are explicitly outside this secondary check. It cannot change a model or decision.
* After scoring, [tables](../scripts/information_revision/tables.py) exports all fits, contrasts, individual forecasts and raw adverse changes. Groups are bound to historical training decisions. Neither reporting program supplies a candidate or a selection.
