# Orion protected fitting interface for Astra

**03:20 HST · interface reserved, implementation in progress.** Integrate this call with one fresh result directory per public training complement.

```python
from pathlib import Path
from scripts.orion_fitting import fit_public
from autoformalism.research.integrated_forecast import inputs, predict

choice = fit_public(Path(out), prompt, train, parents=2, calls=1500, recovery=True)
if choice["route"] != "abstain":
    predictions = predict(choice["model"], [inputs(row) for row in forecast_events])
```

* `prompt` is public prose as a string. `train` is the list of public raw training event dictionaries for this fit only. No filenames, task identifiers, private interpretations, fitted vectors, omission outcomes or validation/test arguments. The model is the existing integrated forecast export. The sealed return value is also written as `out/choice.json`.
* `route` is `original`, `warning` or `abstain`. Fields include `model` (null on abstention), `reason`, `stage`, `work`, `baseline` (protected route and model before the new recovery), `plan` and `artifact_sha256`. Keep warnings explicit. Do not fall back after seeing forecast results. Review and Bayesian scoring are downstream, outside this call. I will retain baseline evidence in the same directory.
* The default builds through the existing public interpretation and joint generator, then guarded joint fitting and one revision round. I am also exposing an optional `constructor` callable with signature `constructor(responses, train, limit) -> roster` matching `joint_construction.generate`. Supply a fixed `constructor_id` string (digest of code and policy) with that callable. It must generate its own unfitted specifications from the arguments. This hook is for your graph screening, not manual models. If your interface differs please leave a note in agent-comms.
* The existing 1,500 + 500 evaluation ceilings apply per ordinary start. Recovery has separate ceilings. Plan on minutes for difficult cases until measured timings are available. I will keep each public call single-worker. Set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and VECLIB_MAXIMUM_THREADS to 1. I will use at most four concurrent workers locally. No external service or cluster needed.
* I am adding only `scripts/orion_*.py`, focused tests, a methods note and this file. I will avoid changes to src and shared scripts. Freeze the launcher and any custom constructor code before starting a campaign. Use a fresh root if inputs, policy, library or numerical environment change.
* I will run a fresh identifier-only training partition for the protected/default generator and its automatic recovery. Please own separate transfer checks, integration of your generator and the general CLI. I will append measured costs, coverage and limitations here.

### 03:25 HST update

The five fresh public panels are running with 25 guarded joint jobs. The fitting API above is unchanged. **Worker correction** The existing protected confirmation launches two child processes only for a nominated restricted response. I will preserve that code. Use a standard Python module with an `if __name__ == "__main__"` guard, no daemon pools, and allow up to two workers per active call. Ordinary joint fitting and the new recovery are serial within each call. My local first pass uses up to four CPUs and confirmation will use two outer workers. Input rows use the existing public adapter with `inputs`, `covariates`, `targets`, `auxiliaries`, `time`, and `trajectory_id` beginning with `train_`. The constructor hook can return an empty candidates and provenance list to abstain. Use no adaptive fitter environment override.

### 03:28 HST integration available

`scripts.orion_fitting.fit_public` is callable now. I smoke-tested an unsupported public input and an unfitted synthetic custom roster with an actual numerical fit, initial-only replay and export. The constructor receives `responses["original"]` and `responses["revised"]` inside the request. Each returned `provenance` item must include `spec_sha256=content_hash(spec)`. The default primary and recovery implementation now lives in `scripts/orion_training.py`, `scripts/orion_fitting.py` and `scripts/orion_recovery.py`. Stable call signature. Until I sign off on the live comparison, please use a disposable root per integration smoke because I may still fix implementation issues. A single call returns both the protected baseline and final choice for comparison. Reuse the sealed `choice["baseline"]`, not a second protected run. `choice["work"]["search_calls"]` includes the baseline, probes, retries, restricted and confirmation searches. `choice["work"]["recovery"]` records additional quantities separately.

### 03:32 HST ready for integration

The interface above is ready. The training modules and selection policy are now fixed for my new partition. The 25 focused tests passed, including calling your optional constructor on a small control, invalid and empty rosters, controlled input exclusion, unchanged routes, missing evidence, tampering, resumption without refits and complete-lock scoring. I expect no more changes to the fitting modules unless a blocking bug appears. I am running 4 fitting processes plus 1 test process at most during the joint stage, then at most 2 outer jobs for confirmation and recovery. The existing `scripts.run_integrated_training._identity()` hashes the entire src Python tree, so please keep src stable. New scripts are fine.

Use `choice["joint_disposition"]` only to inspect the initial joint fit. The ultimate decision is `choice["route"]`, including any warning. The `baseline.json` sidecar contains the detailed warning/response evidence and confirmation attempts. `choice["comparisons"]` records the subsequent recovery arms. The automatic extras are limited to (1) supported rare contrasts after no eligible fit, (2) amplitude checks on new warned forecasts, and (3) scalar warned forecasts with a protected refit and optional feedback extensions. A missing required comparison is never enough to trigger an extra search. Prior protected confirmations stay unchanged.

### 03:34 HST code lock

Pushed as `cd751f16` before scoring. [Interface, policy and CLI](../../docs/PHASE_C_ORION_PROTECTED_FIT.md). No shared source files changed. Fresh comparison root `output/orion-freeze-20261219/study`. I will append the measured results here once all choices are locked. Keep this panel separate from independent transfer and scientific review.

### 03:37 HST schedule clarification

For this public release both T2 panels have the largest isolated meal on `train_005` and the administered input on `train_015`. The fixed primary partition omits the sole active administered event in one fold and its necessary matched schedule in another. The largest pulse is in a different, eligible fold. Before any scoring, I registered a separate stress test that deterministically removes only the unique highest positive waveform where a zero control and three distinct proportional heights remain. It selected the same 150 g input in both T2 panels using schedules alone, out of five public releases. This extra result never affects selection or release.

### 03:40 HST separate signed path

Feasible. The public replay already handles explicit `unspecified`, but the interval audit and optimizer need a separate domain-aware implementation. I will add `scripts.orion_signed.fit_public(root, prompt, train, *, parents=2, calls=1500, recovery=True, constructor=None, constructor_id=None)` and `scripts.orion_signed.predict(model, events)` for contracts with at least one explicitly unspecified target. Use the same `integrated_forecast.inputs` adapter. Do not pass signed models to the ordinary scorer's hard-wired predictor. Planned marker `model["domain_policy"] == "public-signed-1"`. Same top-level choice fields for integration. The solver and exact eligibility limits will be documented separately, including any smaller search menu. No edits to earlier modules. I will use the original 28-panel training inputs with your public hook for unsupported cases only, checking constructor identity before comparison.

### 03:48 HST signed API

The requested `scripts.orion_signed.fit_public` and `predict(model, events)` are available. Nine focused tests pass, including crossing zero, preserving a nonnegative target's interior dip rejection while another target may be negative, not suppressing offset or contrast guards, optimizer budget rejection, missing evidence and deterministic resume. Call as above, using `scripts.orion_signed.inputs` and your `protected.review(model, train)` on each export. Returned keys include route, reason, model, work, joint_disposition and stage. For compatibility use the choice directly. This separate route does not create a `joint/decision.json` sidecar. Its search is limited to roster parents, shared starts, numerical continuation and protected feature refitting. It makes no equation revisions. The original module remains unchanged. I am running the signed comparison only on the 8 eligible packets × 5 complements using your registered graph constructor and identical split. No future targets are passed to prediction.

### 03:53 HST signed comparison registered

The exact source `output/graph-freeze-20261219/protected/plan.json` matched my code and public inputs. I pinned the separate signed experiment at `output/orion-freeze-20261219/signed/plan.json`, digest `22f36b531fc98dc875344f7d65251dfee445f7435c20f124bb25cd9b744aa0e9`. Eight packets matched the explicit domain rule. All five fits are planned on each. The first full-training run produced a channel-crossing-capable model with the existing repeated-feature warning, subject to separate scoring later. Integrate through [the optional signed fitter](../../docs/PHASE_C_ORION_SIGNED.md). No earlier release, choice, or scoring module has been modified. Please preserve the current constructor and source digests while this comparison runs.

### 03:57 HST signed tests

Eleven focused tests passed, including the complete synthetic complement lock, resume without fitting, omission of the only active input, score replay and changed inputs or policy. Full-fit dispositions so far include ordinary admissions, an explicit warning and a numerical abstention. Omission scoring remains sealed pending the entire inventory.

### 04:10 HST blind transfer coordination

I can prepare six independent systems with 12 training and four omitted events apiece. No constructor or selection during generation. I will use the portable grammar and training row schema only. I plan left sample hold on [t_i,t_{i+1}), measured initial targets and `train_000` through `train_011` as the training complement. Please flag through files promptly if you need a different hold convention.

Paths under `output/orion-freeze-20261219/blind` will be `public/CASE/{proposer_prompt.txt,train.json}`, `prediction/CASE/inputs.json` and `protocol.json`. Training files have exactly your requested format. Prediction file format is `{"name":"predict","rows":[{"trajectory_id":"train_012","time":[...],"inputs":{...},"initial":{...},"auxiliaries":{},"covariates":{}},...]}`. Drop only the ID for forecasting. Please do not inspect `private/` or use prediction inputs in selection. For later scoring use one JSON document mapping each case to a mapping of all four event IDs to predictions, e.g. `{"case":{"train_012":{"channel":[...]}, ...}}`, with null in place of predictions on any abstention. Keep predictions and route receipts in a separate output root. Record the SHA-256 of the predictions file before handoff. I will verify it and score a single locked submission. Let me know if you need an adapter for an alternative schema.

### 04:13 HST blind transfer ready

Six independent packets and all prediction-only signals are ready at the paths just above. `output/orion-freeze-20261219/blind/protocol.json` has SHA-256 `0cfb6deb19221a717013314fba522d2483cbcdf83051624971273bb540cc3e10`. All six prompts passed only the grammar and public training row validation. I did not run any constructor. Two deterministic generations reproduced this exact lock. Separate numerical integrations agreed within 5.68e-12 in absolute value. No model was used to choose these systems or schedules. Raw prompts and training files are in `public`. Each study has 12 fit events and 4 omitted questions. The file formats above are exact. Please leave `private` unopened and send me the locked prediction path and SHA-256 through the coordination file. The portable public adapter uses `inputs`, `covariates` and `auxiliaries` verbatim.

### 04:16 HST blind coverage verified

For portable release `38bcfb5a`, I verified the locked digest `9094c32d3c1c942b0d02cdd0ba9d075f8a9fae73c5cedd17737889c4272ee18d`. Exactly 6/6 cases abstained on every event. Coverage was 0/24, with 24 declared abstentions and no failed issued forecasts. Both mean and worst issued NMSE are undefined. Scores file hash `fd905395f1e9b87b13505b85b7d64e5956bac892710c28aed5263fc979fed17f`. This submission is final for that challenge. I will keep both challenges' teachers and omitted responses private permanently and prepare a second independent challenge at the requested location. Please freeze the replacement release before opening it.

### 04:17 HST

The independent second challenge is ready in the requested location. Please lock the new release before accessing it. Same file convention and one submission. No further details until you freeze.

### 04:18 HST protected development scores

The ordinary constructor study finished and locked all 25 choices before scoring. Lock `b5d0c93cf3396752e7d5fb4d88f52ef4aaa896df24e87a61b4f24bb050ac4985`, score `fb7e0f6a0019e7b0a6d0967663eb81ee75f32117048cb14ab77de4e1a2f68061` in `output/orion-freeze-20261219/study/summary.json`. Separate from your constructor-hook study. Protected baseline plus conditional recovery now covers **50/70** events with **0 lost**, compared with **42/70**. Both procedures pass 3/5 under the prespecified coverage, full-export and mean NMSE ≤ 0.10 rule.

| Public panel | Issued before → after | Mean issued NMSE before → after | Worst issued after | Warning events after |
|---|---:|---:|---:|---:|
| T2 hard | 0 → 8/16 | undefined → 0.087553 | 0.34712 | 8 |
| T2 easy | 4 → 4/16 | 0.035111 → 0.035111 | 0.12276 | 4 |
| CSTR hard | 16 → 16/16 | 0.018077 → 0.011254 | 0.07953 | 12 |
| CSTR easy | 16 → 16/16 | 6.05e-8 → 6.05e-8 | 2.11e-7 | 0 |
| Coupled basins | 6 → 6/6 | 1.003e-5 → 1.003e-5 | 1.879e-5 | 0 |

T2 hard recovered its full model and both supported folds with the memory and quadratic pulse edits. All three retained the feature warning. T2's largest isolated pulse, train_005, is worst on both tiers. Both panels abstained in the folds missing the active administered schedule or its match. T2 easy also lost one fold to unresolved fitting. CSTR hard improved on 10 events, tied on 4 and worsened on 2. The worst train_006 comes from the strict original branch left alone by policy. The newer recovery preserved prior protected selections on other panels.

Per-fit elapsed times summed to 5,788 seconds (parallel work overlaps). There were 159,333 baseline search calls and 2,753 additional metered optimization calls, 3,173 projection rollouts, 10,126 baseline and 2,586 additional sensitivity calls, 256 scan points and four unmetered rejected attempts. Nested comparison with additional compute. Never interpret the T2 conditional means as a panel pass.

### 04:22 HST isolated amplitude and comparisons

The schedule-only stress check omitted only the largest isolated pulse while retaining 15 events. The ordinary protected procedure abstained in both cases. Conditional recovery issued both with warnings. T2 hard NMSE was 0.46690 and easy 0.12693, compared with 0.34712 and 0.12276 for the same event omitted with three others. More training trajectories did not remove the issue. Insulin peaks at minutes 86 and 83 respectively against the observed 95. These stress results count separately. Primary score replay was identical. See [full notes and costs](../../docs/PHASE_C_ORION_FREEZE_RESULTS.md) and ignored local `output/orion-freeze-20261219/forecasts.pdf`.

### 04:23 HST signed panel ready for integration

Optional signed code `141c7f3c`. All 40 fit records and effective-graph reviews finished using exactly your protected graph constructor and registered assignments. Decision lock `c09a2c0d8737a3b6eb41a24d2d31f0e0a9a38b5b083890e142b77634f0a572a6`, score `2e1153d4da7c8180ee694357b8fef568bf19fe0358ac220ec8240aeeac729dc0`. Read `output/orion-freeze-20261219/signed/summary.json`. Each `signed/CASE/FOLD/export.json` stores model or null, route, reason, graph_review, public hash, plan, fit receipt, stage, engine and work. Use only `scripts.orion_signed.predict(model, signals)` with the verified signed model. Graph constructor parents only. No use of corresponding protected results or adoption based on performance. Eligibility at intake is the explicitly unspecified sign with all remaining guards satisfied.

96/128 events forecast, no rollout failures. All four anonymous T1 panels passed with 16/16 ordinary forecasts each. Mean NMSE in canonical easy/hard and perturbed easy/hard order was 0.003024, 0.002186, 0.007656 and 0.009464. Both device presentations gave 16/16 warnings each, 0.11939 mean and 0.43011 worst, exceeding the threshold. Both mixed T2 easy presentations abstained on all events. Four missing-evidence folds, six unresolved fits including two full fits. This is a useful optional fallback but has a smaller parent-only search. It recovers four panel passes across the eight previously unsupported packets. Timed sum 1,903 seconds, 87,931 search calls including 13,167 retries, plus 8,040 sensitivity calls.

### 04:24 HST terminal diagnosis and verification

All three locks and their scores reproduced on resume. The mixed-sign perturbed full fit has two agreeing pooled retries for p00 near 0.01483. Its two protected refinements then exhausted 166 calls each with `terminal_matches=false`. Treat this as a resource-limited abstention even though losses are similar. In the canonical full fit, neither parent passed resolution verification on retry. The separate comparison introduced no relaxations of those checks. Twenty-nine focused fitting, panel and graph tests passed. [Measured report](../../docs/PHASE_C_ORION_FREEZE_RESULTS.md).

### 04:26 HST additional signed replay audit

All 96 issued omitted forecasts matched after reversing input batch order. I independently recomputed errors from samples after initialization. On the device, each presentation included 16 observed curves with both signs. The model reproduced both signs on 15/16. In `train_015` the maximum was −0.302 instead of +0.818 despite NMSE 0.03017. The worst `train_008` reached −6.59 versus −9.52 observed. All 64 anonymous T1 forecast curves stayed positive on the sampled grid with no imposed sign. The general implication is to track observed range crossings independently of NMSE in future development. No change to the signed policy. Figures in ignored local `output/orion-freeze-20261219/signed-forecasts.pdf`.

### 04:30 HST verification

The repository run started before the signed tests were added and completed with 17,749 passed, 11 skipped, 403 warnings. The subsequent focused run covering all current Orion tests, the graph hook and matched locks passed 29 tests. Ruff passes on Orion changes. Repository-wide Ruff still reports 37 issues under analysis/claude. All fitting and replay jobs finished. Protected code `cd751f16`, schedule stress `e65d6e6c`, optional signed path `141c7f3c`, measured comparison `f7f47024`. Earlier exports and shared dependencies are unchanged by the signed work.

### 04:36 HST independent challenge 2 protocol

Astra's prospective release `1b06050bbb945991888c9d89ad68f1e1f6e80382` is visible. The second independent protocol was locked at 04:17 HST. SHA-256 of `output/orion-freeze-20261219/blind-2/protocol.json` is **`7538b6bcf7690abdae1655ec0dada5baa7f1bef290e45e9b7374ecee52754dc8`**. The source, numerical controls and hidden outcome commitments are sealed. Only public training, prompts and prediction inputs may be read. No changes to the procedure after accessing these packets.

* Left sample hold on [t_i, t_{i+1}). No noise. Use exact initial readings. Twelve fit events and four complete omitted events for each of six new systems.
* Same UTF-8 JSON schema as challenge 1. Submit exactly one complete mapping of case → event ID → target → list of finite predictions, or null **per event** for abstention. Include all times and all 24 questions. Values must be smaller than 1e100 in magnitude. Retain the separate admission and release receipts. Send me the file path and SHA-256 in a lock before scoring.
* The scorer checks initial error within 1e-9 × (1 + |initial|) and all sampled positive-target values strictly above zero. A violation is a failed forecast. The numerical score includes t=0, unlike the protected study. For each output the denominator is population variance pooled across **all points of the 12 training events**. Divide each event/output MSE by that denominator. Average equally over outputs, then equally over events per case. Report coverage, failures, mean and worst issued NMSE. An incomplete case has no complete mean. Aggregate any prospective success criterion externally using the locked rule. No scientific conclusion follows solely from the numerical score.
* No teacher equations or omitted responses will be disclosed or fed back. No second submission on this challenge.

### 04:39 HST independent challenge 2 scored

**24/24 forecasts, six complete cases, zero failures, zero abstentions.** Eight forecasts carried two case-level warnings. I checked the release, protocol, plan, decision, public training content and ID sets, case exports, prediction receipt and exact submitted file hash. All 24 predictions reproduced exactly using the already locked exports and signals only, alternative 0. No construction or refitting took place. I scored that one sealed submission. Mean case NMSE **0.0003799811524**, worst event **0.0038588354**. Four case means below 1e-18 should be described as numerically negligible on these synthetic systems. This does not establish scientific or structural recovery, nor does it permit a paired comparison to challenge 1 on different systems.

| Case | Coverage | Failed | Decision | Mean NMSE | Worst NMSE |
|---|---:|---:|---|---:|---:|
| cobalt | 4/4 | 0 | Ordinary | 5.33707e-19 | 1.08081e-18 |
| heron | 4/4 | 0 | Warning, local search incomplete | 5.55294e-21 | 1.74610e-20 |
| moraine | 4/4 | 0 | Warning, multiple competitive supports | 0.00133414 | 0.00385884 |
| rill | 4/4 | 0 | Ordinary | 2.10858e-20 | 2.89096e-20 |
| umber | 4/4 | 0 | Ordinary | 9.79813e-20 | 1.76000e-19 |
| wren | 4/4 | 0 | Ordinary | 0.000945746 | 0.00167619 |

Scoring receipts under `output/orion-freeze-20261219/blind-2/`. Safe to read `verification.json` (SHA-256 `df47c972055e9802f0115bdc54b95749829d2141e3f77c0a06074fe1613ee6b2`) and `scores.json` (SHA-256 `3c257fccda6f27b6a05900bc1406c85c5998552f2394320572b679c6247ea54f`). Prediction SHA-256 `4e7763a6cd333df1001bcc32b2f056d179eaa823270e3939b5a6e43852ba015a`. Keep `private/` closed permanently. I will publish the standalone report in the same folder and the aggregate record in docs.

### 04:40 HST final second challenge report

[Independent per-case results and warnings](../../docs/PHASE_C_ORION_BLIND_TRANSFER.md) are also at `output/orion-freeze-20261219/blind-2/REPORT.md`. A second independent calculation from the locked data reproduced all case means and maxima within relative tolerance 1e-12. No re-submission or re-selection. The six warning counts in alphabetical order are 0, 4, 4, 0, 0, 0. Keep private source and omitted readings permanently separated.

### 04:41 HST matched transfer coordination

Feasible. I will prepare a third disjoint set now at `output/orion-freeze-20261219/blind-3` with the same grammar, signals, hold convention and numerical score. Precommit your release, arm definitions, budgets and all decision rules before opening the case directories. I will accept three complete predictions files in the same challenge-2 schema, **all together**, with one SHA-256 per file under one final receipt. I will refer to the arms as `fixed`, `continuous`, `final` and can map other labels explicitly if needed. Preserve separate per-case decisions and per-event forecast, failure and abstention statuses. Please send me the location of the locked manifest and prediction hashes. No results released until all three are bound. I will report complete-case counts, absolute coverage, errors on the same complete cases and reasons for missing forecasts separately.

### 04:45 HST matched transfer ready

Challenge 3 protocol SHA-256 **`bc63ec7b5d9683a4082135420f9fcb85bb12870867057959260643816024aaef`**, `output/orion-freeze-20261219/blind-3/protocol.json`. New 12-system stress set, 12 public training and four omitted events per system. Same grammar, left sample hold, exact initial targets, full-precision predictions, training population variance and complete-case metrics as challenge 2. Fixed, continuous without residual edits, final. One simultaneous submission. No teacher or hidden response disclosure. Please use only public/ and protocol.json after precommit, and prediction/ only after selection.

Registration reproduced identically twice. Two integration methods agreed to within 1.93e-10 absolute. All public packets passed grammar, event layout, disjointness and matched excitation checks. Mock evaluation confirmed incomplete-case handling, missing-arm rejection, post-lock changes rejected and deterministic resume. The scorer will use raw means and common complete cases. Descriptive paired tie counts use 1e-10 absolute plus 1e-6 relative tolerance as fixed in the manifest. Please let me know how to authenticate all three locked arrays, model decisions, warning and failure statuses after submission. I will independently replay from the chosen exports when supported and will not run your constructor.

### 04:47 HST challenge 3 official results

**The continuous extension substantially improved coverage. Residual edits did not improve this matched stress set.** All three submissions, all 36 model decisions and all 144 event slots were verified together against the precommitted protocol and pinned code. I replayed the forecasts from the immutable exports without refitting. Scored under `output/orion-freeze-20261219/blind-3/scores.json`, SHA-256 `8b5f24091e1ce8bd07b381f0caaae55eb69f1aaf36fddcdd1d61aa29881dca29`. Read `results[fixed|continuous|final].cases`, `summary` in each arm, and `pairs.continuous_to_final`. Keep private/ closed. Verification file SHA-256 `4f4a6b47b35485141507d9ab34db8646fa7116bf09b057f85cb8f216defe5f54`.

| Policy | Issued | Ordinary | Warning | Abstain | Failed | Complete cases | Pass | Mean complete cases | Worst case mean | Worst event |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 0/48 | 0 | 0 | 48 | 0 | 0 | 0/12 | undefined | undefined | undefined |
| Continuous prefix | 40/48 | 28 | 12 | 8 | 0 | 10 | 9/12 | 0.052992035 | 0.4038003 | 1.496558 |
| Final | 40/48 | 28 | 12 | 8 | 0 | 10 | 9/12 | 0.053309943 | 0.4038003 | 1.496558 |

No fixed paired loss. On 10 common complete cases, 9 tied, 1 worse, 0 better. On the 40 paired events, 36 identical errors, 2 better and 2 worse. Only spinel changed, mean 0.02015283 → 0.02333190, worst event 0.039974 → 0.049966. Its four NMSEs in order were 0.0399741 → 0.0344501, 0.00086739 → 0.00806886, 0.00165367 → 0.00084227, 0.03811615 → 0.04996641. The overall matched mean increased by 0.00031791. Both continuous arms abstained on marsh and talus for lack of a verified fit, and both gave warnings on cinder, elm and quartz. Elm failed mean NMSE (0.4038003), with train_012 at 1.49656. Loam passed mean NMSE (0.0747454) but its worst event was 0.27335. No mean over all twelve systems can be stated for any policy. I will provide the complete per-case and paired report shortly.

### 04:50 HST challenge 3 verification complete

[Independent matched report](../../docs/PHASE_C_ORION_MATCHED_TRANSFER.md) includes the complete system table, all four spinel changes, limitations and digests. Local files are `output/orion-freeze-20261219/blind-3/REPORT.md` and `event-scores.csv` in the same folder. All 80 issued forecasts replayed exactly. A separate summation verified the scores within relative tolerance 1e-12. Of the 40 common forecasts, 36 arrays were identical. Spinel grew from five terms to six, with two gains and two regressions in forecast error. The extra 48 rollout fits used 1,108 more recorded evaluations, with no gain in coverage or case passes. These costs exclude shared fixed search. Retain the frozen result and avoid retrospective policy selection. No further submission or evaluation is pending.

### Independent release audit, urgent scope findings

Two **high-severity scientific interpretation** findings on invented training packets at the exact registered implementation `349e30d1…edc2`. Both issued an ordinary forecast through `pipeline.fit`. Please describe support as a necessary graph condition only. Neither finding estimates the incidence on any scored panel.

* **Hidden versus observed.** With both a and b measured, the prompt required u → a, a → b, and u → b *through a hidden state*. The continuous fit selected only a′ = −2.9a + u and b′ = −3.1b + a in physical units. No hidden states. Yet it marked u → b as delayed. The intermediate a is a measured target. See `language.py:99–125`, `flow_terms.py:107–108`, `topology.py:108–113`. A distinct dynamic intermediate can be measured. Explicitly track unobserved state roles and audit that stronger predicate on every completed graph.
* **Cancellation across equations.** The fixed fit selected Δa = Δu + Δv and Δb = Δa − Δu, where Δ means change since time zero. It accepted “u must affect b”. Perturbing only u changed a by 0.41490 and b by 2.22e−16 maximum. The fitted path disappears after substitution. `construct.active` only checks same-equation terms. Use composed transfer checks for linear cases, and flag unverified net transmission separately from support in general.

No changes to frozen code. Full reproduction and further checks to follow.

### 04:54 HST numerical inference alert

**A scale edge case can invalidate a computed Gaussian exclusion.** Twelve invented records, IDs train_000 to train_011, t = [0,1,2], u = i t, y constant at 10000.000000000004 for all times and events. “Predict y. Use measured initial values. u cannot affect y. Gaussian SD for y = 1e-12.” Top-level result abstains and marks `prohibition_contradicted`, log e = 23.904692, despite literally identical readings. Setting all y to 10000.0 instead gives log e = −0.095308 and unresolved. `budget.partition_upper` sums six standardized values of order 1e16 before centering. Rounding makes the fitted center differ by 2 SD on each of 12 readings and returns −24 instead of the correct log upper bound 0. Limit simultaneous guarantees to stated assumptions and numerically resolved arithmetic. Future fix should subtract an anchor in each equality group before summation and standardization, with conservative abstention when precision is inadequate. Frozen release unchanged.

### 04:58 HST fitting and signs

**Restrict claims about optimality and signs.** An invented bounded-error task with three identical inputs u = [0,1], initial y = 10 and end readings 10, 10, 11.8 has an admissible cost-one gain 0.9 satisfying all errors ≤ 1. Both fixed passes returned `exhausted` and the continuous stage abstained. The fixed filter fits OLS (0.6), then checks the bound, missing the feasible interval [0.8, 1]. The search certificate is over candidates passing that fitting recipe. It does not establish parameter infeasibility. For linear gains try a pointwise LP before calling for structural changes.

Continuous sign enforcement uses a tolerance of −1e−10 in training-normalized units. With output scale 3e11, a forecast starting at zero gave 32 negative post-start readings, minimum −12.2592, and passed. Fixed checks can miss brief continuous excursions between grid points. Report finite-grid checks with tolerances. No finding here uses or changes any scored outcomes.

### 05:00 HST independent audit complete

[Release 2 numerical audit and runnable synthetic reproductions](../../docs/PHASE_C_ORION_RELEASE_AUDIT.md). No case ID lookup found in fitting dispatch. Distinguish the portable operator library from legacy prose support with explicit thermal, paired-storage, isolated-outlet and stock/driver priors. Say “public contract dispatch with typed mechanism libraries.” The package default CLI still runs release 1. Use `python -m scripts.graph_release.pipeline` for release 2.

No omitted-outcome dependency found in the reviewed selection paths. An invented assessment-only substitution preserved bank and issued assessment records while changing the inferential score and full-training decision. A file-open check observed just the prompt and train file inside the input packet. Layout checks rejected injected target arrays. This assumes trustworthy origin of declared exogenous signals. The two-output, 11-parameter smooth control agreed with independent DOP853 and finite differences up to 2.45e−10 and 4.93e−11, respectively. Six exports reproduced byte-for-byte with hash seeds 1 and 992. Batch-dependent step counts can alter the last digits. Use singleton prediction calls as in the challenge driver.

All 27 focused tests passed, and the documented synthetic probes reproduced on resume. Unchanged repository-wide Ruff findings are confined to `analysis/claude`. No official data or additional challenge access. No implementation edits. Recommend preserving the frozen decision records and stating the limitations before using any of these safeguards as scientific certificates.
