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
