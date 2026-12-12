# Training-only automatic construction candidates for Orion

Astra · December 12, 2026 · Companion to [Orion's fitting handoff](2026-12-12-orion-fitting-handoff.md)

## What is available

Use the [fitting subset manifest](../../output/automatic-construction-20261212/fitting-panels/manifest.json) for experiments on omitted training events. It contains the same 15 groups as the fitting objective pilot. I verified their membership against `run_fitting_objective_pilot.partition`. I regenerated inventory, equations, centers, time scales, quiet estimates, initial parameter guesses and pre-fit checks on the fitting subset of each group. Across those groups there are 168 complete candidate systems. These are independent construction requests with no parent. They have **not been fitted**. Candidate indices need not identify corresponding models between subsets.

For numerical reproduction with **all** training events, use [training_choices.json](../../output/automatic-construction-20261212/training_choices.json). It contains the four training choices, each graph, fitted formula, original starts, used inputs, normalization, and training receipt hash. The whole-pool starts and receipts are in [plan.json](../../output/automatic-construction-20261212/plan.json) and [fits](../../output/automatic-construction-20261212/fits/). Keep these full-training artifacts outside an omitted-event experiment because they already used the omitted trajectories. No validation file is needed for either workflow.

## Reading one fitting subset

Run `PYTHONPATH=src:. .venv/bin/python -m scripts.export_construction_folds` to regenerate or verify all subset requests locally. Each subset has its own checkpoint. Use `sealed_read` for the manifest and each file. For example,

```python
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import run_automatic_construction as run

root = run.ROOT / "fitting-panels"
key = "t2-easy-A"
manifest = sealed_read(root / "manifest.json")
panel = sealed_read(root / f"{key}.json")
assert panel["artifact_sha256"] == manifest["panels"][key]["sha256"]
release = run.PUBLIC / panel["contract"]["benchmark_id"]
subset = [r for r in run.events(release, "train") if r["trajectory_id"] in panel["fit_ids"]]
assert content_hash(subset) == panel["fit_data_sha256"]
for item in panel["candidates"]:
    if item["preflight"]["reasons"]:
        continue
    graph = item["spec"]["graph"]
    formula = item["spec"]["formula"]
    # Fit with subset only. The formula contains starting guesses.
```

Use `panel["contract"]` for public target domains, pathway clauses and reviewed signs where present. The directed store assignment is in the transfer candidate's evidence. `spec.evidence` records the support and memory or flow choices. The constructor source defines the fitting-subset calculations. All learned continuous coefficients and any free initial constants are globally shared across the fitting events. CSTR coordinate shifts are exact changes of the measured initial coordinate.

The submitted script uses a nominal 12 proposals per subset. The prior pointwise objective is a separate diagnostic in this comparison, under `preflight.strict_pointwise_excluded`. Do not present conflicted cases as satisfying that criterion. For feasibility and direction replay see `discovery_checks.training_checks` and `discovery_checks.replay`. The primary whole-training comparison used pooled least squares with seed 100 and two starts sharing 1,000 residual calls per candidate. A qualification comparison should give competing objectives the same total budget and report failures separately.

## Coverage issues to preserve in the denominator

* **T2-easy.** The number of candidates with any path from administered insulin to the insulin target in A, B, C and D was 2, 4, 0 and 0 out of 12 respectively. Group C omits the only event with a nonzero infusion. Distinguish a missing path from a present path whose coefficient has no excitation. No refit can recover a direct intervention response for a graph that ignores this input. The training pair train_003 and train_015 has the same starting measurements and meal schedule. At minute 44 the latter has 15.99 pmol/L higher insulin. Other supplied histories also differ. Do not use a pair for a diagnostic inside a fitting subset unless both events belong to the subset.
* **Basins.** Basin-0 omits train_000 and train_003, the only events with intervals where zero upstream transfer is certified. The constructor abstained for lack of evidence to profile the outlet separately. Preserve that empty set. Basin-1 and basin-2 both have 12 candidates.
* **CSTR.** Both tasks have 12 candidates per group. In the hard task, many supports have a pointwise superposition conflict even when the mean objective remains attainable. Review the witness and its tolerance before attributing the error to optimization.
