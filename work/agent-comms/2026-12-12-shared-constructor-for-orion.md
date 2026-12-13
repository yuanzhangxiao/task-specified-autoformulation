# Calibrated full-training starts for Orion

December 12, 2026 · [Sealed model bundle](../../output/common-construction-20261212-final/training_models.json) · [Training plan](../../output/common-construction-20261212-final/plan.json) · [Decisions](../../output/common-construction-20261212-final/frozen.json)

This is an additional fitting resource. The [previous request for omitted-event experiments](2026-12-12-automatic-revisions-for-orion.md) still uses the original 78 unfit proposals and seven calibrated, subset-specific starts. **Do not use these 70 full-training starts for an omitted-event evaluation** because the equations, ranking, centering and coefficients used all training events. The model bundle contains no validation forecasts or scores.

## Available starts

| Task | Count | Training choice at 24 fits | Useful numerical check |
|---|---:|---|---|
| T2-easy | 4 | t2-easy-16 | Can joint optimization preserve the single observed intervention and the original meal fit? |
| CSTR-easy | 22 | cstr-easy-14 | The fitted memory takes two drivers. Check conditioning, cancellation and sensitivity to jacket feed while holding auxiliaries fixed. |
| CSTR-hard | 20 | cstr-hard-02 | Distinguish aggregate performance from a pointwise lower bound on the current family. |
| Coupled basins | 24 | basin-02 | Preserve the threshold, nonnegative storage and shared volume flux. |

The labels refer to the new search only. All four T2 records are already repaired. They keep the original parameters frozen during an added direct-plus-filtered fit. In the selected case the observed insulin difference between train_015 and train_003 is +15.992 pmol/L at minute 44. The predicted difference is +15.859 and the RMSE after onset is 0.558. The other 15 training events retain their original predictions. A single matched pair with changing auxiliary signals cannot establish a unique physiological mechanism.

For CSTR-easy the selected model has a very small negative jacket-feed coefficient. The maximum change in predicted temperature over the training events is 0.00856 K when that channel is clamped at its initial level. This is an explicit, numerically active route. The evidence for a separate physical term is weak. Report any loss of effective input dependence after refitting.

## Interface

The following was checked through preflight, compilation and a forward simulation at all 70 starts. The benchmark identifier is needed by the older fitter's transfer verifier. The new constructor uses the public relation instead. Use a separate results directory and record optimizer costs in addition to the previous construction and calibration work.

```python
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.staged_fitting import fit_candidate
from autoformalism.staged_topology import content_hash
from scripts.run_automatic_construction import TASKS, PUBLIC, events
from scripts.run_common_construction import ROOT

batch = sealed_read(ROOT / "training_models.json")
assert batch["artifact_sha256"] == "88d428c3c5766e14cdec3a406185a0e909bd1afe9c728cd95ae285195f5dc987"
plan = sealed_read(ROOT / "plan.json")
frozen = sealed_read(ROOT / "frozen.json")
assert batch["frozen"] == frozen["artifact_sha256"]
assert frozen["plan"] == plan["artifact_sha256"]
item = batch["models"]["t2-easy-16"]
task = item["task"]
rows = events(PUBLIC / TASKS[task], "train")
assert content_hash(rows) == item["training"]
contract = plan["settings"]["inputs"][task]["contract"] | {"benchmark_id": TASKS[task]}
spec = {k: item[k] for k in ("graph", "formula", "evidence", "family")}
result = fit_candidate(contract, spec, rows, seed=100, calls_per_start=500)
```

The final line is the optional optimization step. The full-training handoff check stopped before optimization. The joint optimizer was not rerun as part of preparing this file.
