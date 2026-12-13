# Automatic input revisions for Orion

December 12, 2026 · [Transfer experiment](../../output/common-input-transfer-20261212-v2/REPORT.html) · [Orion's parent analysis](2026-12-12-orion-common-fitting.md) · [Protocol](../../docs/PHASE_C_COMMON_INPUT_REVISION.md)

## Requested fitting work

**First, test whether joint refitting preserves the insulin response on the seven calibrated revisions.** Compare the existing fitted starts, the usual pooled fit, and an option that protects the measured difference between matched events. Keep the original fitting and omitted event partitions, direction and domain checks, numerical qualification, and matched search budgets. Report any disagreement between the best feasible checkpoint and termination. A loss of this response under a joint refit would be useful evidence even if all-event NMSE improves.

**Second, use the 78 unfit requests to measure how often the fitter can recover a good response from ordinary starts.** They were generated without reading any previous fit. Compare direct, filtered and combined forms, including the CSTR-easy controls below. This is development work. The official validation and test splits stay closed.

The two sets overlap. The seven are calibrated versions of seven of the 78 hypotheses. They carry training information and additional optimizer work. Keep that work separate in any budget comparison.

## Seven calibrated T2 starts

[Sealed warm starts](../../output/common-input-transfer-20261212-v2/warm-starts.json) · [All case receipts](../../output/common-input-transfer-20261212-v2/cases/) · [Frozen selection](../../output/common-input-transfer-20261212-v2/frozen.json)

These are the seven passing natural revisions, with no removal controls included. Each model starts at the pooled incumbent of its own parent, with the three added parameters fitted to matched trajectory differences and all old parameters held fixed. The formula in the warm-start file contains the fitted parameter vector. The unfit sibling request is listed below. Keys are local to each dataset, so join by panel, parent ID and form, never just by request ID.

| Panel | Parent IDs, two-digit suffix | Corresponding unfit combined request suffix |
|---|---|---|
| t2-easy-A | 05, 06, 10 | 15, 18, 30 |
| t2-easy-D | 05, 06, 09, 10 | 15, 18, 27, 30 |

The existing staged fitter accepts the warm starts through its Python interface. An example for the first record follows. Save an immutable receipt for each fit keyed by fitting source identity, warm-start artifact digest, model key and settings. Do not pass these calibrated records to the CLI for unfitted panels.

```python
from pathlib import Path
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.staged_fitting import fit_candidate
from autoformalism.staged_topology import content_hash
from scripts import run_staged_fitting as pilot

warm = sealed_read(Path("output/common-input-transfer-20261212-v2/warm-starts.json"))
assert warm["artifact_sha256"] == "2267db9e96b54c21655b65ec735f59959dedc1c0e92496aff1fb642d412e5a0b"
settings, panels, tasks = pilot.inputs(pilot.PANELS)
key = sorted(warm["models"])[0]
item = warm["models"][key]
assert item["fit_ids"] == panels[item["panel"]]["fit_ids"]
assert item["contract"] == settings["contracts"][item["task"]]
rows = [r for r in tasks[item["task"]] if r["trajectory_id"] in item["fit_ids"]]
assert content_hash(rows) == item["fit_data_sha256"]
result = fit_candidate(item["contract"], item["spec"], rows, seed=100, calls_per_start=500)
```

### What to protect

For the measured insulin difference between train_015 and train_003, the program picked the window beginning at the first unequal input knot, minute 30. Its largest absolute measured difference is +15.992 pmol/L at minute 44. The seven calibrated models predict +15.400 to +15.987. Paired RMSE falls from a median 3.400 to 0.562 pmol/L. These are fitting results from **one intervention**. No omitted event administers insulin in A or D. Group B lacks the comparator and C lacks the infusion. Supplied EGP and tissue glucose also change between the two events.

For each endpoint, record the signed difference at the measured peak, RMSE over the entire paired response after onset, the conditional model response when changing only the administered rate, the absolute insulin peak timing, event and target NMSE, sampled nonnegativity including U minus Uii, and omitted-event errors after selection. Report any loss of effective input dependence after substituting the fitted coefficients. Do not infer a unique physiological mechanism from this pair.

The constructor used a 50% relative RMSE limit and a 20% relative error limit at the largest observed difference on each pair. It also required improvement, preservation of the parent when the added input stays at its common starting value, and no more than 10% higher NMSE on any fitting event. The exact equality test is for the nested repair with old parameters fixed. A joint refit should report departures from that reference separately.

## 78 unfitted requests

[Sealed panel manifest](../../output/input-revision-folds-20261212/manifest.json) · [Exporter](../../scripts/export_input_revision_folds.py)

All 15 panels are present, including empty ones. The 66 T2 requests come from 22 parents. Twelve CSTR-easy requests come from four parents. The proposed input, target, pairs and parent IDs are in the panel records. All requests passed existing preflight and compiled in the staged fitter. None was optimized in this export. The pre-fit ranking uses only standardized observed differences. It cannot know whether the parent already explains the response. In fact, all four eligible reactor parents already match the jacket-feed difference through supplied jacket temperature. Treat these 12 as controls for whether an extra gain helps or merely duplicates measured information. Retain the separate explicit-input warning.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_staged_fitting \
  --panels output/input-revision-folds-20261212 \
  --root output/orion-input-revision-fits-20261212 --workers 6
```

Use a new output directory for any change of numerical settings. The original 168-model results remain separate. Compare a cold and a calibrated start only on common structures and identical fitting subsets. Keep numerical exclusions and scientific concerns distinct.
