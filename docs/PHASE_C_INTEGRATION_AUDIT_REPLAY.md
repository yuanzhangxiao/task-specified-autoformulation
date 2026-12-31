# Reproduce the integration audit

31 December 2026 · [Findings and derivations](PHASE_C_INTEGRATION_AUDIT.md) · [Decision register](PHASE_C_INTEGRATION_AUDIT_REGISTER.md) · [Proposed controls](PHASE_C_INTEGRATION_PLAN.md)

## Scope and commands

Run from the repository root at the audit commit with the full Git history containing `1029e6711500910a88b07f52c9c71c0c7f094d54`. The index checks all tracked pre-audit Python sources under the three scoped roots against that snapshot. It intentionally stops on drift. The environment used here was Python 3.12.16, NumPy 2.3.5, SciPy 1.16.3, CasADi 3.7.2 and pytest 9.0.2. No cluster, service account, language model or GPU is needed.

The inventory and synthetic call checks work without the research archives. The additional receipt reconstructions require the local synthetic training archives from the three earlier studies, which are not distributed in Git. No command needs a held schedule, truth key, published test packet, or forecast score file. The purpose of the scripts is to audit, never to route a new fit.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=.venv/bin/python
OUT=output/orion-integration-audit-20261231
"$PY" -m pytest -q tests/test_integration_audit*.py
"$PY" -m scripts.integration_audit.smoke "$OUT/smoke.json"
"$PY" -m scripts.integration_audit.inventory "$OUT/inventory" --trace "$OUT/smoke.json"
```

Each command that writes a receipt accepts `--verify` to recompute against existing files without publishing. To reproduce in another empty directory set `OUT` to a new path. Normal mode fills a missing receipt and demands equality with an existing one. It never trusts a previously stored summary as a substitute for checking its inputs. A full verification replay recomputes the evidence, not the original numerical fits. The smoke command runs five synthetic cases, including their local toy optimization. With profiling active this can take a few minutes. It records symbols and call edges, never the argument values or provider messages.

* The [static index](../scripts/integration_audit/index.py) counts local syntax and transitive imports from each named root separately. A module behind an untaken branch may appear. An indirect dispatch, tool, or subprocess may be missed.
* The [smoke checks](../scripts/integration_audit/smoke.py) distinguish setup from the tested command. The standalone fixture also constructs other comparisons. The call phase of a branch test provides positive evidence for that branch only.
* The [inventory](../scripts/integration_audit/inventory.py) resolves each source link in the [register](PHASE_C_INTEGRATION_AUDIT_REGISTER.md) by qualified symbol and exact definition line. The status columns are cumulative judgments for the chosen pipeline. The two evidence columns are independent of the status. Historical alternatives can have imported or called helpers.
* `inventory/decisions.csv` gives one row per question. `inventory/modules.csv` gives one row per implementation module, including modules with no manual decision row. The test count for a module measures direct test-file references only. Tests can be indirect, absent or unrelated to the path under review.

### Training receipt reconstruction

Set `CHECK=--verify` on a verification run. The ordering of directories is public material, base and library, routed continuation, combined continuation. The paper trail starts with an external **training** seal for each panel. The archived metadata also names the original custody paths. Only public inputs, the public request, training locks and training receipts are read.

```bash
CHECK=""
audit_panel() {
    panel="$1"
    public="$2"
    base="$3"
    routed="$4"
    combined="$5"
    training_pin="$6"
    audit_pin="$7"
    "$PY" -m scripts.integration_audit.panel \
        "$public" "$base" "$routed" "$combined" "$training_pin" \
        "$OUT/v3/$panel" $CHECK
    "$PY" -m scripts.integration_audit.synthesis \
        "$OUT/v3/$panel" "$audit_pin" "$OUT/tables/$panel" $CHECK
    "$PY" -m scripts.integration_audit.alternatives \
        "$OUT/v3/$panel" "$audit_pin" "$base" "$combined" "$OUT/cold/$panel" $CHECK
}

audit_panel rEarly \
    output/astra-scratch-transfer-20261230 \
    output/orion-scratch-transfer-20261230 \
    output/orion-protected-transfer-20261230/retro \
    output/orion-robust-transfer-20261231/early \
    29a4a629a253fa1a118502c2f0528aac322b7e7d3fbbdf5dd9d9cb731e8be617 \
    450d73f4830ae794f898ec39632c022c0df53aec92622d60aca3ddb3b0250d6d

audit_panel rLater \
    output/astra-protected-transfer-20261230 \
    output/orion-protected-transfer-20261230/base \
    output/orion-protected-transfer-20261230/primary \
    output/orion-robust-transfer-20261231/later \
    03feddabcf46643d54596c71bd477c82067f6cb7b6d266cdc7543832b18496d7 \
    d5bc40807ef2f2477de276452c08b4146908767633838e74f662af971ef48642

audit_panel r \
    output/astra-robust-transfer-20261231 \
    output/orion-robust-transfer-20261231/base \
    output/orion-robust-transfer-20261231/protected \
    output/orion-robust-transfer-20261231/primary \
    6504549000ee2b478fabbd2f7327a4f81e1cf7d895a9192a2bca53a28c861f96 \
    d2bf44a87c8ba7dc0ab24945c5d6ef7772d0cd2911db851651ec7f0ca4e9c413
```

The `v3` directory names this iteration of the **audit output schema**, independent of the model version. Do not run this tool against arbitrary downloaded archives. It is intended for the project's authenticated local ledger layout.

| Receipt | Expected canonical content digest |
| --- | --- |
| Synthetic call example | `448de83d6789abb23e9913a71af3c4423d3584b9b200995e5cdfe4795d52dee9` |
| Inventory including trace | `1f239bb7a7ad1956eccb67baa00cc09274c875566070b91b9046279a5ea02873` |
| Tables, `rEarly` | `5991ba7a2c20960230f2aeb1368d366e687091e218293c999738e1658ae37c12` |
| Tables, `rLater` | `d9b58163dc934f14febe243122eae51a8dbe6d30fb27ecd35ee8f313128859a4` |
| Tables, `r` | `79a00fb7fb391d3d70b414d92233c241ba8f281daa3e5c532b94a2df421dd9c9` |
| Cold alternatives, `rEarly` | `55ecbf471fdd559e76071e3ce15109b055ee7d84e13003907b9170e3aab1bdbb` |
| Cold alternatives, `rLater` | `f8132638d2488cef3f64d31f178928385fccf742cab948adf595a27122372860` |
| Cold alternatives, `r` | `a7e5d2ece09cdc010aab636c36aa49bb58f44c6f7f5f665dbec3f5e646c82ff0` |

For `inventory/decisions.csv` the file SHA-256 is `814afd987d6d66215f8f12f853c7b70eef049358bf86a5755f4eddd888f05460`. For `inventory/modules.csv` it is `b97059113cf4dd76e357b69198f807b322d1869a6f8961892c98528284222d12`. The other digests above are the project's canonical artifact digests excluding the seal field. Wrapper byte hashes are different.

### Contents of each panel

| Relative to `$OUT` | Scope |
| --- | --- |
| `v3/<panel>/report.json` | Full-history control, witness examples, minimum permissible source sets, pooled-mean error, per-stage counts, menu totals and optimizer summaries |
| `v3/<panel>/training/<system>/<rep>.json` | Training-only audit for one assignment. No candidate is returned for deployment. Includes source coverage, actual decision stages, numerical trial checks, duplicate keys and assessments. |
| `tables/<panel>/assignments.csv` | One row per assignment, with separate pointwise, mean and relative flags at each of five stages |
| `tables/<panel>/attempts.csv` | One row per late routed **graph** start or combined compact attempt, including failures. Excludes the function branch, restart controls and the earlier initial queue. |
| `tables/<panel>/review.json` | Digests of CSV files and remaining conflicts, grouped by system and by origin |
| `cold/<panel>/alternatives.json` | Counts of archived initial starts that covered at least one minimal distinguishing set for every target, including activity, scientific checks and separate initial and final band comparisons. No ranking changes. |

Assignment rows number 144 per panel. The attempt tables have 537, 501 and 507 rows in the order above. An accepted slot is eligible. Only a comparison with the selected winner establishes a change. An empty loss means no qualified endpoint. Blank `initial_includes_missing_roots` also occurs for jobs with no final witness. For jobs with witnesses use the underlying per-job count, defaulting omitted zero-valued counters to zero. `best_mesh_max` is the smallest available maximum discrepancy among reviewed checkpoints. The RMS condition still applies. `final_identity` hashes the realized ordered model, readout, addition and coefficients. Compare it only within a given task, where the same preparation, units and solver apply.

[The panel verifier](../scripts/integration_audit/panel.py) binds the selected stages back to the training lock. [The queue reconstruction](../scripts/integration_audit/menus.py) reruns deterministic enumeration from archived descriptors, checks the graph identities, precedence and fitted choices, and reuses no LLM. [The cost reader](../scripts/integration_audit/effort.py) separates charged entries from distinct initial numerical requests within an assignment and matches nominal cold starts by equation. The figure for repeated numerical work compares archived starts, coefficients, iteration logs and audited endpoints across the two later stages. An equality of outcomes alone is insufficient.

[The adapter](../scripts/integration_audit/supports.py) uses the archived external and auxiliary roles, all measured starts and fixed covariates, shared parameters and complete piecewise linear histories. Its source enumeration intentionally declines more than 16 supplied histories. The formal claims in the packets are not augmented with data-derived obligations. [The separate projection](../scripts/integration_audit/equality.py) checks the older pointwise criterion and the weighted mean restriction independently, and separates within-full-design scatter. No fitted equation, numerical eligibility, order, original score or proposal prompt is changed.

## Independent spot checks

These snippets inspect the audit and public training only. They assume the preceding environment and files. The first recounts both the panel summary and the distinct-initial-solver warnings. The second identifies the largest raw gap for every isolated missing source at the two stages used in the report. The calculation deliberately selects no graph.

```bash
"$PY" - "$OUT" <<'PY'
import csv
import sys
from pathlib import Path

root = Path(sys.argv[1])
for panel in ("rEarly", "rLater", "r"):
    with (root / "tables" / panel / "assignments.csv").open() as f:
        rows = list(csv.DictReader(f))
    flags = ("library_old_point", "library_old_mean", "library_material",
             "routed_old_point", "combined_old_point")
    warnings = ("initial_capped", "no_second_qualified", "two_losses_apart")
    print(panel, len(rows), {k: sum(r[k] == "True" for r in rows) for k in flags},
          sum(any(int(r[k]) for k in warnings) for r in rows))
    print("supported with conflict",
          sum(r["supported"] == r["combined_old_point"] == "True" for r in rows))
PY
```

```bash
"$PY" - "$OUT" <<'PY'
import sys
from collections import defaultdict
from pathlib import Path
from scripts.discovery_llm import protocol as p
from scripts.scratch_transfer import registry
from scripts.independent_verifier import training

root = Path(sys.argv[1]) / "v3"
for panel, base, stage in (
    ("rEarly", "output/astra-scratch-transfer-20261230", "library"),
    ("r", "output/astra-robust-transfer-20261231", "combined"),
):
    base = Path(base)
    manifest = p.read(base / "manifest.json")
    report = p.load(root / panel / "report.json")
    for item in manifest["cases"]:
        name = item["id"]
        key = name + "/s0"
        row = root / panel / "training" / (key + ".json")
        check = p.load(row, report["jobs"][key])["result"]["stages"][stage]
        packet, _ = registry.public_paths(base, item)
        t = training.receive(packet)
        roles = t.brief.keys
        for w in check["witnesses"]:
            if not w["missing"]:
                continue
            excluded, target = roles[w["input"]], roles[w["target"]]
            groups = defaultdict(list)
            for r in t.rows:
                starts = tuple(v[0] for _, v in sorted(r["targets"].items()))
                context = tuple(sorted(r["covariates"].items()))
                drives = r["inputs"] | r["auxiliaries"]
                for j in range(1, len(r["time"])):
                    grid = tuple(r["time"][:j+1])
                    active = tuple((k, tuple(v[:j+1])) for k, v in sorted(drives.items())
                                   if k != excluded)
                    groups[grid, starts, context, active].append(
                        (r["targets"][target][j], r["trajectory_id"], drives[excluded][j]))
            gap, grid, start, low, high = max(
                (max(v)[0] - min(v)[0], g, s, min(v), max(v))
                for (g, s, _, _), v in groups.items() if len(v) > 1)
            print(panel, name, excluded, target, gap, grid[-1], start, low, high)
PY
```

For the iid noise illustration use the following fixed two-observation comparison. A table of candidate-generated matches searched for the largest gap cannot be used with this single-test calibration.

```bash
"$PY" - <<'PY'
from scripts.integration_audit.equality import Block, noise_example

g = Block((0.0, 4.0), (1.0, 1.0), (0, 1))
for prior in (0.5, 0.01):
    print(noise_example([g], 1.0, prior_scale=2.0, prior_effect=prior))
PY
```
