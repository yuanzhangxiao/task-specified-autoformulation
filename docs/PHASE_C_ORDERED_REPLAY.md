# Reproducing the specification study

[Study findings](PHASE_C_ORDERED_RESULTS.md) ·
[First registration](PHASE_C_ORDERED_ASSESSMENT_PLAN.md) ·
[Whole-event extension](PHASE_C_ORDERED_EXCHANGE_PLAN.md) ·
[Prior extension](PHASE_C_ORDERED_SCALE_PLAN.md) ·
[Commitments](../configs/phase_c_ordered_receipts_v1.json)

## What was fixed, and when?

| Commit | Commitment |
|---|---|
| `a8b05f6c` | Five questions, risk budgets, primary controls and simulation settings |
| `57a604db` | First predictions and blind answers before unblinding |
| `46784bab` | First evaluation and the new whole-event protocol |
| `43e22db7` | Second blind submission, including all four competing decisions |
| `94518aa5` | Numerical replay, theory and the separate prior-sensitivity plan |

The two blind submissions were committed before their respective truth
keys were examined. The [first](PHASE_C_ORDERED_BLIND_RECEIPT.md) and
[second](PHASE_C_ORDERED_EXCHANGE_RECEIPT.md) receipts list the original
identities. The stages separate issuing predictions from assessing the
responses. The packet format contains both panels, so this is procedural
separation in a shared workspace. A replay is verification of disclosed
results. It cannot be counted as another blind evaluation.

## Check the evidence without the project environment

The research archive contains the two scored synthetic panels, complete
predictions, precommitted answers, all experimental tables and offline
visualizations. To check its contents using only a Python 3.11+ standard
library, run from a trusted copy of this checkout.

```bash
python3 scripts/ordered_assessment/verify.py \
  output/ordered-assessment-20261223/review/EVIDENCE.zip
```

The same command works with the distributed `verify.py` and `brief.py`
together. The checker reads the ZIP without extracting it. It checks the
file list against the included hashes, checks the analysis records against
the external evidence commitment, verifies the raw packets against their
manifests and recounts the main decisions from CSV rows. It does not fit
equations. The scientific commitment excludes presentation metadata.
See the [archive guide](../scripts/ordered_assessment/READ_EVIDENCE.md)
for all fields and denominators.

## Rebuild from the generators and the frozen training roster

Run from the repository root with the project virtual environment active.
The original machine was ARM macOS. Recorded versions were CPython 3.12.16,
NumPy 2.3.5, SciPy 1.16.3, pandas 2.3.3, Pydantic 2.12.5 and CasADi 3.7.2.
The launcher restricts numerical kernels to one thread per worker. The
last argument can be 1 through 16. All stages run locally on CPUs.

```bash
source .venv/bin/activate
bash scripts/ordered_assessment/replay.sh \
  output/ordered-assessment-rebuild \
  output/connected-rehearsal-20261222/inputs \
  output/formal-freeze-20261223/main/method/method.json 3
```

The [launcher](../scripts/ordered_assessment/replay.sh) requires the original
28 public **training** packets and the [frozen method](PHASE_C_FORMAL_FREEZE.md).
It authenticates their contents. The design audit uses no post-start
target values in its decisions. No raw benchmark packets are bundled
in the research archive. The two synthetic providers depend only on their
committed sources, plans and runtime, and the statistical exercises do
not receive benchmark identifiers. The launcher never requests official
validation or test data, network access, a GPU or a language model.

1. `design` reconstructs exact comparisons and whole-event assignments.
2. For each provider, `generate prepare` and `generate release` reproduce
   the private roster, public packets and expected manifests. `transfer`
   and `challenge` bind predictions from A before assessment on B. The
   two independent scorers require the original submission digests.
3. `simulate`, `stress` and `scale_study` rebuild condition-level batches.
4. `numerics` recomputes the likelihood rankings using an alternative
   factorization. `tabulate` checks each saved stage, releases row tables
   and constructs the seal. `report` authenticates the result and builds
   the local HTML viewer.

The replay writes into `provider-1`, `provider-2` and `study` below the
chosen output directory. Run the same command again to resume. Completed
batches have parent identities and deterministic streams. Different
options, code or runtime can invalidate a receipt. Use a new directory
for a separate study. Floating-point or compression differences between
platforms can also prevent byte-level replay. Retain the original
commitments.

### Smoke tests

```bash
export PYTHONPATH=src:.
pytest -q tests/test_ordered_assessment*.py \
  tests/test_orion_assessment.py tests/test_orion_exchange.py
python -m scripts.ordered_assessment.simulate --smoke --root output/ordered-smoke/sim
python -m scripts.ordered_assessment.stress --smoke --root output/ordered-smoke/noise
python -m scripts.ordered_assessment.scale_study --smoke --root output/ordered-smoke/prior
```

Smoke batches use separate directories and cannot be substituted for the
registered results.

## Render and package an exact replay

The plotting brief uses ReportLab 4.4.9 (original renderer CPython 3.12.14)
and can use a separate Python environment. The PDF and HTML bytes are
bound to this publication. Output files are immutable on resume.

```bash
export PYTHONPATH=src:.
r=output/ordered-assessment-rebuild
s="$r/study"
python3 scripts/ordered_assessment/brief.py \
  --folder "$s/evidence" --out "$s/review/BRIEF.pdf"
python -m scripts.ordered_assessment.package \
  --root "$s" --first "$r/provider-1" --second "$r/provider-2" \
  --html "$s/review/REPORT.html" --pdf "$s/review/BRIEF.pdf" \
  --out "$s/review/EVIDENCE.zip"
python3 scripts/ordered_assessment/verify.py "$s/review/EVIDENCE.zip"
```

| Object | SHA-256 |
|---|---|
| Independent numerical replay | `3e696713eaa786fae0a716078feeb743a21e4b2d2fcf72ac7a4bbabb984f571a` |
| Prior experiment | `435111614f198476e508c4d5dd1825d14297f2cf199403cc7a53f7a286c9309f` |
| Complete evidence | `6b5a0c9f2d2ebcc079c17f3d308422b2a6bd6b49d3e7461d7cfa853792a7cc33` |
| HTML file | `5e13c066077a6224364420b3e0ba9086ffd72ea2722e19e41b7cd2febbcd08ab` |
| PDF file | `1180999e7a58578b33751a531225bcb11cb7352dab69fe07a8d30847f1472bfd` |

The first three are SHA-256 of sorted canonical JSON without its own
`artifact_sha256` field. The last two are raw file digests.
