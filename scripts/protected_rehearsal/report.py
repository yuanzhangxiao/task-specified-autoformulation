"""Generate an offline reader, machine-readable tables and a portable archive."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.coupled_revision.report import safe_json
from scripts.graph_release import locks

from . import ledger, portal, tables

VIEW = Path(__file__).with_name("viewer.html")
TOKEN = "__REHEARSAL_PAYLOAD__"
README = """Protected revision of coupled dynamical systems

Open REPORT.html locally. It includes the plots, equations and forecast
comparisons. Use the event and target menus to examine any measured trace.
All examples, model choices and comparisons use training data only.

results/summary.json gives unrounded aggregate statistics and input identities.
The vNN identifiers use the same order as results/variants.csv. A numerical
group can have multiple public presentations. These reuse observations.
results/presentations.csv gives paired scores and upstream fitting choices
on identical numerical histories by role. The post-compilation renaming
audit in summary.json is a different experiment.
The five stages in the main tables are the starting model, coefficient refit,
lowest-error admissible expansion, simplest candidate in the error band
and final attempted recovery. The last one keeps the previous choice if
the recovery is unsuccessful. The comparison policy is reported separately.

results/EQUATIONS.txt lists equations, internal units and initial conditions.
results/features.csv includes each scored output in every primary stage.
The tests column includes measured and predicted values, and success flags.
results/responses.csv includes all matched pairs. The hypothetical mixed
schedules use one supplied input with the auxiliary histories from the
other event. They measure model sensitivity, with no observed truth for
these hypothetical schedules. These queries cannot establish causality.
results/slots.csv and results/checks.csv include failed attempts. A pilot
that skipped fitting can have a slot with no checks. An admissible checkpoint
need not win. A discarded alternative cannot issue a forecast.
results/controls.csv pairs the two independent searches. Indices in feature
warnings are zero-based event and internal output coordinates.
results/simplification.csv compares nested subsets of the same admitted
shortlists before the final response step. These are conditional costs.
When present, results/continuation.csv records every branch that changed
when protecting all measured successes of the lowest-error expansion.
"Keep gains" shows the full alternative policy after repeating the response
step on those branches. Unchanged branches reuse their primary result.
Where included, results/alignment.csv compares two optimizers on the same
response attempts. Each solver had the same cap. "Aligned" includes the
committed worst event limits in the optimization. The primary recommendations
stay fixed. The display lets you inspect the alternate equations and curves.

MODELS.zip contains the frozen numerical selections and the original fallback
models. Its manifest maps public packet labels to a directory and selection
digest. Use the autoformalism project with its pinned Python environment.
After extracting MODELS.zip into a directory called models, run

python -m scripts.protected_rehearsal predict --model models/PUBLIC_DIGEST \\
    --expected SELECTION_DIGEST --requests requests.json --out predictions.json

requests.json contains a list of input-only event objects. See
autoformalism.research.integrated_forecast.inputs for the field names.
No post-start target values may be supplied. Include the public schedule,
permitted auxiliary histories and recorded initial conditions. The reported
predictions were separately replayed in reverse event order from this archive.

SHA256SUMS lists every distributed file other than the checksum list itself.
The export is a training study. It is not a result on unseen interventions.
"""


def _entries(summary, key):
    for i, name in enumerate(sorted(summary["choices"])):
        q = summary[key]["choices"].get(name)
        if q:
            yield {"variant": f"v{i:02d}", "name": name, **q}


def _layers(out, table, summary, changes):
    pairs, traces = tables.build(out, table, changes, summary)
    tables.write(out / "presentations.csv", summary["equivalent_inputs"]["pairs"])
    for field in ("controls", "referrals", "simplification"):
        tables.write(out / (field + ".csv"), list(_entries(summary, field)))
    for key in ("alignment", "continuation"):
        if key in summary:
            tables.write(out / (key + ".csv"), list(_entries(summary, key)))
    return pairs, traces


def page(payload):
    template = VIEW.read_text(encoding="utf-8")
    key = "__REHEARSAL_SCRIPT__"
    script = VIEW.with_suffix(".js").read_text(encoding="utf-8")
    if template.count(TOKEN) != 1 or template.count(key) != 1:
        raise ValueError("Expected one study in the report")
    if "</script" in script.lower() or TOKEN in script:
        raise ValueError("Unescaped script boundary")
    return template.replace(key, script).replace(TOKEN, safe_json(locks.plain(payload)))


def _zip(path: Path, files: dict):
    """Use a fixed entry order and reproducible timestamps. Verify every member."""
    checksums = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {k}\n"
        for k, data in sorted(files.items())
    )
    files = files | {"SHA256SUMS": checksums.encode()}
    pending = path.with_suffix(".zip.part")
    with ZipFile(pending, "w") as f:
        for k, b in sorted(files.items()):
            f.writestr(ZipInfo(k), b, compress_type=ZIP_DEFLATED)
    with ZipFile(pending) as f:
        if sorted(files) != f.namelist() or any(
            f.read(k) != b for k, b in files.items()
        ):
            raise ValueError("Incomplete report bundle")
    pending.replace(path)


def render(root: Path):
    """Every linked result is derived from checked training receipts."""
    table, summary, changes, controls, aligned, alternatives = ledger.collect(root)
    out = root / "results"
    pairs, traces = _layers(out, table, summary, changes)
    payload = portal.data(
        root, table, summary, controls, pairs, traces, aligned, alternatives
    )
    (out / "summary.json").write_text(
        json.dumps(locks.plain(summary), sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )
    html = root / "REPORT.html"
    pending = html.with_suffix(".html.part")
    pending.write_text(page(payload), encoding="utf-8")
    pending.replace(html)
    bundle = root / "protected-rehearsal.zip"
    models = (root / "models/MODELS.zip").read_bytes()
    if hashlib.sha256(models).hexdigest() != summary["detached"]["archive"]:
        raise ValueError("Model files changed while rendering")
    files = [
        "variants.csv",
        "events.csv",
        "features.csv",
        "responses.csv",
        "checks.csv",
        "slots.csv",
        "models.csv",
        "referrals.csv",
        "controls.csv",
        "simplification.csv",
        "presentations.csv",
        "summary.json",
        "EQUATIONS.txt",
    ]
    if aligned:
        files.append("alignment.csv")
    if alternatives is not None:
        files.append("continuation.csv")
    _zip(
        bundle,
        {
            "README.txt": README.encode(),
            "REPORT.html": html.read_bytes(),
            "MODELS.zip": models,
            **{f"results/{name}": (out / name).read_bytes() for name in files},
        },
    )
    return str(html)
