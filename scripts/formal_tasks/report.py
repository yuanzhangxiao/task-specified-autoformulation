"""Offline exploration and replay packet for completed training assessments."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import tempfile
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.formal_task import Task
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_release import release
from scripts.protected_rehearsal import replication

from . import assess, guide, observed, positions, public_view, tables

_PAIR = ("driver", "target", "on", "off", "start", "peak_time", "observed", "rms")


def _json(payload) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _cell(v):
    """Protect free text when opened as a spreadsheet. Numbers stay numeric."""
    if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + v
    return v


def _csv(records) -> str:
    buf = io.StringIO(newline="")
    writer = None
    for record in records:
        if writer is None:
            writer = csv.DictWriter(buf, fieldnames=list(record), lineterminator="\n")
            writer.writeheader()
        writer.writerow({k: _cell(v) for k, v in record.items()})
    return buf.getvalue()


def _source(tasks: Path, row: dict) -> tuple[str, list]:
    folder = tasks / row["name"]
    if {p.name for p in folder.iterdir()} != {"train.json", "proposer_prompt.txt"}:
        raise ValueError("Use isolated public packets")
    text, data = release.packet(folder)
    info = row["details"]
    if (
        sha256(text.encode()).hexdigest() != info["source_sha256"]
        or content_hash(data) != info["training"]
        or len(data) != info["events"]
    ):
        raise ValueError("Source differs from assessed inputs")
    return text, data


def _case(row: dict, source: str, data: list) -> dict:
    """All observed targets and full precision predictions are available offline."""
    return row | {
        "prompt": source,
        "numbers": tables.by_variant(row),
        "counts": {k: observed.joint_counts([v]) for k, v in row["stats"].items()},
        "events": [
            {"id": r["trajectory_id"], "time": r["time"], "targets": r["targets"]}
            for r in data
        ],
    }


def _attempts(directory: Path, row: dict) -> list[dict]:
    """Read only the intervention trials that led to the issued model."""
    tag = row["public"]
    selected = sealed_read(directory / tag / "selection.json")
    record = sealed_read(directory / "runs" / tag / "decision.json")
    if (
        selected["artifact_sha256"] != row["selection"]
        or record["artifact_sha256"] != selected["revision"]
        or record["public"] != tag
    ):
        raise ValueError("Repair history differs from the selected model")
    result = record["result"]
    if result is None:
        return []
    focus = result["recovery"]["focus"]
    if focus != row["review"]["focus"] or (focus is None and result["slots"]):
        raise ValueError("Changed response under review")
    chosen = result["rule"]["choice"]
    checks = []
    for slot in result["slots"]:
        route = slot["offer"]
        for audit in slot["audits"]:
            pair = audit["contrast"]
            if pair is not None and any(pair[k] != focus[k] for k in _PAIR):
                raise ValueError("Attempt scored on another response")
            checks.append(
                {
                    "attempt": slot["tag"],
                    "edit": route["route"]["kind"] if route else "refit",
                    "checkpoint": audit["id"],
                    "nmse": audit["nmse"],
                    "predicted": pair["predicted"] if pair else None,
                    "rmse": pair["rmse"] if pair else None,
                    "response_passed": pair["adequate"] if pair else None,
                    "violations": " | ".join(audit["violations"]),
                    "selected": audit["id"] == chosen,
                }
            )
    return checks


def _repair_table(plots: list[dict]):
    """Label the audit results with public identifiers only after verification."""
    for row in plots:
        focus = row["review"]["focus"]
        for check in row["repairs"]:
            yield {
                "variant": row["name"],
                **{k: focus[k] for k in _PAIR},
                **check,
            }


def html(payload: dict) -> str:
    """Use a local template and avoid interpreting any data as markup."""
    data = (
        _json(payload)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    path = Path(__file__).parent
    template = (path / "viewer.html").read_text()
    body = (path / "viewer.js").read_text()
    return template.replace("/*INTERACTION*/", body).replace("/*SEALED_DATA*/", data)


def _readme(s: dict, sample: dict, path: str, binding: dict | None = None) -> str:
    agg = s["all"]["final"]
    named = ""
    if binding:
        tag = sample["public"]
        named = f"""
The model used stable numerical names assigned in declaration order.
The report, tables, tasks and equations use the public names. The original
internal receipts in commands.json and MODELS.zip use the numerical names.
The bindings folder gives their correspondence. The first command above
uses numerical names. To use the original public notation instead, run

```bash
python -m scripts.formal_tasks.forecast \\
  --model "$PACKET/models/{tag}" \\
  --binding "$PACKET/bindings/{tag}.json" \\
  --expected {binding["artifact_sha256"]} \\
  --requests "$PACKET/public-requests/{tag}.json" \\
  --out "$PACKET/public-prediction.json"
```

The prediction file includes the digest of the numerical receipts. For
the original training schedules this value must equal the corresponding
digest in provenance/verified.json. Only aliases change. The numerical
solver and fallback order are identical in both commands.
"""
    return f"""# Formal training rehearsal

Open REPORT.html locally. There are {agg["models"]} presentations,
{s["grouped"]["n"]} numerical panels and {agg["events"]} training events. The
table and curve browser include every issued training prediction. Lower NMSE means
smaller rollout error. Prediction starts at the observed initial values. No
validation or test result contributes.

## Files

* variants.csv and events.csv give the aggregate and per-output errors. The event
  mean repeats for each output. The parent is the initial recommendation of the
  same run. If present, previous denotes a separate earlier training rehearsal,
  used only for comparison.
* forecasts.csv includes the initial row for plotting. Only subsequent rows enter
  NMSE. Feature checks are recorded separately in features.csv. The swing tests
  use a multiplicative interval. The other checks use an absolute tolerance.
* responses.csv gives the paired changes for every method. fixed-auxiliary.csv
  changes a single commanded input in both observed contexts for the strongest
  measured pair per input and output. Missing counterfactual predictions are left
  blank. These are conditional model simulations with no reference outcomes.
* repair-checks.csv lists the checkpoints evaluated within each targeted
  intervention fit. They share the same measured pair and response interval.
  The response flag covers the accuracy check on the main grid. Violations
  also record failures on the second grid and losses of prior successes.
  The start column is the zero-based index of the first response sample.
  Several checkpoints can qualify. Only the chosen one has selected set to True.
  Count distinct attempts within each variant to avoid counting a fit repeatedly.
* TASKS.md groups variants by their formal meaning. The matching file
  tasks.json contains the reviewed interpretations, sources and their exact graph
  implications. equations.json includes the common time transformation, parameters
  and initializations for each training schedule. The executable numerical model
  is in MODELS.zip. Use it for predictions. A model may normalize its signals or
  coordinates internally.
* task-schema.json describes the input fields. The typed validator additionally
  enforces role compatibility and rejects unsupported combinations. If present,
  commands.json shows the effect of changing just one supplied command in each
  of two training contexts. The discrepancy across integration grids measures
  numerical sensitivity. It cannot certify the physical size of an effect.
* When a previous run is supplied, obligations.json records changes in required
  and excluded paths. It checks the earlier fitted graph under the new rules
  without fitting it again. A clause with several alternatives needs only one.
* summary.json gives the independent replay and scores. When included,
  neutral.json is the independently trained comparison under a change of channel
  and document names preserving channel order. The model archive and assessment
  identifiers are in checksums.txt and summary.json.
* The provenance folder gives the sealed input, selection and verification
  records, source identities and numerical package versions for replay.
* Requests contain the initial readings and known schedule only. Event order
  follows the original training rows. Model identifiers are indexed in
  manifest.json inside MODELS.zip.

## Reproduce a prediction

Extract this review packet into an empty directory. From the matching project
checkout and numerical environment set PACKET to that directory. Use a fresh path
for the result.

```bash
export PYTHONPATH=src:. PYTHONHASHSEED=0 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
unzip -q "$PACKET/MODELS.zip" -d "$PACKET/models"
python -m scripts.protected_rehearsal predict \\
  --model "$PACKET/models/{sample["public"]}" \\
  --expected {sample["selection"]} \\
  --requests "$PACKET/{path}" --out "$PACKET/prediction.json"
```

{named}
The example uses the first variant. Models, training forecasts and fitted
parameter values are research outputs. Structural consistency and low training
error alone cannot demonstrate a causal mechanism or generalization. None of the
formal inputs asserts a measurement error distribution.
"""


def _entries(root: Path, public: Path):
    summary, internal = assess.read(root)
    folder, original = positions.original(root)
    cases = {
        k: public_view.present(q, original["tasks"][k]) for k, q in internal.items()
    }
    review = sealed_read(root / "review.json")
    if review["artifact_sha256"] != summary["review"]:
        raise ValueError("Different task receipt")
    numbered = "register" in review
    if numbered:
        yield "provenance/declarations.json", _json(original)
        yield "provenance/numbered.json", _json(review)
    records = replication._collect(root / "run" / "connected")
    verified = sealed_read(root / "run" / "connected" / "verified.json")
    plans = {
        "input": (root / "plan.json", sealed_read(root / "review.json")["plan"]),
        "selection": (root / "run" / "connected" / "plan.json", verified["plan"]),
        "assessment": (root / "assessment" / "plan.json", summary["plan"]),
    }
    for kind, (path, expected) in plans.items():
        plan = sealed_read(path)
        if plan["artifact_sha256"] != expected or not plan["training_only"]:
            raise ValueError("Changed training protocol")
        if (
            kind == "assessment"
            and plan["config"]["submitted"] != verified["artifact_sha256"]
        ):
            raise ValueError("Different assessment source")
        yield f"provenance/{kind}.json", _json(plan)
    if verified["archive"] != summary["archive"]:
        raise ValueError("Model archive differs from the assessed run")
    yield "provenance/verified.json", _json(verified)
    control = None
    if (root / "invariance.json").exists():
        control = sealed_read(root / "invariance.json")
        if (
            not numbered
            or control["primary"] != verified["artifact_sha256"]
            or control["details"].keys() != cases.keys()
        ):
            raise ValueError("Invariance control belongs to another study")
        yield "invariance.json", _json(control)
    path = root / "assessment" / "commands" / "summary.json"
    command = None
    if path.exists():
        command = sealed_read(path)
        if (
            command["study"] != summary["artifact_sha256"]
            or command["items"].keys() != cases.keys()
        ):
            raise ValueError("Command probes belong to another run")
        yield "commands.json", _json(command)
        if numbered:
            command = public_view.probes(command, internal)
    blinded = None
    if (root / "assessment" / "neutral.json").exists():
        blinded = sealed_read(root / "assessment" / "neutral.json")
        if (
            blinded["original"] != summary["artifact_sha256"]
            or blinded["details"].keys() != cases.keys()
        ):
            raise ValueError("Renaming control belongs to another run")
        yield "neutral.json", _json(blinded)
    if records.keys() != cases.keys():
        raise ValueError("Archived model set differs")
    changes = {}
    if "previous" in summary["all"]:
        earlier = root / "assessment" / "previous"
        roster = sealed_read(earlier / "manifest.json")["tasks"]
        for k, q in cases.items():
            ref = roster[k]
            old = sealed_read(earlier / ref["public"] / "selection.json")
            if old["artifact_sha256"] != ref["selection"]:
                raise ValueError("Changed earlier model")
            changes[k] = tables.changed_clauses(old["graph"], q["graph"]) | {
                "identical_curves": q["curves"]["final"] == q["curves"]["previous"]
            }
        yield "obligations.json", _json(changes)
    plots, specifications, equations, rows = [], {}, {}, {}
    for i, (k, q) in enumerate(cases.items()):
        if q["name"] != k or q["forecast_digest"] != records[k]["receipts"]:
            raise ValueError("Different issued predictions")
        text, rows[k] = _source(public, q)
        plot = _case(q, text, rows[k])
        plot["repairs"] = _attempts(root / "run" / "connected", internal[k])
        plots.append(plot)
        specifications[k] = {
            "formal": q["formal"],
            "notes": q["details"],
            "original": text,
        }
        equations[k] = {
            key: q[key]
            for key in (
                "public",
                "method",
                "selection",
                "initial_model",
                "equations",
                "graph",
                "review",
            )
        }
        equations[k]["events"] = [e["id"] for e in plots[-1]["events"]]
        name = f"requests/{q['public']}.json"
        binding = None
        schedules = [inputs(r) for r in rows[k]]
        if numbered:
            yield f"public-requests/{q['public']}.json", _json(schedules)
            binding, schedules = public_view.recheck(internal[k], q, rows[k])
            yield f"bindings/{q['public']}.json", _json(binding)
            specifications[k]["binding"] = binding["artifact_sha256"]
            specifications[k]["numerical_packet"] = q["public"]
        if i == 0:
            yield "README.md", _readme(summary, q, name, binding)
        yield name, _json(schedules)
    payload = {
        "summary": summary,
        "additional": tables.totals(cases),
        "command": command,
        "changes": changes,
        "neutral": blinded,
        "numbered": numbered,
        "invariance": control,
        "cases": plots,
    }
    yield "REPORT.html", html(payload)
    yield "MODELS.zip", (root / "run" / "connected" / "MODELS.zip").read_bytes()
    yield "TASKS.md", guide.render(folder, original)
    yield "tasks.json", _json(specifications)
    yield "task-schema.json", _json(Task.model_json_schema())
    yield "equations.json", _json(equations)
    yield "summary.json", _json(summary)
    yield "variants.csv", _csv(p["numbers"] for p in plots)
    yield "repair-checks.csv", _csv(_repair_table(plots))
    for fname, extract in [
        ("events", tables.events),
        ("responses", tables.interventions),
        ("fixed-auxiliary", tables.crossed),
    ]:
        yield fname + ".csv", _csv(t for q in plots for t in extract(q))
    yield (
        "features.csv",
        _csv(
            t
            for q in plots
            for t in tables.feature_checks(q, equations[q["name"]]["events"])
        ),
    )
    yield (
        "forecasts.csv",
        _csv(t for q in plots for t in tables.forecasts(q, rows[q["name"]])),
    )


def _add(bundle: ZipFile, name: str, data: bytes | str) -> str:
    body = data.encode() if isinstance(data, str) else data
    info = ZipInfo(name)
    info.compress_type = ZIP_DEFLATED
    bundle.writestr(info, body)
    return sha256(body).hexdigest()


def _publish(folder: Path, name: str, body: bytes):
    """An identical rebuild is safe. A different packet needs a new directory."""
    output = folder / name
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
        stream.write(body)
    tmp = Path(stream.name)
    try:
        try:
            os.link(tmp, output)
        except FileExistsError:
            if output.is_symlink() or output.read_bytes() != body:
                raise ValueError(
                    f"Use a new output directory for changed {name}"
                ) from None
    finally:
        tmp.unlink()


def deliver(root: Path, public: Path, out: Path) -> dict:
    """Check every member after compression and publish only a complete report."""
    if out.is_symlink() or out.resolve().is_relative_to(public.resolve()):
        raise ValueError("Separate reports from training inputs")
    packet = io.BytesIO()
    hashes = {}
    with ZipFile(packet, "w") as z:
        for name, data in _entries(root, public):
            hashes[name] = _add(z, name, data)
        _add(
            z,
            "checksums.txt",
            "".join(f"{v}  {k}\n" for k, v in sorted(hashes.items())),
        )
    with ZipFile(packet) as z:
        if len(z.namelist()) != len(hashes) + 1 or any(
            sha256(z.read(k)).hexdigest() != v for k, v in hashes.items()
        ):
            raise ValueError("Incomplete transfer")
        out.mkdir(exist_ok=True, parents=True)
        _publish(out, "REVIEW.zip", packet.getvalue())
        for k in (
            "REPORT.html",
            "variants.csv",
            "summary.json",
            "README.md",
            "TASKS.md",
        ):
            _publish(out, k, z.read(k))
    return {
        "variants": len([k for k in hashes if k.startswith("requests/")]),
        "folder": str(out),
        "report": hashes["REPORT.html"],
        "packet": sha256(packet.getvalue()).hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    print(deliver(args.root, args.public, args.out))
