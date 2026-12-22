"""Bundle or replay verified training models without importing any model text."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import ports
from scripts.forecast_all import issue
from scripts.graph_family import edits
from scripts.graph_gains.flow import InputGraph
from scripts.graph_release import locks
from scripts.phase_c_run import realize

from . import audit, channel, operators, records, replay, results, run


def parameters(row):
    """Order the original coefficient labels and check their values."""
    parent = row["record"]
    model = parent["model"]
    if "variables" in parent["equations"]:
        parameters = parent["parameters"]
        base = {n: parameters[n] for n in sorted(parameters)}
    elif parent["method"] == "balance":
        chosen = model["search"]["roster"][model["models"]["selected"]]
        names = ports.Graph.restore(chosen["graph"]).parameters()
        base = {n: chosen["p"][n] for n in names}
    elif parent["method"] == realize.LOOP:
        original = model["baseline"]
        base = {
            n: original["parameters"][n] for n in edits.names(tuple(original["terms"]))
        }
        if model["feedback"] is not None:
            base["extra_feedback_gain"] = model["feedback"]["gain"]
    elif parent["method"] == realize.GAIN:
        t = model["trial"]
        graph = InputGraph(model["model"], t["driver"], t["lag"])
        base = dict(
            zip([p[0] for p in graph.table], graph.unpack(t["point"]), strict=True)
        )
        if graph.lag:
            extra = [
                *["delayed_" + graph.labels[i] for i in graph.destinations],
                "log_lag_rate",
            ]
            base.update(zip(extra, t["point"][len(graph.columns) :], strict=True))
    else:
        raise ValueError("Unknown numerical parent")
    if list(base.values()) != row["parent"]["base"]["model"]["point"]:
        raise ValueError("Inconsistent parameter labels")
    return list(base)


def terms(row, arm):
    """Display the binding of each safe operation to simulated or supplied axes."""
    model = results.choices(row)[arm]["model"]
    names = row["levels"]
    n = len(row["parent"]["base"]["model"]["point"])
    items = []
    for term, gain in zip(model["terms"], model["point"][n:], strict=True):
        form, offset = operators.checked(
            term["operation"], term["template"], tuple(term["settings"])
        )
        items.append(
            {
                "port": row["ports"][term["port"]],
                "axes": {
                    k: {"name": names[j], "center": c, "width": s}
                    for k, (j, c, s) in zip(("X", "Y"), term["axes"], strict=True)
                    if k in term["template"]
                },
                "operation": term["operation"],
                "source": term["source"],
                "template": term["template"],
                "setting": dict(zip(form.parameters, term["settings"], strict=True)),
                "gain": gain,
                "offset": offset,
            }
        )
    return items


def _csv(records):
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    fields = list(records[0]) if records else []
    writer.writerow(fields)
    for row in records:
        if row.keys() != set(fields):
            raise ValueError("Inconsistent columns")
        writer.writerow(
            [
                "'" + row[k]
                if isinstance(row[k], str)
                and row[k].lstrip().startswith(("=", "-", "+", "@"))
                else row[k]
                for k in fields
            ]
        )
    return table.getvalue()


def _tables(table, data):
    out = {
        k: []
        for k in (
            "variants",
            "events",
            "contrasts",
            "edits",
            "slots",
            "flags",
            "targets",
            "effort",
        )
    }
    for i, row in enumerate(table):
        tag = f"v{i:02d}"
        variant = row["case"]
        info = data["variants"][variant]
        out["variants"].append(
            {
                "id": tag,
                "variant": variant,
                "numerical_group": row["panel"],
                "events": row["count"],
                **info["scores"],
                **{
                    pair: detail["practical"]
                    for pair, detail in info["comparisons"].items()
                },
                "request": info["provider_status"],
                "parent_type": info["method"],
                "scope": info["scope"],
                "paths": info["paths"],
            }
        )
        out["effort"].append({"id": tag, **data["effort"]["scores"][variant]})
        for pt in results.fixed_misses(row):
            out["flags"].append(
                {
                    "id": tag,
                    **{k: v for k, v in pt.items() if k not in ("abs", "abs_sd")},
                    **pt["abs"],
                }
            )
        for arm, candidate in results.choices(row).items():
            key = {"id": tag, "arm": arm}
            summary = candidate["review"]["report"]
            for event, v in summary["events"].items():
                for n, score in v.items():
                    out["events"].append(
                        {**key, "event": event, "target": n, "nmse": score}
                    )
            for n, score in summary["per_target"].items():
                out["targets"].append(
                    {**key, "target": n, "training_sd": row["scales"][n], "nmse": score}
                )
            for c in summary["contrasts"]["pairs"]:
                out["contrasts"].append(
                    {
                        **key,
                        **c,
                        "changed_auxiliaries": " ".join(c["changed_auxiliaries"]),
                    }
                )
            for j, t in enumerate(terms(row, arm)):
                out["edits"].append(
                    {
                        **key,
                        "term": j + 1,
                        "name": t["port"]["name"],
                        "mode": t["port"]["mode"],
                        "gain": t["gain"],
                        "center_value": t["offset"],
                        "source": t["source"],
                        "operation": t["operation"],
                        "template": t["template"],
                        "constants": json.dumps(t["setting"]),
                        "coordinates": json.dumps(t["axes"]),
                    }
                )
            for s in candidate.get("slots", []):
                out["slots"].append(
                    {
                        **key,
                        "slot": s["slot"],
                        "source": (s["term"] or {}).get("source", "refit"),
                        "operation": (s["term"] or {}).get("operation", ""),
                        "key": s["key"],
                        "objective": s["mode"],
                        "callbacks": s["calls"],
                        "extra_rollouts": s["derivative_replays"],
                        "checks": len(s["audits"]),
                        "admitted": sum(not v["violations"] for v in s["audits"]),
                        "selected": any(
                            v["id"] == candidate["id"] for v in s["audits"]
                        ),
                        "termination": s["status"],
                    }
                )
    return {f"{k}.csv": _csv(v) for k, v in out.items()}


def _bytes(d):
    return json.dumps(
        d, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def _file(z, name, blob):
    entry = ZipInfo(name)
    entry.compress_type = ZIP_DEFLATED
    entry.external_attr = 0o600 << 16
    z.writestr(entry, blob)


def channel_table(table, data):
    """One row per arm per measured contrast, including unresolved queries."""
    output = []
    fields = (
        "total",
        "driver_at_off",
        "driver_at_on",
        "aux_at_off",
        "aux_at_on",
        "interaction",
        "total_rms",
        "driver_at_off_rms",
        "driver_at_on_rms",
    )
    for i, row in enumerate(table):
        pairs = data["cases"][row["case"]]["pairs"]
        for index, pair in enumerate(pairs):
            for arm in results.ARMS:
                d = pair["by_arm"][arm]
                output.append(
                    {
                        "variant": f"v{i:02d}",
                        "pair_index": index,
                        "arm": arm,
                        **{
                            k: v for k, v in pair.items() if k not in ("path", "by_arm")
                        },
                        "declared_route": " -> ".join(pair["path"]),
                        "unresolved": " | ".join(d.get("unresolved", [])),
                        **{k: None if "unresolved" in d else d[k] for k in fields},
                    }
                )
    return _csv(output)


def build(path: Path):
    table = list(audit.load(path / "audit"))
    receipt = sealed_read(path / "summary.json")
    records.same(
        receipt["audit"],
        sealed_read(path / "audit/results.json")["artifact_sha256"],
        "Wrong analysis",
    )
    csvs = _tables(table, receipt)
    probes = channel.read(path, receipt["audit"])
    csvs["sensitivity.csv"] = channel_table(table, probes)
    for name, content in csvs.items():
        (path / name).write_text(content)
    dest = path / "coupled-revision.zip"
    with NamedTemporaryFile(dir=path) as stream:
        with ZipFile(stream, "w") as z:
            index = {}
            _file(z, "README.md", Path(__file__).with_name("archive.md").read_bytes())
            _file(z, "summary.json", _bytes(receipt))
            for name, content in csvs.items():
                _file(z, name, content)
            for i, case in enumerate(table):
                tag = f"v{i:02d}"
                items = {
                    arm: replay.export(
                        case["record"], value["model"], case["parent"]["grid"]["fine"]
                    )
                    for arm, value in results.choices(case).items()
                }
                schedules = case["requests"]
                evidence = {
                    "curves": case["curves"],
                    "scales": case["scales"],
                    "targets": case["targets"],
                    "ports": case["ports"],
                    "levels": case["levels"],
                    "parameters": parameters(case),
                    "promotions": case["promotions"],
                    "terms": {k: terms(case, k) for k in items},
                    "report": {k: results.report(case, k) for k in items},
                    "post_selection": probes["cases"][case["case"]],
                    "structural": {
                        k: v["review"]["structural"]
                        for k, v in results.choices(case).items()
                    },
                    "grid": case["parent"]["grid"],
                    "mechanism_scope": case["parent"]["scope"],
                    "mechanisms": case["parent"]["mechanisms"],
                }
                index[tag] = {
                    "case": case["case"],
                    "design": content_hash(schedules),
                    "evidence": content_hash(evidence),
                    "models": {},
                }
                for arm, item in items.items():
                    records.same(
                        case["checks"][arm]["item_sha256"],
                        item["sha256"],
                        "Wrong portable model",
                    )
                    index[tag]["models"][arm] = item["sha256"]
                    _file(z, f"{tag}/{arm}.json", _bytes(item))
                _file(z, f"{tag}/schedules.json", _bytes(schedules))
                _file(z, f"{tag}/evidence.json", _bytes(evidence))
            _file(z, "index.json", _bytes(index))
        stream.flush()
        # Publish only a complete archive. bytes are deterministic across rebuilds.
        with ZipFile(stream) as z:
            if z.testzip() is not None:
                raise ValueError("Incomplete archive")
        with NamedTemporaryFile(dir=path, delete=False) as output:
            stream.seek(0)
            output.write(stream.read())
        os.replace(output.name, dest)
    return {
        "file": str(dest),
        "index_sha256": content_hash(index),
        "variants": len(index),
    }


def gap(predictions, expected, sd):
    """Reject invalid layouts, nonfinite responses and broadcasting accidents."""
    if not predictions or not sd:
        raise ValueError("Missing forecasts")
    difference = 0.0
    for p, q in zip(predictions, expected, strict=True):
        if p.keys() != q.keys() or p.keys() != sd.keys():
            raise ValueError("Different targets")
        for k, scale in sd.items():
            v, w = np.asarray(p[k]), np.asarray(q[k])
            if (
                v.shape != w.shape
                or v.ndim != 1
                or v.size < 2
                or not np.isfinite(scale)
                or scale <= 0
                or not np.isfinite(v).all()
                or not np.isfinite(w).all()
            ):
                raise ValueError("Invalid archived curve")
            difference = max(difference, float(np.max(np.abs(v - w) / scale)))
    return difference


def _check(job):
    archive, tag, arm, packet = job
    with ZipFile(archive) as z:
        row = json.loads(z.read("index.json"))[tag]
        item = json.loads(z.read(f"{tag}/{arm}.json"))
        requests = json.loads(z.read(f"{tag}/schedules.json"))
        records.same(item["sha256"], row["models"][arm], "Wrong entry")
        records.same(content_hash(requests), row["design"], "Different schedule")
        records.same(item["sha256"], packet["item_sha256"], "Verified model differs")
        # Forecast before opening the observations file.
        predictions = replay.predict(item, requests)
        evidence = json.loads(z.read(f"{tag}/evidence.json"))
        records.same(content_hash(evidence), row["evidence"], "Evidence differs")
        expected = [c["forecast"][arm] for c in evidence["curves"]]
        delta = gap(predictions, expected, evidence["scales"])
        if delta > 1e-9:
            raise ArithmeticError(f"Forecast disagreement {tag}/{arm}")
    return {"n": len(predictions), "max_gap_sd": delta}


def verify(path, workers, arm=None, name=None):
    with ZipFile(path) as z:
        roster = json.loads(z.read("index.json"))
        if name and name not in roster:
            raise ValueError("No such entry")
        jobs = [
            (path, k, a, {"item_sha256": tag})
            for k, v in roster.items()
            for a, tag in v["models"].items()
            if (arm is None or a == arm) and (not name or name == k)
        ]
    if not jobs:
        raise ValueError("No matching models")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        checks = list(pool.map(_check, jobs))
    return {
        "models": len(checks),
        "rollouts": sum(c["n"] for c in checks),
        "max_gap_sd": max(c["max_gap_sd"] for c in checks),
    }


def forecast(archive: Path, name: str, arm: str, requests: list, out: Path) -> dict:
    """Issue a fixed policy's forecasts without loading the comparison or labels."""
    if arm not in results.ARMS or not isinstance(requests, list) or not requests:
        raise ValueError("Choose a known arm and supply input-only schedules")
    with ZipFile(archive) as z:
        roster = json.loads(z.read("index.json"))
        if name not in roster:
            raise ValueError("No such entry")
        item = json.loads(z.read(f"{name}/{arm}.json"))
    unsigned = {k: v for k, v in item.items() if k != "sha256"}
    if (
        item["format"] != replay.FORMAT
        or item["sha256"] != content_hash(unsigned)
        or item["sha256"] != roster[name]["models"][arm]
    ):
        raise ValueError("Chosen model does not match its record")
    for q in requests:
        issue.validate(item["parent"]["layout"], q)
    with _lock(out):
        plan = sealed_write(
            out / "selection.json",
            {
                "case": name,
                "arm": arm,
                "model": item["sha256"],
                "code": records.sources("package", "replay"),
                "implementation": run.identity(),
                "requests": content_hash(requests),
            },
        )["artifact_sha256"]

        def simulate(event):
            return issue._attempt(
                lambda: (replay.predict(item, [event])[0], {}),
                event,
                item["parent"]["domains"],
            )

        predictions = [
            locks.stage(out, f"event-{i:06d}", plan, lambda q=q: simulate(q))
            for i, q in enumerate(requests)
        ]
        saved = sealed_write(
            out / "predictions.json", {"plan": plan, "events": predictions}
        )
        return {
            "arm": arm,
            "case": name,
            "requested": len(requests),
            "issued": sum(p["status"] == "forecast" for p in predictions),
            "with_warnings": sum(bool(p.get("warnings")) for p in predictions),
            "file": str(out / "predictions.json"),
            "sha256": saved["artifact_sha256"],
        }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    build_p = sub.add_parser("build")
    build_p.add_argument("root", type=Path)
    check = sub.add_parser("verify")
    check.add_argument("archive", type=Path)
    check.add_argument("--case")
    check.add_argument("--arm", choices=results.ARMS)
    check.add_argument("--workers", default=1, type=int)
    predict = sub.add_parser("forecast")
    predict.add_argument("archive", type=Path)
    predict.add_argument("--case", required=True)
    predict.add_argument("--arm", choices=results.ARMS, required=True)
    predict.add_argument("--requests", type=Path, required=True)
    predict.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "build":
        report = build(args.root)
    elif args.action == "forecast":
        report = forecast(
            args.archive,
            args.case,
            args.arm,
            json.loads(args.requests.read_text()),
            args.out,
        )
    else:
        report = verify(args.archive, args.workers, args.arm, args.case)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
