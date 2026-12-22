"""Separate a model's direct schedule sensitivity from concurrent supplied changes.

These post-selection queries do not enter the fit. Crossing schedules does not
create experimental observations or identify causal mechanisms.
"""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import channel, records
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.shape_screen import assemble

from . import audit, predict, wiring

COMPARE = ("parent", "simple", "final")


def _mixed(record, proof, choice, sd, requests):
    """Differentiate failure of a mixed query from evidence of zero sensitivity."""
    try:
        system, _ = predict.bind(record, choice, proof, requests)
        curves, _ = predict.simulate(record, system, choice, requests, sd)
        return [(v, None) for v in curves]
    except (ArithmeticError, ValueError, RuntimeError) as e:
        if len(requests) == 1:
            return [(None, str(e))]
    k = len(requests) // 2
    return _mixed(record, proof, choice, sd, requests[:k]) + _mixed(
        record, proof, choice, sd, requests[k:]
    )


def evaluate(record, proof, case):
    if case["status"] != "assessed":
        return {"status": "unavailable_equation_adapter", "pairs": [], "queries": 0}
    events = {e["id"]: e for e in case["events"]}
    requests = {k: inputs(r | {"targets": r["observed"]}) for k, r in events.items()}
    measures = {k: case["reports"][k]["contrasts"]["pairs"] for k in COMPARE}
    links, designs = {}, {}
    for j, pair in enumerate(measures["parent"]):
        off, on = (requests[pair[k]] for k in ("off", "on"))
        ab, ba = channel.cross(off, on, pair)
        if pair["changed_auxiliaries"]:
            a, b = content_hash(ab), content_hash(ba)
            links[j] = a, b
            designs[a], designs[b] = ab, ba
    results = [
        {
            k: p[k]
            for k in (
                "on",
                "off",
                "target",
                "driver",
                "peak_time",
                "mandatory",
                "observed",
                "changed_auxiliaries",
            )
        }
        for p in measures["parent"]
    ]
    cache = {}
    for k in COMPARE:
        rule = case["models"][k]
        key = content_hash(rule)
        if key not in cache:
            catalog = list(designs)
            raw = [
                result
                for j in range(0, len(catalog), 8)
                for result in _mixed(
                    record,
                    proof,
                    rule,
                    case["scales"],
                    [designs[x] for x in catalog[j : j + 8]],
                )
            ]
            cache[key] = dict(zip(catalog, raw, strict=True))
        graph = record
        if rule["route"]:
            base = predict.system.System.load(record, list(requests.values()))
            graph = wiring.declaration(base, record, rule["route"])
        for j, (r, p) in enumerate(zip(results, measures[k], strict=True)):
            if any(
                p[x] != r[x]
                for x in ("on", "off", "target", "driver", "peak_time", "observed")
            ):
                raise ValueError("Inconsistent pair roster")
            name = p["target"]
            path = channel.path_to(graph["dependencies"], p["driver"], name)
            off, on = events[p["off"]], events[p["on"]]
            y00, y11 = off["forecast"][k][name], on["forecast"][k][name]
            if j in links:
                (a, e), (b, f) = [cache[key][x] for x in links[j]]
                if e or f:
                    r[k] = {"path": path, "unresolved": [x for x in (e, f) if x]}
                    continue
                y10, y01 = a[name], b[name]
            else:
                y10, y01 = y11, y00
            r[k] = {
                "path": path,
                **channel.decompose(y00, y10, y01, y11, p, off["time"]),
            }
    return {"status": "checked", "queries": len(designs) * len(cache), "pairs": results}


def _code():
    return {
        "measurement": content_hash(Path(__file__).read_text()),
        "arithmetic": records.sources("channel"),
        "numerical": predict.implementation(),
    }


def _job(root, name, tag, receipt, pin, parent):
    file = root / "audit" / tag / "verification.json"
    row = sealed_read(file)
    if row["artifact_sha256"] != receipt:
        raise ValueError("Different numerical data")
    if tag != parent["public"]:
        raise ValueError("Different case")
    snapshot = sealed_read(root / "source" / tag / "snapshot.json")
    if snapshot["artifact_sha256"] != parent["snapshot"]:
        raise ValueError("Different parent")
    rec = snapshot["value"]["parent"]
    proof = sealed_read(root / "models" / tag / "base/constraints.json")["value"]
    folder = root / "effects" / tag
    with _lock(folder):
        data = locks.stage(
            folder,
            "queries",
            content_hash([pin, receipt]),
            lambda: evaluate(rec, proof, row["value"]),
        )
        key = sealed_read(folder / "queries.json")["artifact_sha256"]
    print("compared", name, data["queries"], flush=True)
    return key


def measure(root: Path, workers: int = 1):
    manifest, _ = audit.read(root)
    parents = assemble.index(root / "source")["tasks"]
    folder = root / "effects"
    with _lock(folder):
        code = _code()
        pin = locks.pin(folder, {"audit": manifest["artifact_sha256"]}, code)
        work = {
            k: (root, k, manifest["public"][k], v, pin, parents[k])
            for k, v in manifest["receipts"].items()
        }
        out = execute(_job, work, workers)
        if code != _code():
            raise ValueError("Changed measurement program")
        return sealed_write(folder / "manifest.json", {"plan": pin, "tasks": out})


def read(root, verified):
    folder = root / "effects"
    plan = cold.check_plan(folder, {"audit": verified["artifact_sha256"]}, _code())
    record = sealed_read(folder / "manifest.json")
    if plan != record["plan"] or record["tasks"].keys() != verified["public"].keys():
        raise ValueError("Mismatched effects")
    result = {}
    for name, sha in record["tasks"].items():
        row = sealed_read(folder / verified["public"][name] / "queries.json")
        if row["artifact_sha256"] != sha:
            raise ValueError("Different measurement")
        result[name] = row["value"]
    return result
