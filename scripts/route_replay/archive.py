"""Restore a sealed construction and account for actual protected-solver work."""

from __future__ import annotations

from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import protocol
from scripts.forecast_all.score import _scales
from scripts.formal_evaluation import freeze
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.phase_c_run import decision, evidence, portable, suite
from scripts.protected_rehearsal import predict, run

from . import routes, study


def copy_models(source: Path, dest: Path, info: dict) -> None:
    """Materialize only the portable numerical declarations. No solver is called."""
    if any(not n.isidentifier() for n in info["order"]):
        raise ValueError("Invalid method name")
    for name in portable._names(info):
        data = sealed_read(source / name)
        data.pop(ids.DIGEST)
        ids.write(dest / name, data)


def construction(
    job: study.Job, dest: Path, text: str, rows: list[dict], registration: dict
) -> tuple[dict, dict, dict, str, list[dict]]:
    """Link the deployed order to every attempt through the chosen method."""
    root = job.path / "fit/run/construction"
    manifest = ids.read(root / "portable/manifest.json", job.portable)
    ids.exact(manifest["tasks"], {"packet"})
    info = manifest["tasks"]["packet"]
    tag = info["public"]
    if (
        not manifest["training_only"]
        or tag != content_hash([text, rows])
        or tag != registration["tasks"]["packet"]["public"]
        or not len(rows) == info["forecasts"] == manifest["forecasts"]
        or len(info["order"]) != manifest["models"]
    ):
        raise ValueError("Changed training population")
    _, result = suite.check(root, [job.path / "fit/compiled/packet"])
    if result[ids.DIGEST] != manifest["results"]:
        raise ValueError("Different construction result")
    delivery = root / "delivery"
    issued = ids.read(delivery / "issued.json", result["issued"])
    selected = ids.read(delivery / "selected.json", issued["selected"])
    if selected["models"] != {tag: info["decision"]}:
        raise ValueError("Changed first choice")
    replay = delivery / tag / "replay"
    history = ids.read(replay / "issued.json", issued["forecasts"][tag])
    directory = root / "portable" / tag
    copy_models(directory, dest / "base", info)
    item, models = decision.load(dest / "base", info["decision"])
    proof = sealed_read(dest / "base/constraints.json")["value"]
    if (
        item["order"] != info["order"]
        or item["public"] != tag
        or item["events"] != [r["trajectory_id"] for r in rows]
        or len(set(item["events"])) != len(rows)
        or proof != locks.plain(evidence.constraints(text, rows))
    ):
        raise ValueError("Changed order, roles or public evidence")
    for i, r in enumerate(history["records"]):
        receipt = sealed_read(replay / f"event-{i}.json")
        if receipt["plan"] != history["plan"] or receipt["value"] != r:
            raise ValueError("Changed comparison checkpoint")
    requests = [inputs(r) for r in rows]
    kind, events = routes.fitting(item, models, requests, history, info["predicted"])
    record = models[item["order"][0]]
    if job.receipt["model"] is None:
        study.check_stop(job, record, requests, any(q["fallback"] for q in events))
    else:
        original = job.path / "fit/run/source"
        ref = sealed_read(original / "parents.json")["tasks"]["packet"]
        snapshot = ids.read(original / tag / "snapshot.json", ref["snapshot"])["value"]
        if (
            ref["public"] != tag
            or ref["count"] != len(rows)
            or snapshot
            != {"parent": record, "predicted": [q["predicted"] for q in events]}
        ):
            raise ValueError("Earlier parent snapshot differs")
    return item, record, proof, kind, events


def costs(slots: list[dict]) -> dict:
    """Separate slots, optimizer attempts, callbacks and endpoint audits."""
    policy = ids.rules()["primary"]
    summary = run.budget(slots)
    caps = policy["revision_slots"]
    calls = policy["max_evaluations_per_revision_slot"]
    audits = policy["max_audits_per_revision_slot"]
    freeze._budget({"tasks": {"fit": {"effort": summary}}}, policy)
    ledger = []
    for s in slots:
        if (
            s.get("cap", calls) != calls
            or s["calls"] > calls
            or len(s["audits"]) > audits
        ):
            raise ValueError("Different per-slot budget")
        ledger.append(
            {
                "tag": s["tag"],
                "calls": s["calls"],
                "audits": len(s["audits"]),
                "status": s["status"],
                "receipt": content_hash(s),
            }
        )
    return {
        "caps": caps,
        "max_calls": calls,
        "max_audits": audits,
        "slots": ledger,
        "effort": summary,
    }


def selection(
    job: study.Job, item: dict, registration: dict, rows: list[dict]
) -> tuple[dict, dict]:
    """Link the revision ledger to the exact pinned archive or verified stop."""
    done = job.receipt
    path = job.path
    body = {
        "format": predict.FORMAT,
        "implementation": predict.implementation(),
        "base": item[ids.DIGEST],
        "primary": None,
        "graph": item["reviews"][item["order"][0]],
        "scales": _scales(rows),
    }
    if done["model"] is None:
        return body | {"revision": done[ids.DIGEST]}, costs([])
    final = path / "done.json"
    status = sealed_read(final)
    if (
        ids.sha(final) != done["receipt"]
        or done["failure"] is not None
        or any(
            status[k] != done[k] for k in ("model", "run", "verification", "reference")
        )
    ):
        raise ValueError("Changed training completion")
    method = freeze.load(path / "method", done["model"])
    root = path / "fit/run"
    out = root / "connected"
    verified = ids.read(out / "verified.json", done["verification"])
    manifest = ids.read(out / "manifest.json", verified["manifest"])
    if (
        manifest != method["manifest"]
        or method["runtime"] != job.runtime
        or method["catalog"] != job.catalog
        or method["registration"] != registration[ids.DIGEST]
        or verified["archive"] != method["models"]
        or verified["plan"] != manifest["plan"]
    ):
        raise ValueError("Unrelated earlier archive")
    freeze._budget(verified, ids.rules()["primary"])
    ids.exact(manifest["tasks"], {"packet"})
    spec = manifest["tasks"]["packet"]
    ref = sealed_read(root / "source/parents.json")["tasks"]["packet"]
    if (
        spec["public"] != item["public"]
        or spec["order"] != item["order"]
        or spec["original"] != item[ids.DIGEST]
        or spec["events"] != len(rows)
    ):
        raise ValueError("Different parent before historical revision")
    folder, key = protocol.assignment(out, manifest["plan"], ref)
    saved = ids.read(out / item["public"] / "selection.json", spec["selection"])
    archived = run.check_folder(folder, key, saved["revision"])
    result = archived["result"]
    if (
        archived["original_graph"] != body["graph"]
        or archived["public"] != item["public"]
    ):
        raise ValueError("Changed original graph")
    stats = verified["tasks"]["packet"]
    if result:
        budget = costs(archived["prefix"]["slots"] + result["slots"])
        if not result["effort"] == budget["effort"] == stats["effort"]:
            raise ValueError("Slot history does not reproduce actual work")
        body.update(primary=result["rule"], graph=result["graph"])
    else:
        if "effort" in stats or not archived["reason"]:
            raise ValueError("Unaccounted work on retained parent")
        budget = costs([])
    body["revision"] = archived[ids.DIGEST]
    if ids.check(saved, content_hash(body)) != body | {ids.DIGEST: spec["selection"]}:
        raise ValueError("Different numerical selection")
    return body, budget
