"""Pin an existing training run. This entry point never invokes an optimizer."""

from __future__ import annotations

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.formal_task import decode
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import protocol
from scripts.coupled_revision.audit import panel_id
from scripts.forecast_all.score import _scales
from scripts.formal_tasks import forecast, positions, prepare
from scripts.graph_release import locks, release
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import connected, detached, predict, replication, run

from . import identity as ids


def _budget(verified: dict, settings: dict) -> None:
    """Validate actual per-stage costs in addition to binding the budget code."""
    caps = settings["revision_slots"]
    for case in verified["tasks"].values():
        if case.get("outcome") == "unchanged" and "effort" not in case:
            continue
        effort = case.get("effort")
        if not isinstance(effort, dict) or effort.keys() != caps.keys():
            raise ValueError("Unregistered revision stage")
        for phase, p in effort.items():
            if not (
                all(type(p[k]) is int for k in ("slots", "calls", "audits", "attempts"))
                and 0 <= p["attempts"] <= p["slots"] <= caps[phase]
                and 0
                <= p["calls"]
                <= settings["max_evaluations_per_revision_slot"] * p["attempts"]
                and 0
                <= p["audits"]
                <= settings["max_audits_per_revision_slot"] * p["slots"]
            ):
                raise ValueError("Unregistered revision cost")


def _registration(root: Path, compiled: Path, registered: dict) -> tuple[dict, dict]:
    """Require a fresh compilation, the original decision and the issued archive."""
    base = root / "run"
    directory = base / "connected"
    verified = sealed_read(directory / "verified.json")
    manifest = sealed_read(directory / "manifest.json")
    refs, _, cfg = connected.settings(base, compiled)
    key = cold.check_plan(directory, cfg, connected.identity())
    if (
        registered != sealed_read(root / "review.json")
        or manifest["plan"] != key
        or verified["plan"] != key
        or verified["manifest"] != manifest[ids.DIGEST]
        or refs.keys() != registered["tasks"].keys()
        or manifest["tasks"].keys() != registered["tasks"].keys()
        or verified["events"] != registered["events"]
    ):
        raise ValueError("Roster, code or training run changed")
    replication._collect(directory)
    for name, spec in manifest["tasks"].items():
        folder, key = protocol.assignment(directory, manifest["plan"], refs[name])
        selection = sealed_read(directory / spec["public"] / "selection.json")
        job = run.check_folder(folder, key, selection["revision"])
        result = job["result"]
        if selection[ids.DIGEST] != spec["selection"]:
            raise ValueError("Unrecognized model")
        if result is None:
            if selection["primary"] is not None or "effort" in verified["tasks"][name]:
                raise ValueError("Missing edit history")
            continue
        effort = run.budget(job["prefix"]["slots"] + result["slots"])
        if (
            result["rule"] != selection["primary"]
            or result["graph"] != selection["graph"]
            or effort != result["effort"]
            or effort != verified["tasks"][name]["effort"]
        ):
            raise ValueError("Unverified edit history or individual slot cost")
    return manifest, verified


def _routes(saved: dict, item: dict) -> list[dict]:
    """Bind the revised model, then each earlier model in its serialized order."""
    routes = []
    if saved["primary"] is not None:
        routes.append(
            {
                "model": content_hash(saved["primary"]),
                "choice": saved["primary"]["choice"],
                "method": None,
                "graph": content_hash(saved["graph"]),
            }
        )
    for name in item["order"]:
        routes.append(
            {
                "model": item["models"][name],
                "choice": None,
                "method": name,
                "graph": content_hash(item["reviews"][name]),
            }
        )
    return routes


def _item(base: Path, model: Path, spec: dict, info: dict) -> dict:
    text, rows = release.packet(base)
    task = decode(text, rows)
    contract = forecast.binding(task, spec["public"], spec["selection"])
    saved, item, _, _ = predict.load(model, spec["selection"])
    scales = _scales(rows)
    if (
        saved["base"] != spec["original"]
        or item["order"] != spec["order"]
        or item["public"] != spec["public"]
        or info["public"] != spec["public"]
        or contract["names"] != info["public_names"]
        or info["original_training"] != content_hash(rows)
        or item["events"] != [r["trajectory_id"] for r in rows]
        or len(rows) != spec["events"]
        or saved["scales"]
        != {k: scales[v] for k, v in contract["names"].items() if v in scales}
    ):
        raise ValueError("Unmatched task, forecast order or training scales")
    return {
        "binding": contract,
        "document": info["source_sha256"],
        "training": info["original_training"],
        "training_designs": content_hash([inputs(r) for r in rows]),
        "routes": _routes(saved, item),
        "panel": panel_id(rows),
        "interface": info["interface"],
        "assumptions": info["assumptions"],
        "scales": scales,
        "paths": saved["graph"]["paths"],
        "scientific_conclusion": saved["graph"]["scientific_conclusion"],
    }


def build(
    source: Path, public: Path, out: Path, catalog: Path = prepare.CATALOG
) -> dict:
    """Export only the fitted archive and frozen metadata, with no scoring rows."""
    cold.separate(out, [source, public, catalog])
    rule = ids.rules()
    files = ids.engine_files(rule["construction_commit"])
    runtime = ids.runtime(files)
    with _lock(out), TemporaryDirectory(dir=out) as folder:
        scratch = Path(folder)
        compiled = scratch / "tasks"
        review = positions.build(compiled, public, catalog)
        roster, verified = _registration(source, compiled / "compiled", review)
        _budget(verified, rule["primary"])
        archive = source / "run/connected/MODELS.zip"
        detached.unpack(archive, scratch / "models", roster)
        tasks = {}
        for name, spec in roster["tasks"].items():
            tasks[name] = _item(
                compiled / "register/compiled" / name,
                scratch / "models" / spec["public"],
                spec,
                review["tasks"][name],
            )
        if runtime != ids.runtime(files):
            raise ValueError("Changed method during freeze")
        destination = out / "MODELS.zip"
        if destination.is_symlink():
            raise ValueError("Linked model archive")
        if not destination.exists():
            copyfile(archive, scratch / "copy")
            (scratch / "copy").replace(destination)
        if ids.sha(destination) != verified["archive"]:
            raise ValueError("Changed model archive")
        return ids.write(
            out / "method.json",
            locks.plain(
                {
                    "protocol": ids.FORMAT,
                    "rules": rule,
                    "files": files,
                    "runtime": runtime,
                    "catalog": ids.sha(catalog),
                    "registration": review[ids.DIGEST],
                    "manifest": roster,
                    "models": verified["archive"],
                    "tasks": tasks,
                }
            ),
        )


def load(directory: Path, expected: str) -> dict:
    """Check the external pin before looking at any schedule or answer key."""
    method = ids.read(directory / "method.json", expected)
    if (
        method["protocol"] != ids.FORMAT
        or method["rules"] != ids.rules()
        or method["models"] != ids.sha(directory / "MODELS.zip")
        or method["runtime"] != ids.runtime(method["files"])
    ):
        raise ValueError("Different method, archive, evaluation code or runtime")
    return method
