"""Sealed training-only decisions, one policy and one ordinary worker per task."""

from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts.coupled_revision import protocol, trial
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.phase_c_run import evidence
from scripts.protected_rehearsal import connected, detached, policy, run

from . import ARMS, PROTOCOL

SEAL = "artifact_sha256"
SOURCE = Path("output/formal-position-20261222")
OUTPUT = Path("output/orion-controls-20261223")


def solver(arm: str):
    if arm not in ARMS:
        raise ValueError("Unknown training control")
    return import_module(f"scripts.orion_controls.{arm}")


def settings(source: Path, arm: str):
    """Verify the exact input catalog, parent snapshots and primary archive."""
    root = source / "run"
    refs, prior, cfg = connected.settings(root, source / "compiled")
    orig = root / "connected"
    parent_code = connected.identity()
    parent_pin = cold.check_plan(orig, cfg, parent_code)
    manifest = sealed_read(orig / "manifest.json")
    verified = sealed_read(orig / "verified.json")
    if (
        manifest["plan"] != parent_pin
        or verified["plan"] != parent_pin
        or verified["manifest"] != manifest[SEAL]
        or detached._digest(orig / "MODELS.zip") != verified["archive"]
        or not refs.keys() == manifest["tasks"].keys() == verified["tasks"].keys()
        or PROTOCOL["solver_calls_per_slot"] != trial.LIMIT
    ):
        raise ValueError("Training registration differs")
    for name, ref in refs.items():
        spec = manifest["tasks"][name]
        if (
            spec["public"] != ref["public"]
            or spec["original"] != prior[name]["decision"]
            or spec["events"] != ref["count"]
            or spec["order"] != prior[name]["order"]
        ):
            raise ValueError("Different fallback or parent")
    mod = solver(arm)
    code = {
        "parent": parent_code,
        "control": mod.identity() if hasattr(mod, "identity") else {},
        "files": {
            p.name: detached._digest(p)
            for p in (
                Path(__file__),
                Path(__file__).with_name("__init__.py"),
                Path(mod.__file__),
            )
        },
    }
    config = {"source": verified[SEAL], "arm": arm, "protocol": PROTOCOL}
    return refs, manifest, config, code


def _primary(source: Path, ref: dict, spec: dict, plan: str):
    root = source / "run/connected"
    folder, key = protocol.assignment(root, plan, ref)
    selected = sealed_read(root / ref["public"] / "selection.json")
    if selected[SEAL] != spec["selection"] or selected["base"] != spec["original"]:
        raise ValueError("Different frozen selection")
    primary = run.check_folder(folder, key, selected["revision"])
    result = primary["result"]
    if selected["primary"] != (result["rule"] if result else None):
        raise ValueError("Different primary rule")
    return primary, folder


def narrow(slot: dict) -> dict:
    """Store comparable work counts without duplicating full states or proposals."""
    out = {
        k: slot[k]
        for k in ("tag", "mode", "status", "stop", "violations", "calls", "audits")
        if k in slot
    }
    if type(out["audits"]) is list:
        out["audits"] = len(out["audits"])
    for key in ("integrations", "derivative_replays"):
        out[key] = slot.get(key, 0)
    if (
        any(
            type(out[k]) is not int or out[k] < 0
            for k in ("calls", "audits", "integrations", "derivative_replays")
        )
        or out["calls"] > trial.LIMIT
        or out["audits"] > 3
    ):
        raise ValueError("Out-of-budget callback or audit count")
    return out


def verify(arm: str, result: dict) -> None:
    slots = result["slots"]
    if len({s["tag"] for s in slots}) != len(slots) or any(
        narrow(s) != s for s in slots
    ):
        raise ValueError("Invalid fit receipts")
    if not result["eligible"] and slots:
        raise ValueError("Unexpected work for an ineligible task")
    if arm == "extra":
        if len(slots) > 3 * result["details"]["groups"]:
            raise ValueError("Exceeded feature pass")
    else:
        groups = ("refit", "expand", "focused", "route")
        caps = (18, 0, 2, 0) if arm == "refit" else PROTOCOL[arm]["caps"]
        counts = [sum(s["tag"].startswith(g) for s in slots) for g in groups]
        if sum(counts) != len(slots) or any(
            n > cap for n, cap in zip(counts, caps, strict=True)
        ):
            raise ValueError("Exceeded numerical allocation")
    if arm == "refit" and result["rule"] and any(policy.cost(result["rule"])):
        raise ValueError("Unexpected structural edit")


def _solve(arm, study, proof, folder, key, record, primary, original):
    if arm == "extra":
        data = solver(arm).select(
            study, proof, folder, key, primary, primary_folder=original
        )
    elif study is None:
        data = {
            "graph": None,
            "rule": None,
            "report": None,
            "eligible": False,
            "slots": [],
            "status": "unchanged",
            "reason": "unavailable_equation_adapter",
            "details": {},
        }
    else:
        data = solver(arm).select(study, proof, folder, key)
    data["slots"] = list(map(narrow, data["slots"]))
    if data["rule"] is None:
        if data["eligible"] or data["slots"]:
            raise ValueError("Missing fitted rule")
        data["graph"] = evidence.audit(proof, record)
    verify(arm, data)
    return data


def decision(
    source: Path, dest: Path, arm: str, ref: dict, name: str, manifest: dict, pin: str
):
    """Read only sealed training artifacts and commit a single deployable rule."""
    primary, original = _primary(source, ref, manifest["tasks"][name], manifest["plan"])
    folder, key = protocol.assignment(dest, pin, ref)
    record, rows, proof, study = run.case(
        source / "run", source / "compiled", name, ref
    )
    if (
        evidence.audit(proof, record) != primary["original_graph"]
        or len(rows) != ref["count"]
        or primary["public"] != ref["public"]
    ):
        raise ValueError("Training parent changed")
    with _lock(folder):
        if not (folder / "decision.json").exists():
            data = _solve(arm, study, proof, folder, key, record, primary, original)
            sealed_write(
                folder / "decision.json",
                locks.plain(
                    {
                        "key": key,
                        "public": ref["public"],
                        "receipts": run.receipts(folder),
                        "original_graph": primary["original_graph"],
                        "upstream": primary[SEAL],
                        "result": data,
                    }
                ),
            )
        saved = run.check_folder(folder, key)
        verify(arm, saved["result"])
        if saved["upstream"] != primary[SEAL] or saved["public"] != ref["public"]:
            raise ValueError("Conflicting training decision")
    result = saved["result"]
    print(
        arm,
        ref["public"][:10],
        result["reason"],
        sum(s["calls"] for s in result["slots"]),
        flush=True,
    )
    return saved[SEAL]


def fit(source: Path, dest: Path, arm: str, workers: int) -> dict:
    if not 1 <= workers <= 5:
        raise ValueError("Choose one to five local workers")
    cold.separate(dest, [source])
    with _lock(dest):
        registration = sealed_write(
            dest / "protocol.json",
            {"arm": arm, "rules": PROTOCOL, "training_only": True},
        )
        refs, manifest, config, code = settings(source, arm)
        pin = locks.pin(dest, config, code)
        jobs = {
            name: (source, dest, arm, ref, name, manifest, pin)
            for name, ref in refs.items()
        }
        decisions = execute(decision, jobs, workers)
        if (refs, manifest, config, code) != settings(source, arm):
            raise ValueError("Inputs or code changed during fitting")
        return sealed_write(
            dest / "decisions.json",
            {"plan": pin, "protocol": registration[SEAL], "tasks": decisions},
        )


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=ARMS)
    cli.add_argument("--source", type=Path, default=SOURCE)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    cli.add_argument("--workers", type=int, default=1)
    return cli


if __name__ == "__main__":
    opt = parser().parse_args()
    print(fit(opt.source, opt.output / opt.arm, opt.arm, opt.workers)[SEAL])
