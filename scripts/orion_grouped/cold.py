"""Train fresh inner complements from a sealed input-only outer assignment."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import contract
from scripts.forecast_all import reference
from scripts.graph_extrapolation import plateau, train
from scripts.graph_release import locks
from scripts.orion_feedback.data import prepare, start_evidence
from scripts.orion_nested import scratch
from scripts.orion_selection import phase

from . import design

KINDS = {"v3": "oscillator", "v4": "cycle"}
POLICY = {
    "selector": scratch.POLICY,
    "outer": "Held input groups from the supplied sealed training plan.",
    "exception": "Allow no anchors. Recheck whole, then segment evidence on each fit.",
    "fallback": "Original qualified risk only when the nested choice is unavailable.",
}


def identity() -> dict:
    """Pin numerical setup separately from the later forecast and scoring code."""
    return {
        "parent": plateau.identity(),
        "inner": scratch.identity(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in (
                Path(__file__),
                Path(__file__).with_name("__init__.py"),
                Path(design.__file__),
                Path(contract.__file__),
            )
        },
    }


def check_plan(root: Path, config: dict, code: dict) -> str:
    """Validate a plan without taking a lock or writing in the upstream tree."""
    expected = locks.plain(
        {
            "config": config,
            "code": code,
            "source": _source_identity(),
            "runtime": _runtime(),
            "training_only": True,
        }
    )
    saved = sealed_read(root / "plan.json")
    if saved["artifact_sha256"] != content_hash(expected):
        raise ValueError("Different source, runtime or fitting plan")
    return saved["artifact_sha256"]


def read(root: Path, rows: list[dict], family: str) -> dict:
    """Verify both forms of receipt, including optimizer history and re-export."""
    mode = design.evidence(rows)
    if mode == "whole":
        return scratch.read(root, rows, family)
    if mode != "segment":
        raise ValueError("No eligible fit evidence")
    m = scratch.FAMILIES[family]
    src, target, scales, raw = prepare(rows)
    data, signs = phase._oriented(raw)
    test = plateau.qualify(data)
    pin = check_plan(
        root,
        {"training": content_hash(rows), "family": m.POLICY, "segments": test},
        plateau.identity(),
    )
    record = sealed_read(root / "comparison.json")
    result = record["value"]
    turns = [max((r["turns"] for r in e), default=0) for e in test["segments"]]
    if (
        record["plan"] != pin
        or result["training"] != content_hash(rows)
        or result["turns"] != turns
    ):
        raise ValueError("Unverified plateau receipt")
    m.verify_history(root, result)
    model = m._export(
        result, "stable", src, target, scales, signs, turns, start_evidence(data)
    )
    if result["model"] != model:
        raise ValueError("Unverified plateau model")
    return {
        "receipt": record["artifact_sha256"],
        "evaluations": result["evaluations"],
        "model": model,
    }


def _job(root: Path, key: str, rows: list[dict], family: str):
    if key != content_hash(rows):
        raise ValueError("Wrong inner problem")
    mode = design.evidence(rows)
    started = perf_counter()
    path = root / key / family
    if mode == "whole":
        scratch.FAMILIES[family].comparison(rows, checkpoint=path)
    elif mode == "segment":
        plateau.solve(path, KINDS[family], rows)
    else:
        raise ValueError("No independent witness")
    item = read(path, rows, family)
    print(
        key[:10],
        family,
        mode,
        len(rows),
        item["evaluations"],
        round(perf_counter() - started, 2),
        flush=True,
    )
    return (key, family), item["receipt"]


def fit(root: Path, work: dict, workers: int) -> dict:
    """Workers receive just one complement, with two independent fit paths."""
    if workers not in (1, 2):
        raise ValueError("Use one or two workers")
    jobs = [(root, key, rows, f) for key, rows in sorted(work.items()) for f in KINDS]
    done = train.execute(_job, jobs, workers)
    return {k: {f: done[k, f] for f in KINDS} for k in work}


def scope(text: str, rows: list[dict]) -> tuple[dict, dict]:
    """Screen public eligibility separately from reliability of inner selection."""
    screen = contract.screen(text, rows)
    role = screen["contract"]
    if not role or role["family"] != "feedback":
        return {"excluded": screen.get("reason", "Other mechanism family")}, {}
    roles = reference.roles(text, rows)
    target = role["target"]
    if (
        roles["domains"].get(target) not in (None, "unrestricted", "unspecified")
        or role["drivers"][0] not in roles["permitted"][target]
    ):
        return {"excluded": "Unsupported signed response or input permission"}, {}
    try:
        mode = design.evidence(rows)
    except ValueError as exc:
        return {"excluded": str(exc)}, {}
    if not mode:
        return {"excluded": "No sustained response evidence"}, {}
    try:
        plan, work = design.design(rows)
    except ValueError as exc:
        return {"mode": mode, "fallback": str(exc)}, {}
    return {"mode": mode, "design": plan}, work


def config(parent: Path, paths: list[Path]):
    """Recreate only fitting subsets from the registered public roster."""
    source = sealed_read(parent / "plan.json")["config"]
    stamp = check_plan(parent, source, train.identity())
    plans = source["tasks"]
    if not paths or len(paths) != len(plans) or {p.name for p in paths} != plans.keys():
        raise ValueError("Expected the complete registered packet list")
    scopes, work = {}, {}
    for tag, path, job in train.cases(paths, plans):
        text, rows = train.complement(path, job)
        scopes[tag], tasks = scope(text, rows)
        for key, values in tasks.items():
            if key in work and work[key] != values:
                raise ValueError("Mismatched inner rows")
            work[key] = values
    return {"outer": stamp, "scopes": scopes, "policy": POLICY}, work


def separate(root: Path, paths: list[Path]):
    if any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in paths
    ):
        raise ValueError("Require a separate results directory")


def run(root: Path, parent: Path, paths: list[Path], workers: int):
    separate(root, [parent, *paths])
    with _lock(root):
        schema, work = config(parent, paths)
        pin = locks.pin(root, schema, identity())
        print("cold plan", pin, "numerical pairs", len(work), flush=True)
        records = fit(root / "fits", work, workers)
        if pin != check_plan(root, config(parent, paths)[0], identity()):
            raise ValueError("Study inputs changed")
        return sealed_write(root / "complete.json", {"plan": pin, "records": records})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("public", nargs="+", type=Path)
    a = parser.parse_args()
    print("complete", run(a.root, a.parent, a.public, a.workers)["artifact_sha256"])


if __name__ == "__main__":
    main()
