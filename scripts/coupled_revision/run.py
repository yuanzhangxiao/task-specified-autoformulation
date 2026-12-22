"""Run a resumable three-way comparison on sealed automatic training parents."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import (
    orion_coupled_fit,
)
from scripts import (
    prompt_20b_transport as api,
)
from scripts import (
    prompt_20b_worker as worker,
)
from scripts.curve_families import grammar
from scripts.graph_release import locks
from scripts.interaction_evidence import stage
from scripts.open_expansion import formula
from scripts.phase_c_run import evidence
from scripts.shape_arguments import export, operations, policies, screen
from scripts.shape_screen import assemble

from . import protocol, review, trial

MODULES = (
    "__init__",
    "inherited",
    "system",
    "operators",
    "numeric",
    "influence",
    "placement",
    "rank",
    "review",
    "suggest",
    "trial",
    "protocol",
    "run",
)
PHASES = ("prepare", "controls", "hybrid")


def identity():
    """Bind decision code, parent implementation, restricted grammar and provider."""
    return {
        "provenance": stage.identity(),
        "mechanisms": evidence.identity(),
        "implementation": {
            name: content_hash(Path(__file__).with_name(f"{name}.py").read_text())
            for name in MODULES
        },
        "sources": {
            m.__name__: content_hash(Path(m.__file__).read_text())
            for m in (
                orion_coupled_fit,
                api,
                worker,
                grammar,
                operations,
                policies,
                export,
                screen,
                formula,
            )
        },
        "worker": {k: api._sha(v) for k, v in api.SOURCES.items()},
    }


def plan(root, src):
    parents = assemble.index(src)
    refs = parents["tasks"]
    if len(refs) > worker.MAX_CALLS or len({r["public"] for r in refs.values()}) != len(
        refs
    ):
        raise ValueError("Require distinct packets within a single transport batch")
    config = {
        "parents": parents["artifact_sha256"],
        "slots": list(trial.SLOTS),
        "cap": trial.LIMIT,
        "selection": "pooled_sd_trajectory_mean_protected",
        "policy": content_hash(
            Path("docs/PHASE_C_COUPLED_REVISION_PLAN.md").read_text()
        ),
    }
    code = identity()
    key = locks.pin(root, config, code)
    return refs, key, code


def load(root, stage_name, pin, refs):
    manifest = sealed_read(root / f"{stage_name}.json")
    if manifest["plan"] != pin or set(manifest["tasks"]) != set(refs):
        raise ValueError("Run phase mismatch")
    return manifest


def _job(args):
    action, root, src, public, pin, name, ref, ready, response = args
    record, rows, expected = assemble.load(src, public, name, ref)
    if len(rows) != ref["count"]:
        raise ValueError("Incomplete event roster")
    folder, key = protocol.assignment(root, pin, ref)
    study = review.Study.make(record, rows, expected)
    with _lock(folder):
        if action == "prepare":
            text, _ = assemble.read_public(public / name, ref["public"])
            result = protocol.prepare(study, text, folder, key)
        else:
            result = protocol.finish(
                study, folder, key, ready, hybrid=action == "hybrid", response=response
            )
    print(action, name, len(rows), flush=True)
    return name, result


def _stage(root, pin, tasks):
    index = {}
    requests = {}
    for n, (name, task) in enumerate(sorted(tasks.items())):
        if task["packet"]:
            key = f"e{n:02d}"
            index[key] = {"name": name, "label": key, "ready": task["ready"]}
            requests[key] = task["packet"]
    if not requests:
        return None
    return stage.pin_batch(root, pin, index, requests)["artifact_sha256"]


def answers(root, code, prepared):
    if prepared["batch"] is None:
        if any(t["packet"] for t in prepared["tasks"].values()):
            raise ValueError("Missing request batch")
        return {}, {}
    roster = stage.read(root, code)
    if roster["artifact_sha256"] != prepared["batch"]:
        raise ValueError("Changed generation batch")
    parsed, records = api._collect(root / "20b")
    supplied = {}
    receipts = {}
    for label, ref in roster["tasks"].items():
        name = ref["name"]
        if records[label]["status"] == "pending":
            raise ValueError("Awaiting receipt for " + label)
        if ref["ready"] != prepared["tasks"][name]["ready"]:
            raise ValueError("Changed request origin")
        path = root / "20b" / "generate-responses" / (label + ".json")
        receipts[name] = records[label] | {"label": label, "receipt": api._sha(path)}
        if label in parsed:
            supplied[name] = [parsed[label][k] for k in grammar.SLOTS]
    return supplied, receipts


def run(root: Path, src: Path, public: Path, action: str, workers: int):
    if action not in PHASES or workers < 1:
        raise ValueError("Bad phase or worker count")
    with _lock(root):
        refs, pin, code = plan(root, src)
        tasks = {}
        submissions = {}
        receipts = {}
        if action != "prepare":
            prepared = load(root, "prepare", pin, refs)
            tasks = prepared["tasks"]
            if action == "hybrid":
                load(root, "controls", pin, refs)
                submissions, receipts = answers(root, code, prepared)
        jobs = [
            (
                action,
                root,
                src,
                public,
                pin,
                k,
                v,
                tasks.get(k, {}).get("ready"),
                submissions.get(k),
            )
            for k, v in refs.items()
        ]
        if workers == 1:
            output = dict(map(_job, jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                output = dict(pool.map(_job, jobs))
        if code != identity():
            raise ValueError("Changed study implementation")
        data = {"plan": pin, "tasks": output}
        if action == "prepare":
            data["batch"] = _stage(root, pin, output)
        if action == "hybrid":
            data["receipts"] = receipts
        stored = sealed_write(root / f"{action}.json", data)
        return {
            "phase": action,
            "manifest": stored["artifact_sha256"],
            "tasks": len(output),
            "events": sum(x["count"] for x in refs.values()),
            "requests": sum(
                bool(t["packet"])
                for t in (output if action == "prepare" else tasks).values()
            ),
        }


def options(description):
    cli = argparse.ArgumentParser(description=description)
    for name in ("root", "source", "public"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    return cli


if __name__ == "__main__":
    cli = options(__doc__)
    cli.add_argument("action", choices=PHASES)
    a = cli.parse_args()
    print(json.dumps(run(a.root, a.source, a.public, a.action, a.workers), indent=2))
