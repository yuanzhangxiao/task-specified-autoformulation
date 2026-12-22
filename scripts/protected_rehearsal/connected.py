"""Build, revise, export and verify one training-only policy without comparison runs."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import protocol
from scripts.curve_families import parents
from scripts.forecast_all import score
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.phase_c_run import evidence, portable
from scripts.shape_screen import assemble

from . import (
    audit,
    deliver,
    detached,
    joint,
    joint_export,
    predict,
    run,
    search,
    shapes,
)


def identity() -> dict:
    return {
        "driver": detached._digest(Path(__file__)),
        "selection": content_hash(joint.identity()),
        "delivery": content_hash(joint_export.identity()),
    }


def settings(root: Path, public: Path) -> tuple[dict, dict, dict]:
    """Verify the construction checkpoint even when bypassing completed work."""
    refs, config = run.settings(root)
    prior = parents.manifest(root / "construction/portable")
    archive = prior["artifact_sha256"]
    plan = cold.check_plan(root / "source", {"archive": archive}, assemble.identity())
    if (
        plan != assemble.index(root / "source")["plan"]
        or refs.keys() != prior["tasks"].keys()
        or refs.keys() != {q.name for q in public.iterdir() if q.is_dir()}
    ):
        raise ValueError("Changed public or constructed task roster")
    return refs, prior["tasks"], {"inputs": config["inputs"], "archive": archive}


def select(study: shapes.Study, proof: dict, folder: Path, key: str) -> dict:
    """Fit the equation candidates once, then call only the joint response solver."""
    try:
        grid = study.grid()
        job = search.Search(study, folder, key, grid)
        base = job.save("starting-model", None, lambda: search.origin(study, grid))
    except ArithmeticError as exc:
        return {"result": None, "reason": str(exc)}
    stages, slots, refs, profiles = search.equations(job, base)
    prefix = joint.prefix(
        locks.plain(
            {
                "grid": grid,
                "stages": stages,
                "anchors": [v["id"] for v in refs],
                "profiles": profiles,
                "slots": slots,
                "receipts": run.receipts(folder),
            }
        )
    )
    result = joint.apply(job, proof, prefix, folder)
    return {"prefix": prefix, "result": result}


def _decision(root, public, dest, name, ref, pin):
    record, rows, proof, study = run.case(root, public, name, ref)
    folder, key = protocol.assignment(dest, pin, ref)
    original = evidence.audit(proof, record)
    with _lock(folder):
        if (folder / "decision.json").exists():
            value = run.check_folder(folder, key)
        else:
            data = (
                select(study, proof, folder, key)
                if study is not None
                else {"result": None, "reason": "unavailable_equation_adapter"}
            )
            value = sealed_write(
                folder / "decision.json",
                locks.plain(
                    {
                        "key": key,
                        "public": ref["public"],
                        "original_graph": original,
                        "receipts": run.receipts(folder),
                        **data,
                    }
                ),
            )
    if value["original_graph"] != original or value["public"] != ref["public"]:
        raise ValueError("Changed original graph or packet")
    return value, rows


def _bundle(root, public, dest, name, ref, prior, pin):
    value, rows = _decision(root, public, dest, name, ref, pin)
    tag = ref["public"]
    if prior["public"] != tag or prior["forecasts"] != len(rows):
        raise ValueError("Changed parent population")
    result = value["result"]
    directory = dest / tag
    with _lock(directory):
        item = portable._materialize(
            root / "construction/portable" / tag, directory / "base", prior["decision"]
        )
        if (
            item["public"] != tag
            or item["reviews"][item["order"][0]] != value["original_graph"]
            or item["events"] != [row["trajectory_id"] for row in rows]
        ):
            raise ValueError("Wrong graph or event order for recommendation")
        payload = {
            "format": predict.FORMAT,
            "implementation": predict.implementation(),
            "revision": value["artifact_sha256"],
            "base": item["artifact_sha256"],
            "primary": result["rule"] if result else None,
            "graph": result["graph"] if result else value["original_graph"],
            "scales": score._scales(rows),
        }
        item_sha = sealed_write(directory / "selection.json", payload)[
            "artifact_sha256"
        ]
    state = result["recovery"]["outcome"] if result else "unchanged"
    print("committed", name, state, flush=True)
    return {
        "public": tag,
        "selection": item_sha,
        "events": len(rows),
        "order": item["order"],
        "original": item["artifact_sha256"],
    }


def _check(dest, pin, spec, ref, rows, original, forecasts):
    """Match each issued schedule to the committed model and recheck event errors."""
    folder, key = protocol.assignment(dest, pin, ref)
    saved = sealed_read(dest / "unpacked" / ref["public"] / "selection.json")
    if spec["selection"] != saved["artifact_sha256"]:
        raise ValueError("Different archived model")
    decision = run.check_folder(folder, key, saved["revision"])
    result = decision["result"]
    scales = saved["scales"]
    if result:
        baseline = result["report"]
        status = {
            "outcome": result["recovery"]["outcome"],
            "effort": result["effort"],
            "features": shapes.counts(baseline),
        }
    else:
        baseline = audit._score(rows, original, scales)
        status = {"outcome": "unchanged", "reason": decision["reason"]}
    return joint_export.verify(rows, forecasts, baseline, scales) | status


def _forecast(root, dest, public, pin, refs, manifest, workers):
    """Replay the extracted bundle. Give workers only schedules and initial values."""
    archive = deliver.archive(dest, manifest)
    copy = dest / "unpacked"
    detached.unpack(archive, copy, manifest)
    jobs = {}
    for name, spec in manifest["tasks"].items():
        tag = spec["public"]
        _, rows = assemble.read_public(public / name, tag)
        jobs[name] = (
            copy / tag,
            spec["selection"],
            [inputs(row) for row in rows],
            dest / "issued" / tag,
            pin,
        )
    issued = execute(joint_export._issue, jobs, workers)
    checked = {}
    for name, ref in refs.items():
        _, rows, original = assemble.load(root / "source", public, name, ref)
        spec = manifest["tasks"][name]
        checked[name] = _check(dest, pin, spec, ref, rows, original, issued[name])
    return {
        "plan": pin,
        "manifest": manifest["artifact_sha256"],
        "archive": detached._digest(archive),
        "models": len(checked),
        "events": sum(q["events"] for q in checked.values()),
        "mean": fmean(q["mean"] for q in checked.values()),
        "tasks": checked,
    }


def rehearse(root: Path, public: Path, workers: int = 1) -> dict:
    """Run from bare public packets. Missing stages resume from sealed receipts."""
    if workers < 1:
        raise ValueError("Need a positive worker count")
    dest = root / "connected"
    cold.separate(dest, [public])
    with _lock(dest):
        code = identity()
        if not (root / "source/parents.json").is_file():
            run.construct(root, public, workers)
        refs, originals, cfg = settings(root, public)
        pin = locks.pin(dest, cfg, code)
        jobs = {
            n: (root, public, dest, n, ref, originals[n], pin)
            for n, ref in refs.items()
        }
        entries = execute(_bundle, jobs, workers)
        manifest = sealed_write(dest / "manifest.json", {"plan": pin, "tasks": entries})
        result = _forecast(root, dest, public, pin, refs, manifest, workers)
        if code != identity() or (refs, originals, cfg) != settings(root, public):
            raise ValueError("Changed code or training roster")
        return sealed_write(dest / "verified.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--public", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    summary = rehearse(args.root, args.public, args.workers)
    print({k: summary[k] for k in ("models", "events", "mean", "archive")})
