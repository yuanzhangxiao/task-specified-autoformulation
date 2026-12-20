"""Fit a broad menu and an expanding menu on identical public training events."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_diagnosis import panel
from scripts.graph_extrapolation import plateau
from scripts.graph_release import locks, release
from scripts.orion_cycles import model
from scripts.orion_grouped import cold

from . import search


def identity():
    return {
        "search": search.identity(),
        "assign": panel.identity(),
        "train": content_hash(Path(__file__).read_text()),
    }


def configuration(text: str, rows: list[dict], mode: str) -> dict:
    """All events by default. Optional deletions never replace the complete fit."""
    if mode == "all":
        parts = {"full": []}
    elif mode == "singles":
        keys = sorted(e["trajectory_id"] for e in rows)
        parts = {f"single-{i}": [k] for i, k in enumerate(keys)}
    elif mode == "omissions":
        parts = panel.design(rows)
        parts.pop("full")
    else:
        raise ValueError("Unknown training assignments")
    if not parts or len({e["trajectory_id"] for e in rows}) != len(rows):
        raise ValueError("Empty design or repeated event")
    return {"mode": mode, "inputs": content_hash([text, rows]), "assign": parts}


def subset(rows, omit):
    return [e for e in rows if e["trajectory_id"] not in omit]


def prepare(root: Path, text: str, rows: list[dict], checkpoint: Path | None) -> dict:
    """Only an exact receipt from this same numerical fitting subset is reusable."""
    summary, _ = cold.scope(text, rows)
    if "excluded" in summary:
        raise ValueError(summary["excluded"])
    if checkpoint is None:
        checkpoint = root / "base"
        if summary["mode"] == "whole":
            model.comparison(rows, checkpoint=checkpoint)
        else:
            plateau.solve(checkpoint, "cycle", rows)
    initial = cold.read(checkpoint, rows, "v4")
    if "failure" in initial["model"]:
        raise ValueError("No admitted starting feedback graph")
    return sealed_write(
        root / "parent.json",
        {
            "public": content_hash([text, rows]),
            "parent": initial,
            "scope": summary["mode"],
        },
    )


def _fit(folder, rows, artifact, arm):
    base = sealed_read(folder / "parent.json")
    if base["artifact_sha256"] != artifact:
        raise ValueError("Changed starting graph")
    result = search.fit(
        folder / arm, base["public"], rows, base["parent"]["model"], arm
    )
    choice = result["choice"]
    print(
        folder.name,
        arm,
        round(choice["selected"]["audit"]["training_nmse"], 8),
        choice["selected"]["terms"],
        choice["counts"],
        flush=True,
    )
    return result["artifact_sha256"]


def execute(job, tasks, workers):
    """Do not give a worker access to scoring rows or any other fitting group."""
    if workers < 1:
        raise ValueError("Need positive worker count")
    if workers == 1:
        return {k: job(*args) for k, args in tasks.items()}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        submitted = {pool.submit(job, *args): k for k, args in tasks.items()}
        return {submitted[f]: f.result() for f in as_completed(submitted)}


def fit(
    root: Path, packet: Path, mode: str, workers: int, reuse: dict[str, Path]
) -> dict:
    cold.separate(root, [packet, *reuse.values()])
    text, rows = release.packet(packet)
    config = configuration(text, rows, mode)
    parts = config["assign"]
    if not set(reuse) <= set(parts):
        raise ValueError("Unexpected checkpoint assignments")
    with _lock(root):
        code = identity()
        key = locks.pin(root, config, code)
        requests = {
            k: (root / k, text, subset(rows, v), reuse.get(k)) for k, v in parts.items()
        }
        initial = execute(prepare, requests, workers)
        jobs = {
            (k, arm): (root / k, requests[k][2], initial[k]["artifact_sha256"], arm)
            for k in parts
            for arm in search.ARMS
        }
        finished = execute(_fit, jobs, workers)
        if code != identity():
            raise ValueError("Training sources changed")
        return sealed_write(
            root / "training.json",
            {
                "plan": key,
                "training_only": True,
                "results": {
                    k: {
                        "parent": initial[k]["artifact_sha256"],
                        **{arm: finished[k, arm] for arm in search.ARMS},
                    }
                    for k in parts
                },
            },
        )


def locked(root: Path, text: str, rows: list[dict]) -> tuple[dict, dict, dict]:
    """Verify complete assignments and every fitted coefficient before evaluation."""
    config = configuration(
        text, rows, sealed_read(root / "plan.json")["config"]["mode"]
    )
    pin = cold.check_plan(root, config, identity())
    receipt = sealed_read(root / "training.json")
    if pin != receipt["plan"] or set(receipt["results"]) != set(config["assign"]):
        raise ValueError("Changed family training receipt")
    models = {}
    for name, omit in config["assign"].items():
        rows_i = subset(rows, omit)
        a = sealed_read(root / name / "parent.json")
        answers = receipt["results"][name]
        if answers["parent"] != a["artifact_sha256"] or a["public"] != content_hash(
            [text, rows_i]
        ):
            raise ValueError("Wrong starting graph or observations")
        parent = a["parent"]["model"]
        search.optimize.basis(rows_i, parent)
        point = [parent["parameters"][k] for k in search.edits.base.NAMES]
        selected = {"parent": search.export(parent, point, [])}
        for arm in search.ARMS:
            result = search.result(root / name / arm, a["public"], parent, arm)
            if answers[arm] != result["artifact_sha256"]:
                raise ValueError("Unconfirmed equation")
            selected[arm] = result["model"]
        models[name] = selected
    return receipt, config, models


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--mode", choices=("all", "omissions", "singles"), default="all")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--reuse",
        type=Path,
        help="Optional JSON map of assignment to prior fit directory",
    )
    a = p.parse_args()
    reuse = release.read_json(a.reuse) if a.reuse else {}
    if not isinstance(reuse, dict) or not all(
        isinstance(v, str) for v in reuse.values()
    ):
        raise ValueError("Invalid checkpoint map")
    out = fit(
        a.root, a.packet, a.mode, a.workers, {k: Path(v) for k, v in reuse.items()}
    )
    print(out["artifact_sha256"])


if __name__ == "__main__":
    main()
