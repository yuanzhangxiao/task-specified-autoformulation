"""Run fresh fits on in-memory copies with the input and target labels reversed."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_choice import policy
from scripts.graph_extrapolation import train
from scripts.graph_release import locks, release

ROLES = ("targets", "inputs", "auxiliaries", "covariates")


def rename(prose, rows):
    """Use a single simultaneous, reversible substitution of declared symbols."""
    if not rows:
        raise ValueError("Missing training records")
    names = [k for role in ROLES for k in rows[0][role]]
    if (
        not names
        or len(names) != len(set(names))
        or any(not re.fullmatch("[a-zA-Z_]\\w*", k) or k == "t" for k in names)
    ):
        raise ValueError("Require distinct channel symbols")
    alias = {n: f"sym{j:05d}" for j, n in enumerate(sorted(names, reverse=True))}
    if set(alias.values()).intersection(names) or any(
        v in prose for v in alias.values()
    ):
        raise ValueError("Collision with the alternate notation")

    def swap(text, mapping):
        pattern = r"\b(?:" + "|".join(map(re.escape, mapping)) + r")\b"
        return re.sub(pattern, lambda m: mapping[m.group(0)], text)

    prompt = swap(prose, alias)
    if (
        any(v not in prompt for v in alias.values())
        or swap(prompt, {v: k for k, v in alias.items()}) != prose
    ):
        raise ValueError("Unmatched declaration or changed wording")
    result = []
    for r in rows:
        if any(set(r[k]) != set(rows[0][k]) for k in ROLES):
            raise ValueError("Role change")
        result.append(
            r | {role: {alias[k]: v for k, v in r[role].items()} for role in ROLES}
        )
    return prompt, result, alias


def public(p):
    text, rows = release.packet(p)
    rows = sorted(rows, key=lambda r: r["trajectory_id"])
    prompt, masked, alias = rename(text, rows)
    detail = {
        "original": content_hash([text, rows]),
        "copy": content_hash([prompt, masked]),
        "names": alias,
    }
    return prompt, masked, detail


def plan(root, paths):
    if (
        not paths
        or len({p.name for p in paths}) != len(paths)
        or any(
            root.resolve().is_relative_to(p.resolve())
            or p.resolve().is_relative_to(root.resolve())
            for p in paths
        )
    ):
        raise ValueError("Use distinct task names and separate results")
    tasks = {
        p.name: {**public(p)[-1], "tag": f"task-{i:03d}"}
        for i, p in enumerate(sorted(paths))
    }
    identity = {
        "study": content_hash(Path(__file__).read_text()),
        "engine": train.identity(),
    }
    return locks.pin(root, tasks, identity), tasks


def job(root, path, q):
    prompt, rows, detail = public(path)
    if q != detail | {"tag": q["tag"]}:
        raise ValueError("Different transformation")
    tag = q["tag"]
    artifact = policy.train(root / tag, prompt, rows)
    if artifact["public"] != q["copy"] or not artifact["training_only"]:
        raise ValueError("Different fitting data")
    print(tag, "complete", artifact["name"], flush=True)
    return tag, artifact["artifact_sha256"]


def check(root, tasks, stamp):
    receipt = sealed_read(root / "trained.json")
    if receipt["plan"] != stamp or set(receipt["models"]) != {
        d["tag"] for d in tasks.values()
    }:
        raise ValueError("Different experiment")
    for q in tasks.values():
        tag = q["tag"]
        item = sealed_read(root / tag / "selection/choice.json")
        if (
            item["public"] != q["copy"]
            or item["artifact_sha256"] != receipt["models"][tag]
        ):
            raise ValueError("Unmatched choice")
    return receipt


def run(root, paths, workers):
    with _lock(root):
        stamp, tasks = plan(root, paths)
        models = train.execute(job, [(root, p, tasks[p.name]) for p in paths], workers)
        if (stamp, tasks) != plan(root, paths):
            raise ValueError("Changed fitting source")
        sealed_write(root / "trained.json", {"plan": stamp, "models": models})
        return check(root, tasks, stamp)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("paths", nargs="+", type=Path)
    print(run(**vars(cli.parse_args()))["artifact_sha256"])
