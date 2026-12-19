"""Replay two synthetic specifications on identical training observations.

This control never changes a benchmark prompt or the original decisions.
Within each synthetic design, only one prompt clause differs between fits.
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.cross_response import order_control
from scripts.graph_release import locks

from . import controls, fit, issue

DESIGNS = ("same", "separate_u", "separate_v")
CLAUSE = " u cannot affect y."


def _pair(design: str) -> tuple[dict[str, str], list]:
    config = controls._panel()[design]
    text, rows = controls.generate(**config)
    if text.count(CLAUSE) != 1:
        raise ValueError("Expected one prohibition in the synthetic prompt")
    if config["tied"] and controls.generate(**(config | {"world": "v"})) != (
        text,
        rows,
    ):
        raise ValueError("Tied observations changed with the hypothesis")
    return {"specified": text, "omitted": text.replace(CLAUSE, "")}, rows


def schedules() -> list:
    """Use new slopes within the ranges seen in both training designs."""
    return [controls.design(a, b) for a, b in product((-0.5, 0.5), repeat=2)]


def _loss(events: list, deliveries: list, world: str, arm: str) -> dict:
    """Score known conditional means, without adding a second noise realization."""
    same, opposite = [], []
    for e, row in zip(events, deliveries, strict=True):
        if content_hash(e) != row["design"]:
            raise ValueError("Different synthetic request")
        technique = row["method"] if arm == "issued" else arm
        curve = row["attempts"][technique]["predicted"]["y"]
        stats = controls.bound(e, 1.0, curve)
        values = same if e["inputs"]["u"] == e["inputs"]["v"] else opposite
        values.append(stats["mse_" + world])
    return {
        "equal": fmean(same),
        "opposite": fmean(opposite),
        "all": fmean(same + opposite),
    }


def review(root: Path, plan: str, pairs: dict, events: list) -> dict:
    """Load the entire committed roster before calculating any comparison."""
    lock = sealed_read(root / "locked.json")
    keys = {f"{design}/{arm}" for design, (tags, _) in pairs.items() for arm in tags}
    if (
        plan != lock["plan"]
        or lock["requests"] != content_hash(events)
        or set(lock["predictions"]) != keys
    ):
        raise ValueError("Incomplete comparison")
    result = {}
    for key in sorted(keys):
        d = sealed_read(root / key / "issued.json")
        if d["artifact_sha256"] != lock["predictions"][key]:
            raise ValueError("Changed synthetic forecast")
        result[key] = d
    observations = {}
    for name, (tags, rows) in pairs.items():
        cfg = controls._panel()[name]
        for label, text in tags.items():
            key = f"{name}/{label}"
            d = result[key]
            decisions = d["scientific_review"]["statements"]
            observations[key] = {
                "text": text,
                "data": content_hash(rows),
                "action": d["original_action"],
                "scope": decisions.get("joint", {}).get("status"),
                "methods": [x["method"] for x in d["forecasts"]],
                "scores": {
                    world: {
                        arm: _loss(events, d["forecasts"], world, arm)
                        for arm in ("issued", "response_reference")
                    }
                    for world in (("u", "v") if cfg["tied"] else (cfg["world"],))
                },
            }
    return sealed_write(
        root / "results.json",
        {"lock": lock["artifact_sha256"], "results": observations},
    )


def run(root: Path) -> dict:
    """Store both independent specifications and their reports before scoring."""
    with _lock(root):
        pairs = {name: _pair(name) for name in DESIGNS}
        events = schedules()
        plan = locks.pin(
            root,
            {"inputs": content_hash(pairs), "requests": content_hash(events)},
            {
                "method": issue.identity(),
                "control": content_hash(
                    [Path(__file__).read_text(), Path(controls.__file__).read_text()]
                ),
            },
        )
        records = {}
        for name, (tags, rows) in pairs.items():
            for arm, prompt in tags.items():
                key = f"{name}/{arm}"
                path = root / key
                path.mkdir(parents=True, exist_ok=True)
                order_control._write(path / "public", prompt, rows)
                choice = fit.one(path / "study", path / "public")
                context = issue.context(
                    path / "study/numerical",
                    path / "study/base",
                    choice["artifact_sha256"],
                )
                result = issue.predict(context, events)
                if result["scientific_review"] != choice["scientific_review"]:
                    raise ValueError("Prediction changed the interpretation")
                records[key] = sealed_write(path / "issued.json", result)[
                    "artifact_sha256"
                ]
        sealed_write(
            root / "locked.json",
            {"plan": plan, "predictions": records, "requests": content_hash(events)},
        )
        return review(root, plan, pairs, events)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    print(json.dumps(run(cli.parse_args().root), indent=2))
