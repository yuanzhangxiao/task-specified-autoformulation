"""Replay sealed operations after renaming and changing the measurement units."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import nominate, resume, run


def transform(item: dict, reply: dict) -> dict:
    """Change measurement units for time, target, and every driver consistently."""
    box = item["box"]
    case = box["case"]
    target = case["target"]
    names = {
        key: (f"measurement_{i}", 2 ** (i + 1), -3.0 * (i + 1))
        for i, key in enumerate(box["slots"])
    }
    stats = {
        names[k][0]: {
            "center": names[k][1] * slot["center"] + names[k][2],
            "scale": names[k][1] * slot["scale"],
        }
        for k, slot in box["slots"].items()
    }
    observations = []
    for r in case["rows"]:
        observations.append(
            {
                "time": (np.array(r["time"]) * 2).tolist(),
                "inputs": {
                    name: (np.array(r["inputs"][k]) * gain + origin).tolist()
                    for k, (name, gain, origin) in names.items()
                },
                "targets": {
                    "output": (8 * np.array(r["targets"][target]) - 2).tolist()
                },
            }
        )
    return {
        "target": "output",
        "decay": box["decay"] / 2,
        "operations": dict(
            zip(("first", "second", "third"), reply["forms"], strict=True)
        ),
        "coordinates": stats,
        "pair": [names[k][0] for k in item["evidence"]["argument_order"]],
        "train": observations,
    }


def compare(value: dict, source: dict, j: str) -> dict:
    rows = source["assignment"]
    menu = rows["draws"][j]["lm_shape"]
    d = []
    missing = 0
    change = 0
    for i, q in enumerate(value.values()):
        assigned = [menu[i], menu[i + 3]]
        if any(m["proposal"] != q["operation"] for m in assigned):
            raise ValueError("Unmatched operation")
        expected = [m["template"] for m in assigned if m["template"]]
        observed = q["ranking"][0]["choices"]
        if not expected:
            missing += 1
        if expected != [x["argument"] for x in observed]:
            change += 1
            continue
        s = {
            k["template"]: k["score"]
            for k in rows["rankings"][q["operation"]]["ranking"]
        }
        d.extend(
            abs(v["score"] - s[v["argument"]])
            for v in observed
            if v["score"] is not None
        )
    return {"missing": missing, "changed": change, "max_delta": max(d, default=0.0)}


def _job(task: tuple) -> tuple[str, dict]:
    root, pin, k, source, r = task

    def compute():
        return {
            j: compare(
                nominate.nominate(nominate.Request.model_validate(transform(r, reply))),
                source,
                j,
            )
            for j, reply in r["draws"].items()
            if reply["forms"]
        }

    return k, locks.stage(root, k, content_hash([pin, k]), compute)


def check(root: Path, workers: int) -> dict:
    _, records = resume.records(root / "prompts")
    rank, frozen = run.execute(root, stage="rank")
    dest = root / "unit-check"
    with _lock(dest):
        pin = locks.pin(
            dest,
            {"prior": rank["artifact_sha256"]},
            {
                "code": content_hash(
                    [Path(__file__).read_text(), Path(nominate.__file__).read_text()]
                )
            },
        )
        tasks = [(dest, pin, k, frozen[k], r) for k, r in records.items()]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            done = dict(pool.map(_job, tasks))
        checks = [v for q in done.values() for v in q.values()]
        summary = {
            "requests": len(checks),
            "operations": 3 * len(checks),
            "rejected": sum(q["missing"] for q in checks),
            "changed": sum(q["changed"] for q in checks),
            "max_delta": max(q["max_delta"] for q in checks),
        }
        return sealed_write(
            dest / "scores.json", {"plan": pin, "summary": summary, "cases": done}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(json.dumps(check(args.root, args.workers)["summary"], indent=2))
