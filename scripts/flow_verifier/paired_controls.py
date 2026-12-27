"""Check a second sealed control set without changing the prediction rules."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import actors, controls, features, language, process

SECOND = "07cc061cbfd3e48c1804bc6782d0f688b785f519dc16625178e92fb7b5da702d"


def permuted(test: dict) -> dict:
    """Swap hidden names and the order of sums while preserving the realization."""
    t = deepcopy(test)
    if "flows" not in t:
        # A sign reflection preserves the three absolute features.
        t["departure"] = [-x for x in t["departure"]]
        return t
    n = len(t["hidden"])
    names = {f"z{i + 1}": f"z{n - i}" for i in range(n)}
    names.update({a: f"port{i}" for i, a in enumerate(t["inputs"])})
    names.update({a: f"out{i}" for i, a in enumerate(t["targets"])})
    t["hidden"].reverse()
    for k in ("inputs", "targets"):
        t[k] = [names[a] for a in t[k]]
    t["flows"].reverse()
    for f in t["flows"]:
        f["factors"] = [names[a] for a in f["factors"]]
        f["effects"] = [a[0] + names[a[1:]] for a in reversed(f["effects"])]
    for k in ("source", "target", "actor"):
        t["claim"][k] = names.get(t["claim"][k], t["claim"][k])
    return t


def test_one(t: dict) -> dict:
    k, out = controls.predict(t)
    q, other = controls.predict(permuted(t))
    if k != q or out["status"] != other["status"]:
        raise ValueError("Unstable judgment on isomorphic inputs")
    return {"kind": k, "result": out}


def compare(source: Path, dest: Path) -> dict:
    with _lock(dest):
        pins = {
            "sources": [controls.CONTROLS, SECOND],
            "implementation": [
                ids.sha(Path(m.__file__))
                for m in (actors, process, controls, features, language)
            ]
            + [ids.sha(Path(__file__))],
        }
        stamp = ids.write(dest / "plan.json", pins)[ids.DIGEST]
        summary = {}
        for part, pin in zip(("controls", "followup"), pins["sources"], strict=True):
            path = source / part / "controls.json"
            if ids.sha(path) != pin or path.is_symlink():
                raise ValueError("Changed independent challenge")
            cases = json.loads(path.read_bytes())["cases"]
            pred = [
                locks.stage(
                    dest,
                    ids.content_hash(c["test"]),
                    stamp,
                    lambda v=c["test"]: test_one(v),
                )
                for c in cases
            ]
            summary[part] = [
                r
                | {
                    "id": c["id"],
                    "expected": c["expected"],
                    "match": r["result"]["status"] == c["expected"],
                }
                for r, c in zip(pred, cases, strict=True)
            ]
        return ids.write(dest / "matched.json", {"panels": summary, "method": stamp})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    result = compare(**vars(cli.parse_args()))
    print(result[ids.DIGEST])
    for group, data in result["panels"].items():
        print(group, len(data), [r for r in data if not r["match"]])
