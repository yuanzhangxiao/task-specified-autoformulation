"""Post-study check of graph choices under input relabeling and unit changes.

Only the public schedules and A measurements are available. No new B forecast
is formed. Compare the nominated terms and finite shortlists with their
original training scores after undoing the change of coordinates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import construct, locks
from scripts.ordered_assessment import storage

from . import construction, study, task


def transform(packet: dict, *, rotate: bool):
    """Use binary unit changes, then optionally rotate every input and its query."""
    a = np.asarray(packet["a"]["x"])
    count = a.shape[1]
    indices = np.roll(np.arange(count), 1 if rotate else 0)
    units = 2.0 ** (1 + np.arange(count))

    def convert(x):
        return (np.asarray(x) * units[None, :, None])[:, indices, :].tolist()

    return {
        "time": (np.asarray(packet["time"]) * 8).tolist(),
        "query": int(np.flatnonzero(indices == packet["query"])[0]),
        "sd": packet["sd"] * 4,
        "a": {"x": convert(a), "y": (np.asarray(packet["a"]["y"]) * 4).tolist()},
        "b": {"x": convert(packet["b"]["x"])},
    }, {f"x{i}": f"x{old}" for i, old in enumerate(indices)}


def _canonical(terms, names):
    """Express terms in the original input order without using their display names."""
    return tuple(
        sorted(
            (shape, tuple(sorted(names[v] for v in sources)), rate)
            for shape, sources, rate in terms
        )
    )


def compare(packet: dict, issued: dict, cfg: dict, *, rotate: bool) -> dict:
    """Compare unordered supports and their unnormalized evidence scores."""
    original = task.prepare(packet, cfg)
    if original.rule != issued["background"]:
        raise ValueError("Expected the same unconstrained background")
    modified, names = transform(packet, rotate=rotate)
    t = task.prepare(modified, cfg)
    if names[t.source] != original.source:
        raise ValueError("Unmatched input of interest")
    terms = task.library(t, True)
    x = task.features(t, terms, train=True)
    picks, _ = task.nominate(t, terms, x, cfg["width"])
    chosen = [terms[i] for i in picks]
    fits, cost = construction._search(
        t, chosen, x[:, picks], cfg, construct.compile_evidence(t.rule, t.rows)
    )
    if cost["search"] not in {"exhausted", "certified"} or cost["frontier"] is not None:
        raise ValueError("Unfinished training search")
    identity = {k: k for k in names}
    reference = issued["work"]["graph"]["menu"]
    new = [term.key() for term in chosen]
    old_scores = {}
    for m in issued["menus"]["graph"]:
        details = m["detail"]
        key = (m["label"], _canonical(details["terms"], identity))
        old_scores[key] = details["log_fit"] - details["log_penalty"]
    new_scores = {
        (h, _canonical([new[j] for j in option.picks], names)): option.score
        for h, options in fits.items()
        for option in options
    }
    if len(old_scores) != len(issued["menus"]["graph"]) or len(new_scores) != sum(
        map(len, fits.values())
    ):
        raise ValueError("Duplicate canonical support")
    shared = old_scores.keys() & new_scores.keys()
    if not old_scores or not new_scores:
        raise ValueError("Expected evaluable shortlists")
    return {
        "menu": _canonical(reference, identity) == _canonical(new, names),
        "same_candidates": old_scores.keys() == new_scores.keys(),
        "same_leader": max(old_scores, key=old_scores.get)
        == max(new_scores, key=new_scores.get),
        "before": len(old_scores),
        "after": len(new_scores),
        "common": len(shared),
        "max_score_delta": max(
            (abs(old_scores[k] - new_scores[k]) for k in shared), default=None
        ),
        "best_delta": abs(max(old_scores.values()) - max(new_scores.values())),
    }


def _case(args):
    key, public, issued, cfg, base, parent = args

    def compute():
        return {
            kind: compare(public, issued, cfg, rotate=kind == "rotate")
            for kind in ("units", "rotate")
        }

    return key, locks.stage(base, key, content_hash([parent, key]), compute)


def summarize(rows: list[dict]) -> dict:
    """Count systems with matching menus, support sets or first choices."""
    result = {
        k: sum(r[k] for r in rows)
        for k in ["menu", "same_candidates", "same_leader", "before", "after", "common"]
    }
    result["max_score_delta"] = max(
        (r["max_score_delta"] for r in rows if r["common"]), default=None
    )
    result["max_best_delta"] = max(r["best_delta"] for r in rows)
    return result


def run(folder: Path, root: Path, issued: str, workers: int = 1) -> dict:
    """Require the locked bank and code. Bind the audit separately from scoring."""
    cfg = task.settings()
    _, index = study.public(folder, study.BLIND)
    bank = storage.read(root / "bank.json", issued)
    ids.exact(bank["rows"], set(index))
    if ids.sha(root / "plan.json") != bank["plan_file"]:
        raise ValueError("Changed plan")
    dst = root / "portability"
    with _lock(dst):
        if study.bind(dst, study.BLIND, cfg) != bank["plan"]:
            raise ValueError("Expected original bank identity")
        parent = ids.write(
            dst / "check.json", {"bank": issued, "script": ids.sha(Path(__file__))}
        )[ids.DIGEST]
        jobs = []
        for key, digest in sorted(index.items()):
            public = storage.read(folder / "public" / (key + ".json"), digest)
            old = storage.read(
                root / "issued" / (key + ".json"), bank["rows"][key]["file"]
            )
            if old["plan"] != content_hash([bank["plan"], key, digest]):
                raise ValueError("Crossed public packet")
            jobs.append((key, public, old["value"], cfg, dst / "cases", parent))
        rows = dict(storage.parallel(_case, jobs, workers))
        summary = {
            k: summarize([r[k] for r in rows.values()]) for k in ("units", "rotate")
        }
        payload = {
            "check": parent,
            "count": len(rows),
            "summary": summary,
            "systems": rows,
        }
        digest = storage.export(dst / "summary.json", payload)
    return {"sha256": digest, "systems": len(rows), **summary}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "root"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--issued", required=True)
    p.add_argument("--workers", type=int, default=1)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
