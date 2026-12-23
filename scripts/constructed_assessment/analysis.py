"""Count all locked decisions and quantify information limits after scoring."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment import storage

from . import audit, compression, information, statistics, task


def _replay(args):
    key, packet, issued, cfg, folder, parent = args
    row = locks.stage(
        folder,
        key,
        content_hash([parent, key]),
        lambda: compression.audit(packet, issued, cfg),
    )
    return key, row


def cost(issued: dict, name: str) -> dict:
    """Count both the searched and the actually retained graphs."""
    notes = [i["work"][name] for i in issued.values()]
    menus = [i["menus"][name] for i in issued.values()]
    entries = [m["detail"] for one in menus for m in one]
    top = [max(one, key=lambda r: r["logweight"])["detail"] for one in menus if one]

    def count(f):
        return dict(Counter(map(f, top)))

    return {
        "search_status": dict(Counter(r.get("search", "failed") for r in notes)),
        "work": dict(sum((Counter(r.get("work", {})) for r in notes), Counter())),
        "fits": dict(sum((Counter(r.get("fit_counts", {})) for r in notes), Counter())),
        "available": dict(sum((Counter(r.get("valid", {})) for r in notes), Counter())),
        "kept": len(entries),
        "empty": sum(not a for a in menus),
        "full": sum(len({m["label"] for m in one}) == 3 for one in menus),
        "top_terms": count(lambda d: len(d["terms"])),
        "top_states": count(lambda d: d["modes"]),
        "top_cost": count(lambda d: d["cost"]),
        "top_nonlinear": sum(
            any(
                t[0] in {"saturation", "sine", "tanh", "product", "square"}
                for t in a["terms"]
            )
            for a in top
        ),
        "max_terms": max((len(d["terms"]) for d in entries), default=0),
    }


def calibration(rows, name: str, threshold: float) -> dict:
    """Report genuine denominators even where probabilities are suppressed."""
    issued = 0
    high = 0
    errors = Counter()
    conflicts = 0
    for r in rows:
        v = r["submission"][name]
        if v["prob"] is None:
            continue
        issued += 1
        if max(v["prob"]) < threshold:
            continue
        high += 1
        pick = "NCH"[int(np.argmax(v["prob"]))]
        if pick not in v["keep"]:
            conflicts += 1
        if r["label"] != pick:
            errors[r["label"] + "_" + pick] += 1
    return {
        "issued": issued,
        "high": high,
        "outside": conflicts,
        "wrong": sum(errors.values()),
        "confusions": dict(errors),
    }


def by_design(rows, info, cfg: dict) -> dict:
    grouped = {}
    for tag in ("stratum", "family", "support", "label"):
        grouped[tag] = {}
        for v in sorted({r[tag] for r in rows}):
            cases = [r for r in rows if r[tag] == v]
            methods = statistics.compare(cases, cfg)["methods"]
            grouped[tag][v] = {
                "units": {k: p["units"] for k, p in methods.items()},
                "matrix": methods[cfg["primary"]]["matrix"],
                "probabilities": calibration(
                    cases, cfg["primary"], cfg["probability_cut"]
                ),
                "limits": information.limits(cases, info, cfg["primary"]),
            }
    return grouped


def summarize(data: audit.Evidence, info: dict, shadow: dict, cfg: dict) -> dict:
    rows = data.rows
    results = statistics.compare(rows, cfg)
    audit.reconcile(results, rows, data.scores)
    primary = cfg["primary"]
    probs = {
        n: statistics.diagnostic(rows, n, cfg["probability_cut"])
        for n in rows[0]["probabilities"]
    }
    mistakes = calibration(rows, primary, cfg["probability_cut"])
    checks = by_design(rows, info, cfg)
    top = [
        r
        for r in rows
        if r["support"] == "standalone" and info[r["id"]]["memory_coordinates"]
    ]
    caps = compression.summary([shadow[r["id"]] for r in top])
    return results | {
        "groups": checks,
        "limits": information.limits(rows, info, primary),
        "probabilities": probs,
        "calibration": mistakes,
        "construction": {name: cost(data.issued, name) for name in ("graph", "linear")},
        "compression": compression.summary(list(shadow.values())),
        "compression_standalone_memory_design": caps,
        "paired": data.scores["methods"][primary]["indistinguishable"],
        "numerical_failures": sum(
            "numerical_failure" in v["reason"]
            for r in rows
            for v in r["submission"].values()
        ),
        "assignment_counts": dict(
            Counter(i["assignments"] for i in data.issued.values())
        ),
        "supplement": {"information": info, "compression": shadow},
    }


def run(folder: Path, root: Path, workers: int = 1) -> dict:
    cfg = task.settings()
    data = audit.load(root, folder)
    info = information.oracle(data, cfg["alpha"])
    dst = root / "analysis"
    with _lock(dst):
        # Keep evaluator-only checks apart from the original deployment seals.
        parent = ids.write(
            dst / "replay.json",
            {
                "receipts": audit.PIN,
                "settings": task.DIGEST,
                "support_check": ids.sha(Path(compression.__file__)),
            },
        )[ids.DIGEST]
        jobs = [
            (key, data.packets[key], rec, cfg, dst / "shortlist", parent)
            for key, rec in sorted(data.issued.items())
        ]
        costs = dict(storage.parallel(_replay, jobs, workers))
        summary = summarize(data, info, costs, cfg)
        sha = storage.export(dst / "summary.json", locks.plain(summary))
    return {
        "analysis": sha,
        "independent_comparisons": len(data.scores["comparisons"]),
        "contrasts": summary["primary_contrasts"],
        "calibration": summary["calibration"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
