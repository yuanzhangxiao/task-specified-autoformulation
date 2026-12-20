"""Post-lock loss, mechanism availability and forecast-disagreement diagnostics."""

from __future__ import annotations

from collections import Counter
from math import isclose, sqrt
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.stats import rankdata

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import evaluate
from scripts.automatic_graphs.evaluate import aggregate
from scripts.cross_response import parents
from scripts.forecast_all import score
from scripts.graph_release import locks, release
from scripts.shape_response import landmarks

from . import freeze, panel

SECONDARY = ("response_reference", "midpoint", "support_blend")
NEEDED = ("primary", "prior", *SECONDARY)


def event(row, record, decision, driver=None):
    trials = record["attempts"]
    choices = {"prior": record["previous"], "primary": record["method"]}
    scores = {}
    for label in NEEDED:
        option = choices.get(label, label)
        item = trials.get(option, {"status": "failed", "reason": "no_reference"})
        metrics = score.error(row, item, decision["scales"])
        if item["status"] == "forecast" and driver and label in {"primary", "prior"}:
            metrics["peaks"] = {
                k: landmarks.compare(
                    row["time"],
                    v,
                    item["predicted"][k],
                    decision["scales"][k],
                    onset=driver["onset"],
                )
                for k, v in row["targets"].items()
                if decision["scales"][k] > 0
            }
        scores[label] = metrics
    if any(scores[s]["status"] == "failed" for s in choices):
        raise ValueError("Missing issued or prior forecast")
    delta = record["comparison"]["disagreement"]
    if delta is not None and all(
        scores[k]["nmse"] is not None
        for k in ["primary", "response_reference", "midpoint"]
    ):
        identity = (
            scores["primary"]["nmse"] + scores["response_reference"]["nmse"]
        ) / 2 - delta / 4
        if not isclose(
            identity, scores["midpoint"]["nmse"], rel_tol=1.0e-8, abs_tol=1.0e-10
        ):
            raise ValueError("Disagreement identity failed")
    return {
        "event": row["trajectory_id"],
        "scores": scores,
        "before": choices["prior"],
        "after": choices["primary"],
        "fallback": record["fallback_after_failure"],
        "no_excitation": record["original_support"]["unvaried_in_training"],
        "unassessed_domains": record["unassessed_domains"],
        "diagnostic": record["comparison"],
    }


def warning_metrics(items):
    good = [
        (
            sqrt(r["diagnostic"]["disagreement"]),
            sqrt(r["scores"]["primary"]["nmse"]),
            r["diagnostic"]["memory_fraction"],
        )
        for r in items
        if r["diagnostic"]["disagreement"] is not None
        and r["scores"]["primary"]["nmse"] is not None
    ]
    if not good:
        return {"count": 0}
    x, y, c = np.array(good).T

    def cohort(mask):
        return {
            "events": int(mask.sum()),
            "mean": float((y[mask] ** 2).mean()) if mask.any() else None,
            "worst": float((y[mask] ** 2).max()) if mask.any() else None,
        }

    def corr(v):
        return (
            float(np.corrcoef(rankdata(v), rankdata(y))[0, 1])
            if np.ptp(v) > 0 and np.ptp(y) > 0
            else None
        )

    outside = c < 1 - 1.0e-10
    return {
        "count": len(x),
        "spread_vs_rmse": corr(x),
        "novelty_vs_rmse": corr(1 - c),
        "outside_inputs": cohort(outside),
        "inside_inputs": cohort(~outside),
        "highest_quarter_spread": cohort(x >= np.quantile(x, 0.75)),
        "lowest_quarter_spread": cohort(x <= np.quantile(x, 0.25)),
    }


def summary(items):
    table = aggregate(items)
    for name, part in table.items():
        part["warnings"] = sum(bool(r["scores"][name].get("warnings")) for r in items)
        part["failed"] = sum(r["scores"][name]["status"] == "failed" for r in items)
        part["at_most_0.10"] = sum(
            r["scores"][name]["nmse"] is not None and r["scores"][name]["nmse"] <= 0.1
            for r in items
        )
    return {
        "events": len(items),
        "previous": dict(Counter(r["before"] for r in items)),
        "issued": dict(Counter(r["after"] for r in items)),
        "fallback": sum(r["fallback"] for r in items),
        "warning_audit": warning_metrics(items),
        "scores": table,
    }


def gather(root, forecasts, paths):
    # The only reader of post-start omitted targets in the combined study.
    membership = parents.manifest(paths)
    ledger = []
    full = []
    by_packet = {}
    for path in sorted(paths):
        _, rows = release.packet(path)
        support = landmarks.support(rows)
        pulse = support[0]["events"] if len(support) == 1 else {}
        one = []
        labels = {r["trajectory_id"]: r for r in rows}
        for fold, info in membership[path.name].items():
            key = path.name + "/" + fold
            decision = sealed_read(root / key / "decision.json")
            saved = sealed_read(forecasts / key / "curves.json")["value"]
            requests = info["omit"]
            if set(saved) != (set(requests) if requests else set(labels)):
                raise ValueError("Incomplete request coverage")
            for label, pred in saved.items():
                item = event(labels[label], pred, decision, pulse.get(label))
                (one if requests else full).append(
                    {"packet": path.name, "fold": fold, **item}
                )
        by_packet[path.name] = summary(one)
        ledger.extend(one)
    if len(ledger) != len(full) or {(e["packet"], e["event"]) for e in ledger} != {
        (e["packet"], e["event"]) for e in full
    }:
        raise ValueError("Different fitting and omission ledgers")
    previous = [r for r in ledger if r["before"] not in score.GRAPH]
    changed = [r for r in ledger if r["before"] != r["after"]]
    return {
        "events": ledger,
        "full_events": full,
        "overall": summary(ledger),
        "previously_missing": summary(previous),
        "changed": summary(changed),
        "by_packet": by_packet,
        "equal_task_mean": {
            k: fmean(v["scores"][k]["mean"] for v in by_packet.values())
            if all(v["scores"][k]["valid"] == v["events"] for v in by_packet.values())
            else None
            for k in NEEDED
        },
    }


def run(root, forecasts, paths, out):
    freeze._independent(out, root, paths)
    freeze._independent(out, forecasts, paths)
    decision = freeze.verify(root, paths, forecasts)
    with _lock(out):
        code = {
            "study": freeze.identity(),
            "files": {
                p.name: content_hash(p.read_text())
                for p in [
                    Path(__file__),
                    Path(evaluate.__file__),
                    Path(landmarks.__file__),
                    Path(score.__file__),
                ]
            },
        }
        pin = locks.pin(out, {"forecasts": decision["artifact_sha256"]}, code)
        result = gather(root, forecasts, paths)
        return sealed_write(out / "scores.json", locks.plain({"plan": pin, **result}))


if __name__ == "__main__":
    p = panel.parser()
    p.add_argument("--forecasts", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = run(a.root, a.forecasts, a.paths, a.out)
    print(result["artifact_sha256"], result["overall"]["scores"]["primary"])
