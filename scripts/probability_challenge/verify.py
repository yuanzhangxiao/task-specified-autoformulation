"""Independent replication endpoints. Always pair the same fitted systems."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment import storage

from . import metrics, records, score


def _combine(key, d, j, t):
    r = records.record(key, d, t)
    p = j["class_probabilities"]
    values = [p[k] for k in records.NAMES]
    loss = None if None in values else metrics.brier(values, "NCH".index(t["class"]))
    if j["reason"] == "numerical_failure" or (r["both"] and loss is None):
        raise ValueError("Numerical failure. Keep all cases in the analysis")
    return {
        **r,
        "log_e_none": j["log_e_against_none"],
        "log_e_history": j["log_e_against_no_history"],
        "joint_depth": j["depth"],
        "joint_effect": p["effect"],
        "joint_history": p["history"],
        "joint_current_only": p["current_only"],
        "joint_none": p["none"],
        "brier_joint": loss,
        "joint_top": max(values) >= 0.95 if loss is not None else None,
        "joint_top_error": (
            max(values) >= 0.95 and "NCH"[values.index(max(values))] != t["class"]
        )
        if loss is not None
        else None,
        "wrong_joint": bool(j["depth"] > "NCH".index(t["class"])),
        "joint_survive": "".join(j["survive"]),
    }


def _contrast(rows: list[dict], prediction: bool) -> dict:
    """Use exactly the same paired block draws for both signed differences."""
    paired = []
    for r in rows:
        if prediction:
            a, b = r["brier_joint"], r["brier_central"]
        elif r["true_effect"] and r["x_count"] > 0:
            a, b = int(r["joint_depth"] >= 1), int(r["depth"] >= 1)
        else:
            a = b = None
        paired.append(
            {
                "brier_central": a,
                "brier_baseline": b,
                **{k: r[k] for k in ("family", "block", "regime", "class")},
            }
        )
    return metrics.contrast(paired, "baseline")


def _decisions(rows: list[dict], key: str) -> dict:
    return {c: dict(Counter(r[key] for r in rows if r["class"] == c)) for c in "NCH"}


def _loss(rows, method):
    key = "brier_" + method
    losses = [r[key] for r in rows if r[key] is not None]
    return sum(losses) / len(losses) if losses else None


def _performance(rows):
    both = [r for r in rows if r["both"]]
    unresolved = [r for r in both if r["depth"] == 0]
    out = {
        "n": len(rows),
        "both": len(both),
        "rank": _decisions(rows, "survive"),
        "joint": _decisions(rows, "joint_survive"),
        "errors": {
            "rank": sum(r["wrong_exclusion"] for r in rows),
            "joint": sum(r["wrong_joint"] for r in rows),
        },
        "brier": {
            k: _loss(both, k) for k in ("joint", "central", "spherical", "historical")
        },
        "unresolved": {
            k: score.reliability(unresolved, "effect", k)
            for k in ("p_effect", "joint_effect")
        },
        "binary": {
            k: score.reliability(rows, k.split("_")[-1], k)
            for k in ("p_effect", "joint_effect", "p_history", "joint_history")
        },
    }
    for old, new in ((0, 1), (1, 0)):
        label = "gained" if new else "lost"
        diff = [
            r
            for r in rows
            if int(r["depth"] > 0) == old and int(r["joint_depth"] > 0) == new
        ]
        out[label] = {
            "n": len(diff),
            "true_effect": sum(r["true_effect"] for r in diff),
        }
    for name in ("central", "joint"):
        a = [r for r in both if r["joint_top" if name == "joint" else "top_central"]]
        out[name + "_95"] = {
            "n": len(a),
            "wrong": sum(
                r["joint_top_error" if name == "joint" else "wrong_central"] for r in a
            ),
        }
    return out


def summarize(rows):
    return {
        "brier_difference": _contrast(rows, True),
        "detection_difference": _contrast(rows, False),
        "all": _performance(rows),
        "by": {
            k: {
                v: _performance([r for r in rows if r[k] == v])
                for v in sorted({r[k] for r in rows})
            }
            for k in ("regime", "family")
        },
    }


def run(folder: Path, decisions: dict, joint: dict, truth: dict, parent: str) -> dict:
    ids.exact(decisions, set(truth))
    ids.exact(joint, set(truth))
    files = [__file__, metrics.__file__, records.__file__, score.__file__]
    rows = [_combine(i, decisions[i], joint[i], truth[i]) for i in sorted(truth)]
    with _lock(folder):
        token = locks.pin(
            folder, {"parent": parent}, {Path(f).name: ids.sha(Path(f)) for f in files}
        )
        data = locks.stage(folder, "score", token, lambda: summarize(rows))
        return {
            "summary": storage.export(folder / "summary.json", data),
            "table": score.table(folder / "cases.csv", rows),
        }
