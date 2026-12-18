"""Independently replay all locked arms on omitted training events.

No refits, selection, or fallback based on forecast outcomes. The original
warning/abstention decision is carried by every arm, including the controls.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import (
    coupled_metrics,
    fitting_features,
    integrated_forecast,
)
from autoformalism.staged_topology import content_hash
from scripts import forecast_decision, joint_forecast_score, load_feedback_fit
from scripts import review_interpreted_routes as review
from scripts import run_joint_rehearsal as study
from scripts.run_public_cstr_discovery import checkpoint

ARMS = ("baseline", "control", "revision")


def _models(arms: dict, old: dict | None) -> None:
    """Verify the comparator, the unedited refit, and any adopted revision."""
    if arms.keys() != set(ARMS) or arms["baseline"]["model"] != old:
        raise ValueError("Missing arm or substituted baseline")
    for arm in arms.values():
        model = arm["model"]
        if old is None:
            if model is not None or arm.get("changed"):
                raise ValueError("Cannot replace a locked abstention")
            continue
        if (
            not model
            or model.get("status") != "selected"
            or model.get("guarded") is not True
            or model.get("artifact_sha256")
            != content_hash({k: v for k, v in model.items() if k != "artifact_sha256"})
            or model["contract"] != old["contract"]
            or model["layout"] != old["layout"]
            or model["fit"]["scales"] != old["fit"]["scales"]
        ):
            raise ValueError("Incompatible or unsealed forecast export")
        integrated_forecast._verify(model["contract"], model["spec"], model["fit"])
    if old is not None:
        control = arms["control"]["model"]
        revision = arms["revision"]["model"]
        if (
            control["spec"] != old["spec"]
            or arms["control"]["changed"] is not (control != old)
            or arms["revision"]["changed"] is not (revision["spec"] != old["spec"])
            or (not arms["revision"]["changed"] and revision != control)
        ):
            raise ValueError("Unexpected control or revision fallback")


def _verify(source: Path, root: Path) -> tuple[dict, dict, dict]:
    """Authenticate both complete inventories before opening any event data."""
    original, prior = load_feedback_fit._index(source)
    cases = original["construction"]["cases"]
    plan, lock = (sealed_read(root / p) for p in ("plan.json", "locked.json"))
    if (
        cases.keys() != set(study.TASKS)
        or plan["protocol"] != "matched-revision-1"
        or not plan["policy"]
        or not plan["implementation"]
        or plan["source"] != prior["artifact_sha256"]
        or plan["labels"] != prior["choices"]
        or lock["plan"] != plan["artifact_sha256"]
        or lock["choices"].keys() != prior["choices"].keys()
    ):
        raise ValueError("Incomplete or mismatched training locks")
    records = {}
    for label, expected in sorted(lock["choices"].items()):
        task, fold = label.split("/")
        case = cases[task]
        omitted = case["splits"][fold]
        old = sealed_read(source / label / "choice.json")
        cover = sealed_read(source / label / "coverage.json")
        d = sealed_read(root / label / "decision.json")
        if (
            old["artifact_sha256"] != prior["choices"][label]
            or old["plan"] != prior["plan"]
            or old["coverage"] != cover["artifact_sha256"]
            or cover["plan"] != prior["plan"]
            or cover["input"]["release"] != case["data"]["release"]
            or cover["input"]["prompt_sha256"] != case["data"]["prompt_sha256"]
            or cover["input"]["events"]
            != sorted(set(case["data"]["events"]) - set(omitted))
            or cover["input"]["omitted"] != omitted
            or old["omitted"] != omitted
            or old["route"] not in {"original", "warning", "abstain"}
            or (old["route"] == "abstain") != (old["model"] is None)
            or d["artifact_sha256"] != expected
            or d["label"] != label
            or d["plan"] != lock["plan"]
            or d["source"] != old["artifact_sha256"]
            or d["omitted"] != omitted
            or d["route"] != old["route"]
        ):
            raise ValueError(f"Unbound training decision for {label}")
        _models(d["arms"], old["model"])
        records[label] = (d, cover["input"], old.get("reason"))
    return original, lock, records


def _evaluate(packet: Path, train: list, hold: list, d: dict, arm: str) -> dict:
    """Review pathways on fitting rows only. Predictions receive initial values only."""
    model = d["arms"][arm]["model"]
    if model is None:
        return {
            "review": None,
            "rows": [
                {"event": k, "status": "abstained", "route": "abstain"}
                for k in d["omitted"]
            ],
        }
    fit = model["fit"]
    checks = review.audit(packet, model["contract"], model["spec"], fit, train)
    if checks["status"] not in {"verified", "failed", "unavailable"}:
        raise ValueError("Unexpected pathway review outcome")
    rows = joint_forecast_score.score_fold(model, hold) if hold else []
    for row in rows:
        row["route"] = d["route"]
        if row["status"] == "forecast":
            row["misses"] = fitting_features._points(
                row | {"trajectory_id": row["event"]}, fit["scales"]
            )
            row["landmarks"] = {
                k: coupled_metrics._series(
                    np.asarray(row["time"]),
                    np.asarray(row["observed"][k]),
                    np.asarray(row["predicted"][k]),
                    sd,
                )
                for k, sd in fit["scales"].items()
            }
    return {"review": checks, "rows": rows}


def _landmarks(rows: list[dict]) -> dict:
    """Compute timing only for resolved extrema, with explicit nonmatches."""
    good = [r for r in rows if r["status"] == "forecast"]
    result = {}
    for target in good[0]["per_target"] if good else ():
        levels = {r["event"]: r["landmarks"][target] for r in good}
        result[target] = {
            kind: coupled_metrics._timing(levels, kind)
            | {
                "height_mae": fmean(
                    abs(v[kind]["predicted"] - v[kind]["observed"])
                    for v in levels.values()
                )
            }
            for kind in ("peak", "dip")
        }
        result[target]["terminal_mae"] = fmean(
            abs(v["final_error"]) for v in levels.values()
        )
    return result


def _paired(before: dict, after: dict) -> dict:
    """Use event-level changes only where both methods issued forecasts."""
    if before.keys() != after.keys():
        raise ValueError("Mismatched event ledgers")
    a, b = [
        {k: r for k, r in side.items() if r["status"] == "forecast"}
        for side in (before, after)
    ]
    common = sorted(a.keys() & b.keys())
    deltas = {k: b[k]["nmse"] - a[k]["nmse"] for k in common}
    return {
        "expected": len(before),
        "paired": len(common),
        "lost": sorted(a.keys() - b.keys()),
        "gained": sorted(b.keys() - a.keys()),
        "improved": sum(x < 0 for x in deltas.values()),
        "worsened": sum(x > 0 for x in deltas.values()),
        "unchanged": sum(x == 0 for x in deltas.values()),
        "before_nmse": fmean(a[k]["nmse"] for k in common) if common else None,
        "after_nmse": fmean(b[k]["nmse"] for k in common) if common else None,
        "mean_delta_nmse": fmean(deltas.values()) if common else None,
        "worst_delta_nmse": max(deltas.values(), default=None),
        "by_event": deltas,
    }


def _comparisons(events: dict, *, by_target: bool) -> dict:
    """Compare every pair, without pooling incomparable task-specific targets."""
    results = {}
    for left, right in combinations(ARMS, 2):
        a, b = events[left], events[right]
        pair = _paired(a, b)
        ids = pair["by_event"]
        if by_target and ids:
            pair["per_target_delta_nmse"] = {
                name: fmean(
                    b[i]["per_target"][name] - a[i]["per_target"][name] for i in ids
                )
                for name in a[next(iter(ids))]["per_target"]
            }
        results[f"{right}_minus_{left}"] = pair
    return results


def _case(
    out: Path, pin: str, name: str, case: dict, records: dict, limit: float
) -> tuple[dict, dict]:
    """Bind held and retained rows to the authenticated public training release."""
    _, rows, data = study.engine._input(name, [])
    if data != case["data"]:
        raise ValueError("Changed training release")
    packet = study.engine.intake.public.PUBLIC / data["release"]
    events = {arm: {} for arm in ARMS}
    folds = {arm: {} for arm in ARMS}
    for fold, omit in case["splits"].items():
        label = f"{name}/{fold}"
        decision, subset, reason = records[label]
        train = [r for r in rows if r["trajectory_id"] not in omit]
        hold = [r for r in rows if r["trajectory_id"] in omit]
        if subset != data | {
            "omitted": omit,
            "events": [r["trajectory_id"] for r in train],
            "fold_sha256": content_hash(train),
        }:
            raise ValueError("Changed fitting complement")
        for arm in ARMS:
            key = content_hash([pin, decision["artifact_sha256"], arm])
            result = checkpoint(
                out / label,
                arm,
                key,
                lambda a=arm, d=decision, t=train, h=hold: _evaluate(
                    packet, t, h, d, a
                ),
            )
            if sorted(r["event"] for r in result["rows"]) != omit:
                raise ValueError("Each omitted event must be scored exactly once")
            events[arm].update({r["event"]: r for r in result["rows"]})
            folds[arm][fold] = {
                "evaluation": content_hash(result),
                "route": decision["route"],
                "reason": reason,
                "review": (result["review"] or {}).get("status"),
                "changed": decision["arms"][arm].get("changed", False),
                "omitted": omit,
            }
    cases = {}
    for arm, ledger in events.items():
        scored = list(ledger.values())
        decision = forecast_decision.summarize(
            scored, folds[arm]["full"]["route"] != "abstain", limit=limit
        )
        cases[arm] = {
            "folds": folds[arm],
            "decision": decision,
            "passed_with_review": decision["passed"]
            and all(f["review"] == "verified" for f in folds[arm].values()),
            "abstained": sum(r["status"] == "abstained" for r in scored),
            "failed": sum(r["status"] == "failed" for r in scored),
            "excursion_misses": sum(bool(r.get("misses")) for r in scored),
            "issued_landmarks": _landmarks(scored),
        }
    return {"arms": cases, "paired": _comparisons(events, by_target=True)}, events


def _aggregate(cases: dict, ledgers: dict) -> dict:
    """Include every task and abstention. Issued means weight events equally."""
    arms = {}
    for arm, ledger in ledgers.items():
        panels = [c["arms"][arm] for c in cases.values()]
        folds = [f for p in panels for f in p["folds"].values()]
        issued = {k: r["nmse"] for k, r in ledger.items() if r["status"] == "forecast"}
        arms[arm] = {
            "routes": dict(Counter(f["route"] for f in folds)),
            "reviews": dict(Counter(f["review"] for f in folds if f["review"])),
            "panels_passed": sum(p["decision"]["passed"] for p in panels),
            "panels_passed_with_review": sum(p["passed_with_review"] for p in panels),
            "expected": len(ledger),
            "forecasted": len(issued),
            "coverage": len(issued) / len(ledger),
            "abstained": sum(p["abstained"] for p in panels),
            "failed": sum(p["failed"] for p in panels),
            "excursion_misses": sum(p["excursion_misses"] for p in panels),
            "issued_nmse": fmean(issued.values()) if issued else None,
            "nmse": fmean(issued.values()) if len(issued) == len(ledger) else None,
            "worst_issued": max(issued.values(), default=None),
            "worst_event": max(issued, key=issued.get, default=None),
        }
    return {"arms": arms, "paired": _comparisons(ledgers, by_target=False)}


def run(source: Path, root: Path, out: Path) -> dict:
    """Refuse to inspect any outcomes until the complete policies are locked."""
    for parent in (source.resolve(), root.resolve()):
        if out.resolve().is_relative_to(parent) or parent.is_relative_to(out.resolve()):
            raise ValueError("Use a separate scoring directory")
    original, lock, records = _verify(source, root)
    code = {
        p.name: content_hash(p.read_text())
        for p in (
            Path(__file__),
            *(
                Path(m.__file__)
                for m in (
                    forecast_decision,
                    joint_forecast_score,
                    integrated_forecast,
                    review,
                    review.prior,
                    coupled_metrics,
                    fitting_features,
                    load_feedback_fit,
                )
            ),
        )
    }
    with _lock(out):
        binding = sealed_write(
            out / "plan.json",
            {
                "protocol": "matched-revision-scoring-1",
                "training_only": True,
                "lock": lock["artifact_sha256"],
                "implementation": code,
            },
        )
        pin = binding["artifact_sha256"]
        cases, all_rows = {}, {arm: {} for arm in ARMS}
        for name, case in original["construction"]["cases"].items():
            cases[name], events = _case(
                out, pin, name, case, records, original["policy"]["limit"]
            )
            for arm in ARMS:
                all_rows[arm].update({f"{name}/{k}": r for k, r in events[arm].items()})
        return sealed_write(
            out / "summary.json",
            {
                "evaluation": pin,
                "training_only": True,
                "cases": cases,
                "aggregate": _aggregate(cases, all_rows),
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "root", "out"):
        cli.add_argument("--" + arg, required=True, type=Path)
    args = cli.parse_args()
    summary = run(args.source, args.root, args.out)
    print(summary["aggregate"]["arms"])
    print(summary["artifact_sha256"])
