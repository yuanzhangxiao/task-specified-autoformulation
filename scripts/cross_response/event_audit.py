"""Descriptive audit of issued events. This report cannot change a decision."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import results


def _status(pairs: list) -> str:
    if not pairs:
        return "untested"
    return "all" if all(p["resolved"] for p in pairs) else "some_missed"


def _rows(case: str, data: dict, limit: float) -> tuple[list, list]:
    rows, comparisons = [], []
    for fold, record in data["checks"].items():
        pairs = [p for p in record["pairs"] if p["informative"]]
        for p in pairs:
            if not {p["on"], p["off"]} <= record["events"].keys():
                raise ValueError("Pair spans different folds")
            comparisons.append(
                {
                    "case": case,
                    "fold": fold,
                    **{
                        k: p[k]
                        for k in (
                            "on",
                            "off",
                            "target",
                            "driver",
                            "observed",
                            "predicted",
                            "peak_time",
                            "rmse",
                            "rms",
                            "relative_rmse",
                            "adequate",
                            "resolved",
                        )
                    },
                    "other_signals_changed": bool(p["changed_auxiliaries"]),
                    **{
                        k: p["shape"][k]
                        for k in (
                            "fitted_time",
                            "fitted_peak",
                            "timing_ok",
                            "magnitude_ok",
                        )
                    },
                }
            )
        for name, event in record["events"].items():
            saved = data["events"][name]
            if (
                saved["fold"] != fold
                or saved["status"] != "forecast"
                or saved["nmse"] != event["nmse"]
            ):
                raise ValueError("Unmatched event")
            relevant = [p for p in pairs if name in (p["on"], p["off"])]
            isolated = [p for p in relevant if not p["changed_auxiliaries"]]
            shapes = list(event["excursions"].values())
            visible = all(m is not None for m in shapes) and bool(shapes)
            if visible != event["all_visible"]:
                raise ValueError("Disagreement on visible responses")
            passed = visible and event["time_and_magnitude"]
            accurate = max(event["per_target"].values()) <= limit
            rows.append(
                {
                    "case": case,
                    "fold": fold,
                    "event": name,
                    "route": event["route"],
                    "nmse": event["nmse"],
                    "target_limit_met": accurate,
                    "visible": visible,
                    "amplitude": visible and all(s["magnitude_ok"] for s in shapes),
                    "timing": visible and all(s["timing_ok"] for s in shapes),
                    "shape": passed,
                    "shape_and_error": bool(passed and accurate),
                    "pairs": len(relevant),
                    "pair_checks": _status(relevant),
                    "isolated_pairs": len(isolated),
                    "isolated_checks": _status(isolated),
                }
            )
    if len(rows) != sum(e["status"] == "forecast" for e in data["events"].values()):
        raise ValueError("Missing event from ledger")
    return rows, comparisons


def group(events: list) -> dict:
    """Require a measured excursion on every target for the joint shape check."""
    return {
        "issued": len(events),
        **{
            k: sum(x[k] for x in events)
            for k in (
                "visible",
                "target_limit_met",
                "timing",
                "amplitude",
                "shape",
                "shape_and_error",
            )
        },
        **{
            k: {
                name: dict(
                    Counter(
                        e[k] for e in events if e["shape_and_error"] or name == "all"
                    )
                )
                for name in ("all", "shape_and_error")
            }
            for k in ("pair_checks", "isolated_checks")
        },
    }


def run(root: Path, out: Path):
    archive = sealed_read(root / "summary.json")
    plan = sealed_read(root / "plan.json")
    if (
        plan["artifact_sha256"] != archive["plan"]
        or archive["training_only"] is not True
    ):
        raise ValueError("Wrong omission scores")
    expected = archive["results"]["original"]
    files = sorted(root.glob("scores-*.json"))
    if len(files) != expected["total"]["panels"]:
        raise ValueError("Missing panel scores")
    events, pairs = [], []
    identities = {}
    for p in files:
        rec = sealed_read(p)
        if rec["plan"] != archive["plan"]:
            raise ValueError("Mismatched panel scores")
        name = p.stem.removeprefix("scores-")
        identities[name] = rec["artifact_sha256"]
        e, v = _rows(name, rec["value"]["original"], 0.1)
        events.extend(e)
        pairs.extend(v)
    summary = group(events)
    reference = expected["features"]
    if (
        summary["issued"] != reference["issued"]
        or summary["shape_and_error"] != reference["joint_all_targets"]
        or len(pairs) != reference["informative"]
        or sum(p["resolved"] for p in pairs) != reference["resolved"]
    ):
        raise ValueError("Incorrect audit total")
    with _lock(out):
        pin = locks.pin(
            out,
            {"input": archive["artifact_sha256"], "parts": identities},
            {
                "event_audit": content_hash(Path(__file__).read_text()),
                "results": content_hash(Path(results.__file__).read_text()),
            },
        )
        results._csv(out / "issued.csv", events)
        if pairs:
            results._csv(out / "comparisons.csv", pairs)
        return sealed_write(out / "summary.json", {"plan": pin, "counts": summary})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scores", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print(run(args.scores, args.out)["counts"])
