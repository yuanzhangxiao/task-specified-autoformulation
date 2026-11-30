"""Replay published time accounting, or time seven fresh joint certificates per fold."""

import argparse
from pathlib import Path
from statistics import median

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import evidence_decision_panels as panel
from scripts import measure_evidence_action_costs as cost
from scripts.matched_equation_experiment import _registered


def refit_cost_rows() -> list[dict]:
    """Read prior train-only fit+selection timings and time a fresh joint screen."""
    all_rows = _registered(panel.INPUTS / "train.json", panel.TRAIN)["train"][
        panel.BASIN
    ]
    events = {e["trajectory_id"]: e for e in all_rows}
    summaries = []
    for i in range(6):
        plan, _, _, _ = panel._basin_endpoint(i, "simple")
        rows = [events[e] for e in plan["training"]]

        def joint(rows=rows):
            intervals = panel.dry_intervals(rows)
            return {
                a: panel.dry_check(intervals, p, 0.001)["status"]
                for a, (_, p) in panel.BASIN_FORMS.items()
            }

        statuses, times = cost._repeat(joint)
        totals = {}
        for a in ("simple", "extended"):
            rec = sealed_read(cost.ROOT / "basin" / f"fold{i}" / (a + ".json"))
            if len(rec["selection"]) != 1:
                raise ValueError("Expected one scored selection event per archived fit")
            totals[a] = rec["fit_seconds"] + rec["selection"][0]["seconds"]
        summaries.append(
            {
                "fold": i,
                "training": plan["training"],
                "status": statuses,
                "joint_seconds": times,
                "fit_and_score": totals,
            }
        )
    return summaries


def accounting(rows: list[dict]) -> dict:
    """Sum the measured action costs for the two policies on matched panels."""
    before = sum(sum(q["fit_and_score"].values()) for q in rows)
    check = sum(median(q["joint_seconds"]) for q in rows)
    survive = sum(
        q["fit_and_score"][a]
        for q in rows
        for a, v in q["status"].items()
        if v != "certified_reject"
    )
    return {
        "protocol": "basin-1mm-joint-times-1",
        "cost_plan": sealed_read(cost.ROOT / "plan.json")["artifact_sha256"],
        "cost_summary": sealed_read(cost.ROOT / "summary.json")["artifact_sha256"],
        "tolerance_m": 0.001,
        "rounds_per_fold": cost.REPEATS,
        "records": rows,
        "fit_all_seconds": before,
        "fit_survivors_seconds": survive,
        "check_both_seconds": check,
        "checked_total_seconds": survive + check,
        "fraction_saved": 1 - (survive + check) / before,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retime", type=Path, help="Write fresh timings at this path.")
    args = parser.parse_args()
    path = args.retime or cost.ROOT / "basin-1mm-accounting.json"
    with _lock(path.parent):
        # Recompute the tabulated total from the individual fold receipts.
        rows = sealed_read(path)["records"] if path.exists() else refit_cost_rows()
        report = sealed_write(path, accounting(rows))
    print({k: v for k, v in report.items() if k not in ("records",)})
