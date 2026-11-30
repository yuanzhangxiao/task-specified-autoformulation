"""Replay the fixed 0.001 first-fit stopping rule on archived T2 and basin fits."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import evidence_decision_panels as data
from scripts.compare_evidence_decisions import ROOT as ARCHIVE
from scripts.construction_functions import file_hash
from scripts.matched_equation_experiment import _registered

ROOT = ARCHIVE.parent / "accuracy-constrained-stopping-20261129" / "transfer"
PLAN = "f4eb25d88ef7e60ce73e37f8f39145ee055190020a610752892f197682326f51"
RESULTS = "8a98a21f6b0f48864e7c2813eb4ccb50452a40c0cbf5375db52c8b0a995675a0"
CUTOFF = 0.001


def choose(panel: dict, mode: str, early: bool) -> dict:
    """Check both candidates, then expose selection scores only for purchased fits."""
    ranked = []
    attempts = []
    for family in ("extended", "simple"):
        c = panel["candidates"][family]
        if mode == "1mm" and c["certified_reject"]:
            continue
        attempts.append(family)
        selection = c["selection_loss" if mode == "1mm" else "raw_selection_loss"]
        if selection is None:
            continue
        # Simple wins exact ties.
        ranked.append((selection, family != "simple", family))
        if early and family == "extended" and selection <= CUTOFF:
            break
    return {"fits": attempts, "model": min(ranked)[2] if ranked else None}


def _internal(panel: dict, other: dict, model: str) -> dict:
    """Four untouched internal events per T2 episode, tied to the same fitted vector."""
    c = panel["candidates"][model]
    peer = other["candidates"][model]
    ids = panel["fit_ids"] + panel["selection_ids"] + other["selection_ids"]
    if (
        panel["fit_ids"] != other["fit_ids"]
        or len(ids) != 16
        or len(set(ids)) != 16
        or c["fit_receipt"] != peer["fit_receipt"]
    ):
        raise ValueError("Need disjoint T2 events and the same fitted endpoint")
    return {
        "events": other["selection_ids"],
        "nmse": peer["raw_selection_loss"],
        "receipts": peer["selection_receipts"],
        "status": "scored" if peer["raw_selection_loss"] is not None else "unqualified",
    }


def summarize(rows: list[dict]) -> dict:
    """Report counts on all episodes and forecast errors only on paired scored ones."""
    returned = [r for r in rows if r["fit_all"]["model"] is not None]
    paired = [
        r
        for r in returned
        if all(r[p]["forecast"]["nmse"] is not None for p in ("fit_all", "score_001"))
    ]
    return {
        "episodes": len(rows),
        "returned": len(returned),
        "paired_assessed": len(paired),
        "model_changes": sum(
            r["fit_all"]["model"] != r["score_001"]["model"] for r in rows
        ),
        "fits": {
            p: sum(len(r[p]["fits"]) for r in rows) for p in ("fit_all", "score_001")
        },
        "mean_nmse_on_paired": {
            p: mean(r[p]["forecast"]["nmse"] for r in paired) if paired else None
            for p in ("fit_all", "score_001")
        },
    }


def run(root: Path) -> dict:
    """Freeze model selection before looking up internal or archived audit scores."""
    with _lock(root):
        archive = _registered(ARCHIVE / "plan.json", PLAN)
        panels = {}
        decisions = []
        for mode, tolerance in (("forecast", 0.0001), ("1mm", 0.001)):
            batch = data.load_panels(basin_tolerance=tolerance)
            if content_hash(batch) != archive["panels"][str(tolerance)]:
                raise ValueError("Archived model, selection or screen inputs differ")
            for panel in batch:
                if mode == "1mm" and panel["benchmark"] != "basin":
                    continue
                key = (mode, panel["panel_id"])
                panels[key] = panel
                choices = {
                    p: choose(panel, mode, p == "score_001")
                    for p in ("fit_all", "score_001")
                }
                if (choices["fit_all"]["model"] is None) != (
                    choices["score_001"]["model"] is None
                ):
                    raise ValueError("Stopping policy changed return coverage")
                decisions.append({"mode": mode, "panel": key[1], **choices})
        frozen = sealed_write(
            root / "choices.json",
            {
                "protocol": "archived-forecast-stopping-transfer-1",
                "cutoff": CUTOFF,
                "plan": PLAN,
                "source": file_hash(Path(__file__)),
                "decisions": decisions,
            },
        )

        archive_results = _registered(ARCHIVE / "results.json", RESULTS)
        validation_digests = {r["validation_receipt"] for r in archive_results["rows"]}
        records = {}
        for decision in frozen["decisions"]:
            pid, mode = decision["panel"], decision["mode"]
            panel = panels[(mode, pid)]
            row = {"panel": pid, "selection_events": panel["selection_ids"]}
            for policy in ("fit_all", "score_001"):
                rec = decision[policy].copy()
                row[policy] = rec
                name = rec["model"]
                if name is None:
                    continue
                if panel["benchmark"] == "t2":
                    base, rotation = pid.rsplit("/", 1)
                    peer = panels[(mode, base + ("/r1" if rotation == "r0" else "/r0"))]
                    rec["forecast"] = _internal(panel, peer, name)
                else:
                    path = ARCHIVE / "validation" / pid / f"{name}.json"
                    if not path.exists():
                        rec["forecast"] = {
                            "events": [],
                            "nmse": None,
                            "receipts": [],
                            "status": "missing_archived_forecast",
                        }
                        continue
                    v = sealed_read(path)
                    if (
                        v["artifact_sha256"] not in validation_digests
                        or v["choices"] != archive_results["choices"]
                        or (v["panel"], v["model"], v["fit_receipt"])
                        != (pid, name, panel["candidates"][name]["fit_receipt"])
                    ):
                        raise ValueError("No matching published basin forecast receipt")
                    rec["forecast"] = {
                        "events": sorted(v["events"]),
                        "nmse": v["nmse"] if v["status"] == "qualified" else None,
                        "receipts": [v["artifact_sha256"]],
                        "status": v["status"],
                    }
            records.setdefault(f"{panel['benchmark']}/{mode}", []).append(row)
        return sealed_write(
            root / "summary.json",
            {
                "choices": frozen["artifact_sha256"],
                "historical_results": RESULTS,
                "summary": {key: summarize(rows) for key, rows in records.items()},
                "rows": records,
                "new_fits_performed": 0,
                "new_validation_forecasts": 0,
                "official_test_used": False,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    result = run(parser.parse_args().root)
    print(result["summary"])
