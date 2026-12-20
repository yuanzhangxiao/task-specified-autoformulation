"""Score frozen experimental graph predictions against the previous panel."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.forecast_all import batch, score
from scripts.graph_release import locks, release

from . import study


def compare(row: dict, scales: dict, old: dict, trials: dict) -> dict:
    """Keep issued equations. Fill a missing numerical graph from the new pool."""
    if {"prior", "combined", "reference"} & trials.keys():
        raise ValueError("Reserved comparison name")
    issued = old["method"]
    original = old["attempts"][issued]
    if original["status"] != "forecast":
        raise ValueError("Invalid preceding forecast")
    table = {k: score.error(row, v, scales) for k, v in trials.items()}
    table["prior"] = score.error(row, original, scales)
    if "response_reference" in old["attempts"]:
        table["reference"] = score.error(
            row, old["attempts"]["response_reference"], scales
        )
    eligible = (
        issued not in score.GRAPH
        and trials.get("selected", {}).get("status") == "forecast"
    )
    chosen = "selected" if eligible else "prior"
    table["combined"] = table[chosen]
    return {"previous": issued, "changed": eligible, "scores": table}


def aggregate(values: list[dict]) -> dict:
    """Separate missing forecasts, missing normalizations, and measured error."""
    scores = defaultdict(list)
    for record in values:
        for arm, metrics in record["scores"].items():
            if metrics["nmse"] is not None:
                scores[arm].append(metrics["nmse"])
            else:
                scores.setdefault(arm, [])
    out = {}
    for arm, nums in scores.items():
        both = [
            (r["scores"][arm]["nmse"], r["scores"]["prior"]["nmse"])
            for r in values
            if arm in r["scores"]
            and r["scores"][arm]["nmse"] is not None
            and r["scores"]["prior"]["nmse"] is not None
        ]
        out[arm] = {
            "valid": len(nums),
            "total": len(values),
            "mean": fmean(nums) if nums else None,
            "median": median(nums) if nums else None,
            "worst": max(nums, default=None),
            "better": sum(a < b for a, b in both),
            "worse": sum(a > b for a, b in both),
            "paired": len(both),
        }
    return out


def metrics(graphs: Path, previous: Path, paths: list[Path]) -> dict:
    summaries = {}
    ledger = []
    fit_details = {}
    for p in sorted(paths):
        _, raw = release.packet(p)
        rows = {r["trajectory_id"]: r for r in raw}
        sub = []
        details = {}
        for fold, meta in parents.manifest([p])[p.name].items():
            key = p.name + "/" + fold
            graph = sealed_read(graphs / key / "fit/export.json")
            curves = sealed_read(graphs / key / "predictions.json")["value"]
            details[fold] = {
                k: graph[k]
                for k in (
                    "status",
                    "reason",
                    "optimizer_converged",
                    "models",
                    "training_nmse",
                )
                if k in graph
            }
            if not meta["omit"]:
                continue
            old = sealed_read(previous / "forecasts" / key / "predictions.json")[
                "value"
            ]
            scales = score._scales(
                [r for i, r in rows.items() if i not in meta["omit"]]
            )
            for i, fore in zip(sorted(meta["omit"]), old["forecasts"], strict=True):
                trial = {arm: panel[i] for arm, panel in curves.items()}
                result = compare(rows[i], scales, fore, trial)
                sub.append({"packet": p.name, "event": i, "fold": fold, **result})
        if sorted(r["event"] for r in sub) != sorted(rows):
            raise ValueError("An event is missing")
        fit_details[p.name] = details
        summaries[p.name] = aggregate(sub)
        ledger.extend(sub)
    return {
        "events": ledger,
        "fits": fit_details,
        "packets": summaries,
        "overall": aggregate(ledger),
        "previous": dict(Counter(r["previous"] for r in ledger)),
        "changed": aggregate([r for r in ledger if r["changed"]]),
    }


def run(out: Path, graphs: Path, previous: Path, paths: list[Path]):
    new = study.verify(graphs, paths)
    old = batch.verify(
        previous / "forecasts", previous / "base", previous / "numerical3", paths
    )
    with _lock(out):
        code = {
            "study": study.identity(),
            "panel": batch.identity(),
            "scoring": content_hash(Path(score.__file__).read_text()),
            "comparison": content_hash(Path(__file__).read_text()),
        }
        pin = locks.pin(
            out,
            {"graph": new["artifact_sha256"], "prior": old["artifact_sha256"]},
            code,
        )
        data = metrics(graphs, previous, paths)
        if len(data["events"]) != old["requested"]:
            raise ValueError("Different requests")
        return sealed_write(out / "comparison.json", locks.plain({"plan": pin, **data}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("paths", type=Path, nargs="+")
    a = parser.parse_args()
    print(run(a.out, a.graphs, a.prior, a.paths)["overall"])
