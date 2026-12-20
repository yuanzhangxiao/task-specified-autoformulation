"""Reconstruct the plotted denominator and cross-check the locked score table."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from statistics import fmean

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.graph_choice.score import ARMS
from scripts.graph_release.release import packet


def _snapshot(folder: Path, key: str, binding):
    plan = sealed_read(folder / "plan.json")
    results = sealed_read(folder / key)
    if results["plan"] != plan["artifact_sha256"] or binding != plan["config"]:
        raise ValueError("Report sources do not describe the same run")
    return results


def independent(y, yhat, sd):
    if not sd > 0 or len(y) != len(yhat) or not math.isfinite(yhat[0]) or len(y) < 2:
        raise ValueError("Missing target scale, samples or finite first output")
    return fmean(((a - b) / sd) ** 2 for a, b in zip(y[1:], yhat[1:], strict=True))


def same(a, b):
    if not math.isfinite(a) or not math.isclose(a, b, rel_tol=5e-10, abs_tol=1e-13):
        raise ValueError(f"Error recheck disagrees ({a} and {b})")


def _view(row, scales, item, issued):
    if item["methods"] != issued["methods"]:
        raise ValueError("The plotted method differs from the scored method")
    y = row["targets"]
    scores = item["scores"]
    data = {}
    for label in ARMS:
        route = item["methods"][label]
        attempt = issued["attempts"][route]
        if attempt["status"] != "forecast":
            raise ValueError("Unissued curve")
        actual = attempt["predicted"]
        if y.keys() != actual.keys() or y.keys() != scales.keys():
            raise ValueError("Target list changed")
        vals = []
        for k, ref in y.items():
            vals.append(independent(ref, actual[k], scales[k]))
            same(vals[-1], scores[label]["per_target"][k])
        same(fmean(vals), scores[label]["nmse"])
        data[route] = actual
    return {
        "fold": item["fold"],
        "methods": item["methods"],
        "curves": data,
        "start_delta": {
            k: data[item["methods"]["selected"]][k][0] - ref[0] for k, ref in y.items()
        },
        "warnings": scores["selected"]["warnings"],
        "missing": item["unsupported_changes"],
        "error": {label: scores[label]["nmse"] for label in ARMS},
        "per": {label: scores[label]["per_target"] for label in ARMS},
        "peaks": {
            label: scores[label].get("shapes", {}).get("0.02", {}) for label in ARMS
        },
    }


def _case_scores(summary):
    return {
        k: {f: m[f] for f in ("n",) if f in m}
        | {
            "scores": {
                arm: {
                    c: m["metrics"][arm][c]
                    for c in ("mean", "worst", "median", "better", "worse", "warnings")
                }
                for arm in ARMS
            }
        }
        for k, m in summary.items()
    }


def read(root, base, results, paths, verify=None):
    """A long or a bad forecast cannot be filtered out of these comparisons."""
    frozen = sealed_read(root / "choices.json")
    issued = sealed_read(root / "issued/forecasts.json")
    if issued["choices"] != frozen["artifact_sha256"]:
        raise ValueError("Selections changed")
    bind = sealed_read(results / "plan.json")["config"]
    if bind["joint"] != issued["artifact_sha256"]:
        raise ValueError("Mismatched scores")
    scores = _snapshot(results, "scores.json", bind)
    if sorted(p.name for p in paths) != sorted(scores["packets"]):
        raise ValueError("Packet roster changed")
    evidence = None
    if verify:
        checks = sealed_read(verify / "plan.json")
        if checks["config"]["issued"] != bind:
            raise ValueError("Replays from a different experiment")
        evidence = _snapshot(verify, "verification.json", checks["config"])["summary"]
        if evidence["count"] != len(scores["events"]) + len(scores["full"]):
            raise ValueError("Incomplete verification ledger")
    cases = {}
    extras = {}
    missing = []
    rechecked = set()
    for path in sorted(paths):
        name = path.name
        _, rows = packet(path)
        groups = {
            r["trajectory_id"]: {
                "t": r["time"],
                "out": r["targets"],
                "inputs": r["inputs"],
                "aux": r["auxiliaries"],
            }
            for r in rows
        }
        by = {r["trajectory_id"]: r for r in rows}
        if len(by) != len(rows):
            raise ValueError("Duplicate event")
        # The curves and decision receipt must both predate the scoring pass.
        cached = {}
        for kind in ("events", "full"):
            records = [r for r in scores[kind] if r["packet"] == name]
            if sorted(r["event"] for r in records) != sorted(groups):
                raise ValueError("Incomplete or repeated events")
            for arm in ARMS:
                if kind == "events":
                    same(
                        fmean(r["scores"][arm]["nmse"] for r in records),
                        scores["packets"][name]["metrics"][arm]["mean"],
                    )
            for item in records:
                k = item["event"]
                key = f"{name}/{item['fold']}"
                if key not in cached:
                    curves = sealed_read(root / "issued" / key / "curves.json")
                    choice = sealed_read(root / key / "choice.json")
                    sd = sealed_read(base / key / "decision.json")
                    if (
                        content_hash([curves["plan"], curves["value"]])
                        != issued["records"][key]
                        or choice["artifact_sha256"] != frozen["records"][key]
                        or choice["parent"] != sd["artifact_sha256"]
                    ):
                        raise ValueError("Source trajectory or choice changed")
                    cached[key] = (curves["value"], sd["scales"])
                    extras[key] = {
                        "alternative": choice["name"],
                        "review": choice["review"],
                        "status": choice["scientific_assessment"],
                    }
                    rechecked.add(key)
                curves, scales = cached[key]
                view = _view(by[k], scales, item, curves[k])
                groups[k][kind] = view
                if (
                    kind == "events"
                    and view["methods"]["prior"] == "response_reference"
                ):
                    missing.append(name)
        cases[name] = dict(sorted(groups.items()))
    if rechecked != set(issued["records"]):
        raise ValueError("Unscored forecast subsets")
    return {
        "by": cases,
        "reviews": extras,
        "summary": _case_scores(scores["packets"]),
        "missing": sorted(set(missing)),
        "scores": scores["artifact_sha256"],
        "issued": issued["artifact_sha256"],
        "fit": frozen["artifact_sha256"],
        "overall": scores["overall"],
        "verification": evidence,
    }


def table(data, targets=False):
    output = io.StringIO()
    w = csv.writer(output)
    lead = ["packet", "role", "fold", "event"]
    if targets:
        lead.append("target")
    w.writerow(
        [
            *lead,
            *[a + "_method" for a in ARMS],
            *[a + "_nmse" for a in ARMS],
            "warnings",
            "unsupported_changes",
            "chosen_initial_residual",
        ]
    )
    for name, events in data["by"].items():
        for k, q in events.items():
            for kind, label in [("events", "omitted"), ("full", "full_fit")]:
                item = q[kind]
                for y in q["out"] if targets else [None]:
                    first = [name, label, item["fold"], k] + ([y] if targets else [])
                    scores = item["per"] if targets else item["error"]
                    w.writerow(
                        [
                            *first,
                            *[item["methods"][a] for a in ARMS],
                            *[scores[a][y] if targets else scores[a] for a in ARMS],
                            item["warnings"],
                            item["missing"],
                            item["start_delta"][y] if targets else item["start_delta"],
                        ]
                    )
    return output.getvalue()
