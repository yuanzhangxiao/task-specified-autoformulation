"""Score every sealed event after issuance. No outcome is returned to a fitter."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.cross_response import measure, parents, retrospective
from scripts.graph_release import locks, release

from . import ablate, batch

GRAPH = (
    "original",
    "protected_revision",
    "saved_fit",
    "refined_checkpoint",
    "additional_fit",
)
COMPARISONS = ("primary", "registered", "exact", "joint", "reference", "persistence")


def _identity() -> dict:
    return {
        "run": batch.identity(),
        "analysis": {
            p.name: content_hash(p.read_text())
            for p in (
                Path(__file__),
                Path(ablate.__file__),
                Path(measure.__file__),
                Path(retrospective.__file__),
            )
        },
    }


def _scales(train: list[dict]) -> dict:
    """No arbitrary scores for an unvarying training output."""
    result = {}
    for y in sorted(train[0]["targets"]):
        values = np.concatenate([r["targets"][y] for r in train])
        # Even a repeated decimal can have a nonzero computed standard deviation.
        result[y] = 0.0 if np.ptp(values) == 0 else float(np.std(values))
    return result


def error(row: dict, attempt: dict, scales: dict) -> dict:
    """Equal target weight after t0. Retain raw RMSE even if NMSE is undefined."""
    if attempt["status"] == "failed":
        return {"status": "failed", "reason": attempt["reason"], "nmse": None}
    if (
        attempt["status"] != "forecast"
        or attempt["predicted"].keys() != row["targets"].keys()
    ):
        raise ValueError("Incomplete prediction")
    by_target = {}
    rmse = {}
    for y, obs in row["targets"].items():
        pred = attempt["predicted"][y]
        if len(obs) != len(pred) or len(obs) < 2 or not all(map(isfinite, pred)):
            raise ValueError("Unexpected or nonfinite forecast")
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                residual = np.asarray(pred[1:], dtype=np.float64) - np.asarray(
                    obs[1:], dtype=np.float64
                )
                rmse[y] = float(np.sqrt(np.mean(residual**2)))
                by_target[y] = (
                    float(np.mean((residual / scales[y]) ** 2))
                    if scales[y] > 0 and isfinite(scales[y])
                    else None
                )
        except ArithmeticError:
            by_target[y] = None
            rmse.setdefault(y, None)
    ok = all(s is not None for s in by_target.values())
    return {
        "status": "forecast" if ok else "undefined_normalization",
        "nmse": fmean(by_target.values()) if ok else None,
        "per_target": by_target,
        "rmse": rmse,
        "warnings": attempt["warnings"],
    }


def arms(item: dict) -> dict:
    """Use a common denominator for the two intervention repair policies."""
    attempts = item["attempts"]
    names = {
        "primary": item["method"],
        "reference": "response_reference",
        "persistence": "persistence",
    }
    if "original" in attempts:
        names["registered"] = "original"
        for k, v in (("exact", "protected_revision"), ("joint", "joint_revision")):
            names[k] = v if v in attempts else "original"
    return names


def _fold(name: str, k: str, rows: list, ids: list, pred: dict, fit: dict) -> dict:
    """Separate matches for forecasts made by different models, even in one fold."""
    expected = set(ids)
    by_id = {r["trajectory_id"]: r for r in rows if r["trajectory_id"] in expected}
    train = [r for r in rows if r["trajectory_id"] not in expected]
    stats = _scales(train)
    events = []
    groups = defaultdict(dict)
    old = fit["original_route"]
    for event, issued in zip(sorted(ids), pred["forecasts"], strict=True):
        truth = by_id[event]
        scores = {u: error(truth, a, stats) for u, a in issued["attempts"].items()}
        methods = arms(issued)
        if ("registered" in methods) != (old != "abstain"):
            raise ValueError("Changed comparison set")
        for kind, method in methods.items():
            s = scores[method]
            if s["status"] == "forecast":
                groups[(kind, method)][event] = {
                    **s,
                    "event": event,
                    "fold": k,
                    "route": old,
                    "predicted": issued["attempts"][method]["predicted"],
                }
        events.append(
            {
                "packet": name,
                "fold": k,
                "event": event,
                "source": issued["method"],
                "prior_route": old,
                "cause": fit["continuation"]["cause"],
                "assessment": fit["scientific_review"]["assessment"],
                "repair": fit["graph_repair"],
                "support": issued["support"],
                "unassessed_domains": issued["unassessed_domains"],
                "fallback_after_failure": issued["fallback_after_failure"],
                "nmse": {kind: scores[v]["nmse"] for kind, v in methods.items()},
                "scores": scores,
                "methods": methods,
            }
        )
    details = []
    for (kind, method), subset in groups.items():
        contract = {
            "targets": sorted(stats),
            "external_inputs": sorted(rows[0]["inputs"]),
        }
        check = retrospective.check_omitted(
            [by_id[i] for i in subset], subset, contract, stats
        )
        details.append(
            {"packet": name, "fold": k, "arm": kind, "source": method, **check}
        )
    return {"events": events, "details": details, "scales": stats}


def describe(data: list[dict], arm: str = "primary") -> dict:
    """Keep failed and unavailable requests out of means but in all counts."""
    attempted = [r for r in data if arm in r["nmse"]]
    scores = [r["nmse"][arm] for r in attempted if r["nmse"][arm] is not None]
    stats = {
        "requested": len(data),
        "attempted": len(attempted),
        "scored": len(scores),
        "missing": len(data) - len(scores),
        "at_most_0.1": sum(x <= 0.1 for x in scores),
    }
    if scores:
        stats.update(
            mean=fmean(scores),
            median=float(np.median(scores)),
            p90=float(np.quantile(scores, 0.9)),
            p95=float(np.quantile(scores, 0.95)),
            maximum=max(scores),
        )
    return stats


def paired(data: list[dict], before: str, after: str) -> dict:
    same = [
        r for r in data if all(r["nmse"].get(k) is not None for k in [before, after])
    ]
    diff = [r["nmse"][after] - r["nmse"][before] for r in same]
    return {
        "requested": len(data),
        "paired": len(diff),
        "before": describe(same, before),
        "after": describe(same, after),
        "improved": sum(d < 0 for d in diff),
        "worse": sum(d > 0 for d in diff),
        "unchanged": diff.count(0.0),
        "mean_change": fmean(diff) if diff else None,
    }


def _receipt(k: str, f: dict, decision: dict) -> dict:
    selected = f["continuation"]["selected"] or {}
    return {
        "key": k,
        "original_route": f["original_route"],
        "cause": f["continuation"]["cause"],
        "new_calls": f["continuation"]["new_calls"],
        "first_choice": f["order"][0],
        "graph_repair": f["graph_repair"],
        "assessment": f["scientific_review"]["assessment"],
        "scope": f["channel_scope"]["basis"],
        "graph_point": selected.get("terminal"),
        "training_replay": selected.get("replay"),
        "assessed": len(f["continuation"]["assessments"]),
        "scientific_receipt": f["scientific_report"],
        "parent_export": decision["parent"],
        "recommendation": f["artifact_sha256"],
        "blocking_inputs": f["continuation"]["blockers"],
    }


def aggregate(events: list[dict], details: list[dict], records: list[dict]) -> dict:
    """Display performance on old, new and complete requests as well as by variant."""
    old = [r for r in events if r["prior_route"] != "abstain"]
    new = [r for r in events if r["prior_route"] == "abstain"]
    revisions = [
        r for r in old if r["repair"] in {"experimental_repair", "unresolved_response"}
    ]
    groups = {
        "all": events,
        "previously_issued": old,
        "previously_declined": new,
        "graph": [r for r in events if r["source"] in GRAPH],
        "new_graph": [r for r in new if r["source"] in GRAPH],
        "outside_constant": [r for r in events if r["support"]["unvaried_in_training"]],
        "flagged_revision": revisions,
    }
    for key in ("cause", "source", "packet", "prior_route"):
        groups.update(
            {
                key + "/" + value: [r for r in events if r[key] == value]
                for value in sorted({r[key] for r in events})
            }
        )
    stats = {
        k: {name: describe(rows, name) for name in COMPARISONS}
        for k, rows in groups.items()
    }
    compare = {
        k: paired(groups[k], "reference", "primary")
        for k in (
            "all",
            "graph",
            "new_graph",
            "previously_issued",
            "previously_declined",
        )
    }
    compare.update(
        {
            f"{arm}_{k}": paired(groups[k], "registered", arm)
            for k in ("previously_issued", "flagged_revision")
            for arm in ("joint", "exact")
        }
    )

    def summarize(subset):
        return {
            "decisions": len(subset),
            "extra_optimizer_calls": sum(q["new_calls"] for q in subset),
            **{
                k: dict(Counter(q[k] for q in subset))
                for k in (
                    "first_choice",
                    "assessment",
                    "original_route",
                    "cause",
                    "graph_repair",
                )
            },
        }

    return {
        "groups": stats,
        "ablation": ablate.comparison(events),
        "paired": compare,
        "by_subset": {
            "full": summarize([r for r in records if r["key"].endswith("/full")]),
            "folds": summarize([r for r in records if not r["key"].endswith("/full")]),
        },
        "methods": dict(Counter(r["source"] for r in events)),
        "fallbacks": sum(r["fallback_after_failure"] for r in events),
        "simulation_failures": dict(
            Counter(
                name
                for r in events
                for name, s in r["scores"].items()
                if s["status"] == "failed"
            )
        ),
        "unassessed_domains": sum(bool(r["unassessed_domains"]) for r in events),
        "domain_or_grid_warnings": sum(
            bool(r["scores"][r["source"]].get("warnings")) for r in events
        ),
        "features": {
            arm: retrospective.counts([s for s in details if s["arm"] == arm])
            for arm in COMPARISONS
        },
        "science_verified": len(records),
    }


def evaluate(
    out: Path, root: Path, base: Path, numerical: Path, paths: list[Path]
) -> dict:
    """A separate read-only pass over fits and rollouts, with resumable summaries."""
    with _lock(out):
        locked = batch.verify(root, base, numerical, paths)
        code = _identity()
        pin = locks.pin(out, {"forecasts": locked["artifact_sha256"]}, code)
        folds = parents.manifest(paths)
        events, details, records = [], [], []
        for path in sorted(paths):
            name = path.name
            _, rows = release.packet(path)
            for k, v in sorted(folds[name].items()):
                key = name + "/" + k
                f = sealed_read(numerical / key / "recommendation.json")
                decision = sealed_read(base / key / "study/result.json")
                records.append(_receipt(key, f, decision))
                if not v["omit"]:
                    continue
                predictions = sealed_read(root / key / "predictions.json")["value"]

                def calculate(
                    name=name, k=k, rows=rows, ids=v["omit"], pred=predictions, f=f
                ):
                    return _fold(name, k, rows, ids, pred, f)

                report = locks.stage(out / name, k, pin, calculate)
                events.extend(report["events"])
                details.extend(report["details"])
        if (
            len({(e["packet"], e["event"]) for e in events}) != len(events)
            or len(events) != locked["requested"]
            or code != _identity()
            or batch.verify(root, base, numerical, paths) != locked
        ):
            raise ValueError("Changed predictions or incomplete result")
        ledger = sealed_write(
            out / "ledger.json", {"plan": pin, "events": events, "decisions": records}
        )
        return sealed_write(
            out / "summary.json",
            locks.plain(
                {
                    "plan": pin,
                    "ledger": ledger["artifact_sha256"],
                    **aggregate(events, details, records),
                }
            ),
        )


if __name__ == "__main__":
    parser = batch.arguments()
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    summary = evaluate(a.out, a.root, a.base, a.numerical, a.public)
    print(
        json.dumps(
            {
                "digest": summary["artifact_sha256"],
                "methods": summary["methods"],
                "groups": {
                    g: summary["groups"][g]["primary"]
                    for g in ("all", "previously_issued", "previously_declined")
                },
            },
            indent=2,
        )
    )
