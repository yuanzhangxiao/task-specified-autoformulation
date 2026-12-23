"""Readable training evidence with stable identifiers and explicit denominators."""

from __future__ import annotations

from collections import Counter
from statistics import fmean

from scripts.feature_revision import features

from . import observed

MODELS = ("parent", "final", "previous")


def changed_clauses(earlier: dict, current: dict) -> dict:
    """Compare public graph obligations as disjunctions, ignoring their order.

    Recheck the old model under the new reading without changing either fit.
    As elsewhere, structural paths alone do not establish a causal effect.
    """

    def signature(graph):
        return {
            "required": {tuple(sorted(map(tuple, q))) for q in graph["required"]},
            "excluded": set(map(tuple, graph["excluded"])),
        }

    first, second = signature(earlier), signature(current)
    data = {
        "earlier": earlier["paths"],
        "current": current["paths"],
        "changed": first != second,
        **{
            f"{key}_{action}": sorted(a[key] - b[key])
            for key in ("required", "excluded")
            for action, a, b in (("added", second, first), ("removed", first, second))
        },
    }
    if "possible" not in earlier:
        return data | {"earlier_under_current": "unknown_graph"}
    possible = set(map(tuple, earlier["possible"]))
    missing = sorted(q for q in second["required"] if not possible.intersection(q))
    forbidden = sorted(second["excluded"].intersection(possible))
    result = "represented"
    if not any(second.values()):
        result = "no_projected_paths"
    elif missing:
        result = "missing_required_route"
    elif forbidden:
        result = "inspect_possible_excluded_route"
    return data | {
        "earlier_under_current": result,
        "earlier_missing": missing,
        "earlier_possible_exclusions": forbidden,
    }


def by_variant(item: dict) -> dict:
    """Give both the per-model count of terms and the workload for this run."""
    scores, audit = item["stats"], item["review"]
    final = observed.joint_counts([scores["final"]])
    stages = audit["stages"]
    extra_states, edges, terms, ops = audit["cost"]
    growth = item["differences"]["parent"]["features"]
    return {
        "variant": item["name"],
        "panel": item["panel"],
        "events": final["events"],
        "targets": len(item["scales"]),
        "method": item["method"],
        "selected": stages.get("final", {}).get("id"),
        "outcome": audit["outcome"],
        "path_check": item["graph"]["paths"],
        "necessary_conditions": item["graph"]["necessary_conditions"],
        "assessment": item["graph"]["scientific_conclusion"],
        "dynamic_states": audit["states"],
        "added_states": extra_states,
        "added_connections": edges,
        "added_terms": terms,
        "added_operations": ops,
        "attempts": sum(v["attempts"] for v in audit["effort"].values()),
        "calls": sum(v["calls"] for v in audit["effort"].values()),
        **{k: scores[k]["nmse"] for k in MODELS if k in scores},
        "worst_event": final["worst_event"],
        "vs_parent": item["differences"]["parent"]["practical"],
        "vs_previous": item["differences"].get("previous", {}).get("practical"),
        "features": final["complete"][0],
        "applicable": final["complete"][1],
        "gained": growth["gained"],
        "lost": growth["lost"],
        "adequate": final["contrasts"][0],
        "pairs": final["contrasts"][1],
        "useful_signal": final["informative"],
        "also_changed": final["auxiliaries_changed"],
        "selection_sha256": item["selection"],
    }


def events(item: dict):
    """Pool outputs within each event and preserve each output separately."""
    final = item["stats"]["final"]
    for k, scores in final["events"].items():
        for y in sorted(scores):
            yield {
                "variant": item["name"],
                "event": k,
                "target": y,
                "training_sd": item["scales"][y],
                **{
                    m: item["stats"][m]["events"][k][y]
                    for m in MODELS
                    if m in item["stats"]
                },
                "event_mean": fmean(scores.values()),
            }


def feature_checks(item: dict, ids: list[str]):
    """Group every atomic check according to the measured feature it belongs to."""
    targets = sorted(item["scales"])
    for arm, s in item["stats"].items():
        table = {(f["row"], f["output"]): f["tests"] for f in s["shapes"]}
        for i, j, kind, missed in features._groups(s):
            for key in features.KINDS[kind]:
                r = table[i, j][key]
                yield {
                    "variant": item["name"],
                    "model": arm,
                    "event": ids[i],
                    "target": targets[j],
                    "feature": kind,
                    "captured": not missed,
                    "check": key,
                    "passed": r["ok"],
                    "measured": r["observed"],
                    "predicted": r["predicted"],
                    "tolerance": r.get("tolerance"),
                    "lower": None if "tolerance" in r else 0.5 * r["observed"],
                    "upper": None if "tolerance" in r else 2 * r["observed"],
                }


def interventions(item: dict):
    """Every matched comparison. Reserve crossed schedules for a separate table."""
    for arm, report in item["stats"].items():
        for p in report["contrasts"]["pairs"]:
            yield {
                "variant": item["name"],
                "model": arm,
                **p,
                "changed_auxiliaries": " ".join(p["changed_auxiliaries"]),
            }


def crossed(item: dict):
    for p in item["probes"]:
        pair = p["pair"]
        yield {
            "variant": item["name"],
            **pair,
            "changed_auxiliaries": " ".join(pair["changed_auxiliaries"]),
            **{
                f"{setting}_{field}": (p[setting] or {}).get(field)
                for setting in ("with_off_aux", "with_on_aux")
                for field in ("at_extreme", "rms", "max_abs")
            },
        }


def forecasts(item: dict, rows: list[dict]):
    """Export a tidy table in row order. Time zero is shown but not scored."""
    for i, row in enumerate(rows):
        for y, measurements in row["targets"].items():
            series = {m: curve[i][y] for m, curve in item["curves"].items()}
            for j, (t, obs) in enumerate(zip(row["time"], measurements, strict=True)):
                yield {
                    "variant": item["name"],
                    "event": row["trajectory_id"],
                    "target": y,
                    "time": t,
                    "scored": j > 0,
                    "observed": obs,
                    **{m: series[m][j] for m in MODELS if m in series},
                }


def totals(cases: dict) -> dict:
    """Describe paired changes, response attribution and duplicate panels."""
    data = list(cases.values())
    interventions = [v for q in data for v in q["stats"]["final"]["contrasts"]["pairs"]]
    probes = [z for q in data for z in q["probes"]]
    comparisons = {}
    for k in data[0]["differences"]:
        records = [q["differences"][k] for q in data]
        comparisons[k] = {
            group: dict(sum((Counter(p[group]) for p in records), Counter()))
            for group in ("features", "checks", "events")
        }
    return {
        "changes": comparisons,
        "same_aux": sum(not p["changed_auxiliaries"] for p in interventions),
        "informative_same_aux": sum(
            p["informative"] and not p["changed_auxiliaries"] for p in interventions
        ),
        "matched": len(probes),
        "crossed": sum(bool(p["pair"]["changed_auxiliaries"]) for p in probes),
        "missing_probes": sum(
            p[k] is None for p in probes for k in ("with_off_aux", "with_on_aux")
        ),
        "duplicates": dict(Counter(q["panel"] for q in data)),
        "max_added_terms": max(q["review"]["cost"][2] for q in data),
    }
