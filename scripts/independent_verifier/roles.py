"""Sensitivity to the role, ordering and orientation of an intermediate coordinate."""

from __future__ import annotations

from scripts.feedback_paths import graph
from scripts.hypothesis_selection import policy

from . import link, outcomes, selection, training


def required_arcs(brief, scope: dict) -> list[tuple[str, str]]:
    """Only path assertions explicitly joining an extra sensor to a core target."""
    pairs = set(link.pairs(brief))
    return sorted(
        {
            (q["source"], q["target"])
            for q in scope["checks"]
            if q["role"] == "required"
            and q["kind"] in ("path", "positive_path", "negative_path")
            and (q["target"], q["source"]) in pairs
        }
    )


def contains(edges: set, arcs: list) -> bool:
    """Reaching the required endpoint is necessary, even for signed influence."""
    return bool(arcs) and all(graph.paths(edges, a, b) for a, b in arcs)


def figures(brief, item: dict, fits: dict, summary: dict, prefix: str) -> dict:
    arcs = required_arcs(brief, item["scope"])
    count = 0
    have = 0
    for a in fits.values():
        if "model" in a["option"]:
            have += 1
            d = graph.restore(brief, a["option"]["model"])
            count += contains(d.edges, arcs)
    realized = 0
    ordered = 0
    offered = 0
    for name, value in item["models"].items():
        active = {(s, t) for s, t, _ in value["graph"]["active"]}
        realized += contains(active, arcs)
        tests = summary["role"][name]["ordered"]
        offered += int(tests is not None)
        ordered += int(tests == "consistent")
    sci = outcomes.view(summary)
    nr = len(item["models"])
    p = {
        "trials": len(fits),
        "constructed": have,
        "admitted": nr,
        "declared_route": count if arcs else None,
        "active_route": realized if arcs else None,
        "ordered_witness": ordered if offered else None,
        "checks_passed": summary["modes"]["effects"]["total"].get("supported", 0),
        "forecast": sci["forecast"],
        "status": sci["status"],
        "complete_status": outcomes.view(summary, "complete")["status"],
        "best_loss": min((m["loss"] for m in item["models"].values()), default=None),
    }
    return {prefix + "_" + k: v for k, v in p.items()}


def matched(s, first: tuple, second: tuple) -> list[dict]:
    """Test the representability issue independently of which fit would be selected."""
    a, old, _ = first
    b, new, _ = second
    rows = []
    if new.keys() != b.keys() or not new.keys() <= old.keys():
        raise ValueError("Unmatched control keys")
    for key in sorted(new):
        t = training.receive(s.root / "packets" / key)
        if (
            not link.pairs(t.brief)
            or old[key].keys() != new[key].keys()
            or a[key]["scope"] != b[key]["scope"]
        ):
            raise ValueError("Changed binding tests or enrollment")
        changed = 0
        for n, record in old[key].items():
            left = record["option"]
            right = new[key][n]["option"]
            if left != right:
                if left["start"] != right["start"] or left["label"] != right["label"]:
                    raise ValueError("Different numerical trial")
                changed += 1
            elif record != new[key][n]:
                raise ValueError("Unchanged slot not reused")
        arcs = required_arcs(t.brief, a[key]["scope"])
        fields = {
            "condition": s.design[key]["name"],
            "system": s.design[key]["system"],
            "packet": key,
            "program": a[key]["code"],
            "new_trials": changed,
            "arcs": ", ".join(x + " → " + y for x, y in arcs),
        }
        for prefix, study, fits, summary in (("original", *first), ("linked", *second)):
            fields.update(
                figures(t.brief, study[key], fits[key], summary["rows"][key], prefix)
            )
        rows.append(fields)
    return sorted(rows, key=lambda x: x["system"])


def stable_alternate(grades: dict, report: dict) -> list[dict]:
    """Record other positive witnesses without replacing any registered decision."""
    flagged = []
    for k, row in report["rows"].items():
        item = grades[k]
        for view in outcomes.VIEWS:
            d = outcomes.view(row, view)
            c = d["choice"]
            if d["status"] != "supported" or not row["role"][c]["scope"]:
                continue
            known = item["selection"]["effects"][view]["supported"]
            clean = [
                selection.candidate(n, item["models"][n], "effects")
                for n in known
                if not row["role"][n]["scope"]
            ]
            alt = (
                min(policy.band(clean), key=policy.Candidate.simplicity)
                if clean
                else None
            )
            flagged.append(
                {
                    "key": k,
                    "scope": view,
                    "chosen": c,
                    "issue": row["role"][c]["scope"],
                    "loss": d["choice_loss"],
                    "alternatives": len(clean),
                    "alternative": alt.key if alt else None,
                    "alternate_loss": alt.loss if alt else None,
                }
            )
    return flagged
