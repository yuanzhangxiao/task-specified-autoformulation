"""Machine-readable reporting only. No fitting, rescoring or selection."""

from __future__ import annotations

import csv
import io
from pathlib import Path


def graph_facts(review: dict) -> dict:
    """Keep sampled feedback, direct signs and upstream mediation separate."""
    hidden = set(review["latent"])
    loops = review["loops"]
    negative = []
    for y, cycles in loops.items():
        if any(
            c["product"] == "-" and len(c["path"]) == 3 and c["path"][1] in hidden
            for c in cycles
        ):
            negative.append(y)
    edges = [
        (a["source"], a["target"])
        for a in review["arrows"]
        if a["active"]
        and a["sign"] == "-"
        and a["source"] != a["target"]
        and a["source"] in loops
        and a["target"] in loops
    ]
    facts = {
        "n_hidden": len(hidden),
        "n_hidden_driven_by_targets": len(review["target_driven"]),
        "n_links_between_hidden": len(review["hidden_links"]),
        "direct_target_inhibitions": " ".join(f"{a}->{b}" for a, b in sorted(edges)),
        "targets_with_negative_feedback_via_one_hidden": " ".join(sorted(negative)),
        "targets_with_tied_removal": (
            " ".join(review["joint_loss"])
            if review["joint_loss"] is not None
            else "unassessed"
        ),
    }
    for key in ("relay", "bypass"):
        facts[f"formal_pairs_with_{key}"] = " ".join(
            sorted({p["from"] + "->" + p["to"] for p in review["paths"] if p[key]})
        )
    return facts


def slots(data: dict):
    """One row per charged fitting slot. Include an eligible parent separately."""
    for name, system in data["systems"].items():
        for fold in ("full", "A", "B"):
            batch = system[fold]
            for arm, order in batch["order"].items():
                chosen = batch["arms"][arm]
                roster = list(order)
                if batch["list"]["parent"]["loss"] is not None:
                    roster.append("parent")
                for k in roster:
                    v = batch["list"][k]
                    work = v.get("work", {})
                    row = {
                        "system": name,
                        "fit": fold,
                        "policy": arm,
                        "key": k,
                        "charged": k != "parent",
                        "origin": v["origin"],
                        "label": v["name"],
                        "fit_nmse": v["loss"],
                        "issues": " | ".join(v["issues"]),
                        "eligible": not v["issues"],
                        "near_best": k in chosen["band"],
                        "primary": k == chosen["primary"],
                        "points": work.get("local", 0) + work.get("rollout", 0),
                    }
                    if v.get("graph") is not None:
                        row.update(graph_facts(v["graph"]))
                    yield row


def events(data: dict):
    """One row per target, including every persistence and reference fallback."""
    for name, system in data["systems"].items():
        for i, event in enumerate(system["events"]):
            for mode in ("omitted", "full"):
                view = event[mode]
                for arm, scores in view["scores"].items():
                    for target, value in scores["targets"].items():
                        yield {
                            "system": name,
                            "fit": view["fit"],
                            "cohort": mode,
                            "row": i,
                            "id": event["id"],
                            "policy": arm,
                            "target": target,
                            "origin": scores["origin"],
                            "method": scores["method"],
                            "fallback": scores["fallback"],
                            "eligible_for_review": scores["scientific_eligible"],
                            "event_nmse": scores["nmse"],
                            "target_nmse": value,
                        }


def systems(data: dict):
    """Compare each system separately before aggregating."""
    for cohort, summary in data["results"]["summary"].items():
        for label in data["systems"]:
            yield {
                "system": label,
                "cohort": cohort,
                **{k: summary[k]["systems"][label] for k in summary},
            }


def _cell(v):
    if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + v
    return v


def csv_text(records) -> str:
    rows = list(records)
    if not rows:
        raise ValueError("No data for this table")
    header = list(dict.fromkeys(k for row in rows for k in row))
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, header, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: _cell(v) for k, v in row.items()})
    return out.getvalue()


def export(data: dict, folder: Path):
    for source in (systems, events, slots):
        (folder / f"{source.__name__}.csv").write_text(csv_text(source(data)))
