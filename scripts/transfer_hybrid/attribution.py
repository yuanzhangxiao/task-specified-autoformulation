"""Exploratory audit of sealed search traces. Never change a model or a forecast."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import compare, records, screen, train
from .modes import Term


def structure(candidate: dict) -> tuple:
    """Keep multiplicity, operator placement and driver. Ignore order and parameters."""
    return tuple(sorted(Term(**item).choice for item in candidate["terms"]))


def pool(trace: dict) -> list[dict]:
    """Include the constant and every selectable fit, even those outside the band."""
    return [trace["null"], *(x["candidate"] for x in trace["fits"] if x["candidate"])]


def divergence(control: dict, trial: dict) -> dict | None:
    """Find the first missing fitted prefix of the control winner, in search order."""
    selection = control["pick"]["terms"]
    available = pool(trial)
    for i in range(len(selection)):
        prefix = selection[: i + 1]
        if any(c["terms"] == prefix for c in available):
            continue
        edges = [
            x
            for x in control["fits"]
            if x["candidate"] and x["candidate"]["terms"] == prefix
        ]
        if len(edges) != 1:
            raise ValueError("Cannot trace control prefix")
        edge = edges[0]
        rank = (edge["slot"] - 1) % screen.WIDTH + 1
        first = edge["slot"] - rank
        same_round = trial["fits"][first : first + screen.WIDTH]
        parents = [x["candidate"]["terms"][:-1] for x in same_round if x["candidate"]]
        if not parents:
            why = "no_valid_sibling"
        elif any(terms != selection[:i] for terms in parents):
            why = "different_parent"
        elif any(
            Term(**x["initial"]).choice == Term(**edge["initial"]).choice
            for x in same_round
        ):
            why = "same_edit"
        elif (
            rank > screen.PROTECTED
            and any(x["sponsor"] for x in same_round)
            and [x["initial"] for x in same_round[: screen.PROTECTED]]
            == [x["initial"] for x in control["fits"][first : first + screen.PROTECTED]]
        ):
            why = "displaced"
        else:
            why = "unclassified"
        return {"term": i + 1, "rank": rank, "slot": edge["slot"], "reason": why}
    return None


def retained(control: dict, trial: dict) -> list[dict]:
    """Distinguish assigned LLM slots from coincidental agreement with a hypothesis."""
    prior = {Term(**x["initial"]).role for x in control["fits"]}
    picked = trial["pick"]
    result = []
    for term, origin, facts in zip(
        picked["terms"], picked["origins"], trial["predictions"], strict=True
    ):
        if not origin:
            continue
        claims = [item for item in facts["claims"] if item["id"] == origin]
        if len(claims) != 1:
            raise ValueError("Missing or repeated prediction for selected hypothesis")
        path = Term(**term).role
        result.append(
            {
                "id": origin,
                "path": list(path),
                "absent_from_control_fits": path not in prior,
                "specified": claims[0]["specified"],
                "agrees": claims[0]["match"] if claims[0]["specified"] else None,
            }
        )
    return result


def audit_pair(control: dict, trial: dict) -> dict:
    """Compare candidate pools and selections using only training records."""
    winner, picked = control["pick"], trial["pick"]
    costs = ["selection", "cost"]
    return {
        "had_control_structure": any(
            structure(c) == structure(winner) for c in pool(trial)
        ),
        "control_dominates_inside_training": (
            all(winner[k] <= picked[k] for k in costs)
            and any(winner[k] < picked[k] for k in costs)
        ),
        "first_missing": divergence(control, trial),
        "invited_and_retained": retained(control, trial),
    }


def counts(rows: list[dict]) -> dict:
    """Output by draw, descriptive only. Never use these rows for inference."""

    def tally(batch):
        return dict(Counter(t["outcome"] for t in batch))

    missing = [t for t in rows if not t["had_control_structure"]]
    losses = [t for t in rows if t["outcome"] == "higher"]
    sponsored = [t for t in rows if t["invited_and_retained"]]
    terms = [term for t in sponsored for term in t["invited_and_retained"]]
    prefixes = [t["first_missing"] for t in losses]
    return {
        "all": tally(rows),
        "without_control_structure": tally(missing),
        "with_control_structure": tally(
            [t for t in rows if t["had_control_structure"]]
        ),
        "retained": tally(sponsored),
        "new_path": tally(
            [
                t
                for t in sponsored
                if any(
                    term["absent_from_control_fits"]
                    for term in t["invited_and_retained"]
                )
            ]
        ),
        "terms": len(terms),
        "specified": sum(bool(t["specified"]) for t in terms),
        "agree": sum(t["agrees"] is True for t in terms),
        "losses_dominated": sum(t["control_dominates_inside_training"] for t in losses),
        "loss_prefixes": dict(
            Counter(
                "all_present" if x is None else f"{x['reason']}_{x['rank']}"
                for x in prefixes
            )
        ),
    }


def analyze(root: Path, pin: str) -> str:
    """Bind this secondary analysis to the original summary and saved decisions."""
    summary = ids.read(root / "summary.json", pin)
    scores = ids.read(root / "scores.json", summary["scores"])
    history = ids.read(root / "decisions.json", scores["decisions"])
    ids.exact(scores["cases"], set(history["results"]))
    details = {arm: [] for arm in records.ARMS[1:]}
    for key, row in sorted(scores["cases"].items()):
        saved = ids.read(root / "decisions" / (key + ".json"), history["results"][key])
        if saved["context"]["case"] != key:
            raise ValueError("Mismatched case")
        policies = saved["primary"]
        for arm, rows in details.items():
            for seed in records.SEEDS:
                name = train.name(arm, seed)
                pair = audit_pair(policies["D"], policies[name])
                a = row["answers"]
                rows.append(
                    {
                        "case": key,
                        "seed": seed,
                        **pair,
                        "outcome": compare.direction(
                            a[name]["score"]["mean"], a["D"]["score"]["mean"]
                        ),
                    }
                )
    result = {
        "summary": pin,
        "sources": records.sources(
            "attribution", "compare", "screen", "fit", "modes", "train"
        ),
        "rows": details,
        "counts": {arm: counts(v) for arm, v in details.items()},
    }
    return ids.write(root / "attribution.json", result)[ids.DIGEST]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    args = parser.parse_args()
    print(analyze(args.root, args.pin))
