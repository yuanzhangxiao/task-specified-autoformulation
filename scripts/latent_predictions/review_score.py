"""Evaluate one paired clarification under the original scoring rules."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import challenge_score, composition, evaluate
from . import review_choice as rules


def cases(prompts: dict, mode: str) -> dict:
    """Keep prompt, original decoding mode and seed separate from review arm."""
    if mode not in rules.MODES:
        raise ValueError("Unknown review arm")
    return {
        qid: [
            row[mode]
            | {
                "mode": row["mode"],
                "seed": row["seed"],
                "pair": row[mode].get("pair", {}),
                "prior": row["pair"],
                "conflicts": row["conflicts"],
            }
            for row in records
        ]
        for qid, records in prompts.items()
    }


def breakdown(panel: dict, mapping: dict, prompts: dict):
    """Separate field changes, withdrawals and label reuse from measured outcomes."""
    roles = {mapping[k] for k in panel}
    rows = [r for q in sorted(roles) for r in prompts[q]]
    wins = Counter()
    edits = {a: Counter() for a in rules.ARMS}
    items = {a: Counter() for a in rules.ARMS}
    for row in rows:
        ok = [a for a in rules.ARMS if row[a]["check"]["status"] == "distinct"]
        category = ok[0] if len(ok) == 1 else "both" if ok else "neither"
        wins[category] += 1
        for arm in rules.ARMS:
            outcome = row[arm]
            if outcome["status"] != "valid":
                items[arm]["missing"] += 1
                continue
            changes = [c[0] for c in outcome["changes"].values()]
            edits[arm].update(changes)
            counts = items[arm]
            counts["complete"] += 1
            counts["exact"] += int(not changes)
            counts["withdrawn"] += int("withdrawn" in changes)
            counts["changed"] += int("changed" in changes)
            counts["added"] += int("added" in changes)
            if arm in ok:
                counts["distinct_with_change"] += int("changed" in changes)
                counts["distinct_with_withdrawal"] += int("withdrawn" in changes)
    return {
        "eligible": len(rows),
        "paired": dict(wins),
        "edits": {k: dict(v) for k, v in edits.items()},
        "items": {k: dict(v) for k, v in items.items()},
    }


def aggregate(data: dict) -> dict:
    results = data["results"]
    cohorts = {
        group: breakdown(
            {
                k: v
                for k, v in results.items()
                if group == "combined" or v["extra"] == (group == "earlier")
            },
            data["mapping"],
            data["prompts"],
        )
        for group in ("frozen", "earlier", "combined")
    }
    for mode in rules.MODES:
        book = {"mapping": data["mapping"], "prompts": cases(data["prompts"], mode)}
        scores = challenge_score.count(book, results)
        for group, value in scores.items():
            cohorts[group][mode] = value["either"]
    return cohorts


def reuse_controls(reviewed: dict, initial: dict) -> dict:
    """Preserve all six sealed controls for the common denominator audit.

    Reviewed prompts cover only nominated pairs. The count function also
    checks the complete operator menu, independently of those nominations.
    """
    if reviewed["metrics"] != initial["metrics"] or any(
        reviewed["pairs"][tag] != initial["pairs"][tag]
        for tag in set(initial["pairs"]) & set(reviewed["pairs"])
    ):
        raise ValueError("An unchanged question produced different scores")
    return reviewed | {"pairs": initial["pairs"] | reviewed["pairs"]}


def run(folder: Path, decision_id: str, hypothesis_id: str):
    decisions = rules.verify(folder, decision_id)
    prior = ids.read(folder / "review/hypotheses.json", hypothesis_id)
    if (
        prior["refs"]["choices"] != decisions["baseline"]
        or prior["mapping"] != decisions["mapping"]
    ):
        raise ValueError("Different initial hypotheses")
    choices, issued, _, _ = evaluate.read(folder, prior["refs"]["primary"])
    method, base, routes, sets, _, _ = evaluate.load(folder, choices, issued)
    data = composition.read(
        folder, prior["refs"]["extra"], base["fits"], routes, sets["val"][0][ids.DIGEST]
    )
    obs = {
        s: evaluate.observations(method, s, idx, pub)
        for s, (idx, pub, _) in sets.items()
    }
    results = {}
    for k, r in routes.items():
        available = {
            s: (sets[s][1], sets[s][2][k] | {composition.FAMILY: data[s][k]})
            for s in sets
        }
        values = {s: obs[s][r["case"]] for s in sets}
        rec, _ = challenge_score.panel(
            r, method["tasks"][r["case"]], decisions["choices"][k], available, values
        )
        results[k] = reuse_controls(rec, prior["results"][k]) | {
            "extra": bool(r["extra"])
        }
    book = {
        "refs": {
            "baseline": hypothesis_id,
            "choices": decision_id,
            "code": ids.sha(Path(__file__)),
        },
        "mapping": decisions["mapping"],
        "prompts": decisions["prompts"],
        "results": results,
    }
    dest = folder / "review"
    with _lock(dest):
        return ids.write(dest / "clarified.json", book | {"counts": aggregate(book)})[
            ids.DIGEST
        ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("choices")
    cli.add_argument("hypotheses")
    a = cli.parse_args()
    print(run(a.root, a.choices, a.hypotheses))
