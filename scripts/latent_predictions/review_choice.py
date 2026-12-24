"""Reinterpret the same proposed mechanisms without using observed outcomes."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.latent_hybrid import issue

from . import challenge, clarify, composition, first, fit, robust, selection, signatures
from . import measurement as m
from .clarify_worker import ARMS

MODES = ("submitted", *ARMS, "minimum")


def min_change(pair: dict) -> dict:
    """Use every tied solution on each side. No scientific claim is reattributed."""
    a, b = (clarify.closest(pair[z]) for z in "AB")
    row = {"A": a, "B": b}
    if set(a) & set(b):
        return row | {"status": "overlap"}
    tag, flipped = signatures.canon(a, b)
    return row | {"status": "distinct", "tag": tag, "reverse": flipped}


def assess(base: dict, row: dict) -> dict:
    """Show the exact edits under fixed names and assumptions."""
    accepted = signatures.classify(row)
    if row["status"] != "valid":
        return row | {"check": accepted}
    if any(set(x) != set(first.VALUES) for x in row["pair"].values()):
        raise ValueError("Cannot change an explanation")
    changes = {}
    for label, ans in row["pair"].items():
        for key, new in ans.items():
            old = base[label][key]
            if old != new:
                how = (
                    "withdrawn"
                    if new == "unknown"
                    else "added"
                    if old == "unknown"
                    else "changed"
                )
                changes[label + "." + key] = [how, old, new]
    return row | {
        "check": accepted,
        "pair": {k: base[k] | row["pair"][k] for k in "AB"},
        "changes": changes,
    }


def match(records: dict, mapping: dict, responses: dict) -> dict:
    """Align by exact request, including where identical messages were reused."""
    pairs = {}
    if mapping.keys() != responses.keys():
        raise ValueError("Missing counterpart")
    for key, refs in mapping.items():
        if set(responses[key]) != set(ARMS):
            raise ValueError("Missing review arm")
        for ref in refs:
            if tuple(ref) in pairs:
                raise ValueError("Duplicate response link")
            pairs[tuple(ref)] = responses[key]
    prompts = {}
    for qid, answers in records.items():
        prompts[qid] = []
        for initial in answers:
            if initial["status"] != "valid":
                continue
            mode, seed = initial["mode"], initial["seed"]
            submitted = initial["pair"]
            row = {
                "mode": mode,
                "seed": seed,
                "pair": submitted,
                "conflicts": {k: clarify.conflicts(submitted[k]) for k in "AB"},
                "submitted": {
                    "status": "valid",
                    "check": signatures.classify(initial),
                    "pair": submitted,
                },
                "minimum": {
                    "status": "valid",
                    "check": min_change(submitted),
                    "pair": submitted,
                },
            }
            if (qid, mode, seed) not in pairs:
                raise ValueError("Unreviewed pair")
            both = pairs.pop((qid, mode, seed))
            for arm in ARMS:
                row[arm] = assess(submitted, both[arm])
            prompts[qid].append(row)
    if pairs:
        raise ValueError("Wrong pair for review")
    return prompts


def choose(routes, method, public, models, prior, rows):
    """Optimize the same measurement criterion only for new disjoint sets."""
    if public["split"] != "train" or routes.keys() != prior["mapping"].keys():
        raise ValueError("Inconsistent public packet")
    results = {}
    for k, r in routes.items():
        records = rows[prior["mapping"][k]]
        tags = {
            a[mode]["check"]["tag"]
            for a in records
            for mode in MODES
            if a[mode]["check"]["status"] == "distinct"
        }
        context = selection.make_menu(r, method["tasks"][r["case"]], public)
        available = signatures.candidates(context, models[k])
        group = {}
        for tag in sorted(tags):
            result = signatures.select(context[0], available, context[2], tag)
            registered = prior["choices"][k].get(tag)
            if registered is not None and result != registered:
                raise ValueError("Different measurement for an identical question")
            group[tag] = result
        results[k] = group
    return results


def prepare(root: Path, baseline: str, review: str):
    prior = challenge.verify(root, baseline)
    responses = ids.read(root / "reviews.json", review)
    prep = ids.read(root / "clarifications.json", responses["plan"])
    if (
        prep["first"] != prior["responses"]
        or clarify.audit(root, responses["plan"]) != review
    ):
        raise ValueError("Unmatched review")
    original = ids.read(root / "first_responses.json", prep["first"])
    rows = match(original["records"], prep["map"], responses["replies"])
    method = design.method()
    _, _, routes, models = fit.inventory(root, prior["fits"], method)
    extra = composition.read(root, prior["extra"], prior["fits"], routes)["train"]
    bundles = {k: v[1] | {composition.FAMILY: extra[k]} for k, v in models.items()}
    _, public, _ = issue.packets(method, "train")
    return {
        "baseline": baseline,
        "review": review,
        "mapping": prior["mapping"],
        "prompts": rows,
        "choices": choose(routes, method, public, bundles, prior, rows),
        "scorer": [
            ids.sha(Path(x.__file__)) for x in (m, signatures, selection, robust)
        ],
        "code": ids.sha(Path(__file__)),
    }


def verify(root: Path, pin: str):
    result = ids.read(root / "review_choices.json", pin)
    fresh = prepare(root, result["baseline"], result["review"])
    if result != fresh | {ids.DIGEST: pin}:
        raise ValueError("Changed locked comparison")
    return result


def run(root: Path, baseline: str, review: str):
    with _lock(root):
        return ids.write(root / "review_choices.json", prepare(root, baseline, review))[
            ids.DIGEST
        ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("baseline")
    cli.add_argument("review")
    args = cli.parse_args()
    print(run(args.folder, args.baseline, args.review))
