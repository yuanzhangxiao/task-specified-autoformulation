"""Replay a hypothesis-first comparison after every model and test is committed."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.latent_hybrid import search

from . import challenge, composition, evaluate, selection, signatures
from . import measurement as m


def scores(
    context, tag: str, choice: dict, models: dict, rows: list, channel: str
) -> dict:
    """Report both sides' feasible values, even when both miss the observation."""
    if choice["issue"]:
        return {"issue": choice["issue"]}
    left, right = signatures.parse_key(tag)
    menu, target, sd = context
    test = m.Test(**choice["test"])
    window, reason = menu.entries[test]
    if reason:
        return {"issue": reason}
    candidates = {k: models[k]["fitted"] for k in left + right}
    if any(p["warnings"] or not p["curves"] for p in candidates.values()):
        return {"issue": "simulation"}
    i = window.event_index
    levels = {
        k: menu.value(window, rec["curves"][i][target]) for k, rec in candidates.items()
    }
    observed = menu.value(window, rows[i]["targets"][channel])
    comparisons = [
        min(abs(levels[k] - observed) / sd for k in side) for side in (left, right)
    ]
    bounds = [
        [min(levels[k] for k in side), max(levels[k] for k in side)]
        for side in (left, right)
    ]
    guard = max(
        1e-8, 4 * sum(max(candidates[k]["gap"] for k in side) for side in (left, right))
    )
    low = (bounds[0][0] - bounds[1][1]) / sd
    high = (bounds[0][1] - bounds[1][0]) / sd
    relations = {
        "single": "left",
        "rival": "right",
        "both": "both",
        "neither": "neither",
    }

    def matching(tol):
        return relations[m.agreement(*comparisons, tol)]

    return {
        "issue": None,
        "test": choice["test"],
        "id": rows[i]["trajectory_id"],
        "event": i,
        "interval": [window.start, window.stop],
        "values": levels,
        "observed": observed,
        "higher": "left"
        if low > guard
        else ("right" if high < -guard else "uncertain"),
        "separation": max(low, -high, 0.0),
        "match": matching(m.PRIMARY),
        "sensitivity": [matching(tol) for tol in m.TOLERANCES],
    }


def compare(tag: str, metrics: dict, scope: str | None = None):
    """Choose by training loss. Score that same pair on validation."""
    members = signatures.parse_key(tag)

    def value(s, k):
        item = metrics[s][k]
        if item["warnings"] or item["nmse"] is None:
            return None
        return item["targets"][scope] if scope is not None else item["nmse"]

    if any(value("train", k) is None for side in members for k in side):
        return {"issue": "training_failure"}
    selected = [min(side, key=lambda k: (value("train", k), k)) for side in members]
    result = {"issue": None, "selected": selected}

    def rank(vs):
        if None in vs:
            return {"nmse": vs, "best": None, "practical": None}
        a, b = vs
        return {
            "nmse": vs,
            "best": "left" if a < b else "right" if a > b else "same",
            "practical": "same"
            if abs(a - b) <= search.band(a, b)
            else ("left" if a < b else "right"),
        }

    for split in evaluate.SPLITS:
        result[split] = rank([value(split, k) for k in selected])
    # This last comparison describes a lower envelope, never a selection.
    if all(value("val", k) is not None for side in members for k in side):
        result["best_in_set_on_val"] = rank(
            [min(value("val", k) for k in side) for side in members]
        )
    return result


def panel(route, task, chosen, available, rows):
    channel = route["role"]["recipient"]
    metrics = {}
    details = {tag: {} for tag in chosen}
    extra = {}
    for split in evaluate.SPLITS:
        public, models = available[split]
        context = selection.make_menu(route, task, public)
        metrics[split] = {
            k: evaluate.forecasts(task, models[k]["fitted"], rows[split])
            for k in signatures.OPERATORS
        }
        y = models[composition.FAMILY]["fitted"]["curves"]
        extra[split] = [ev[context[1]] for ev in y] if y else None
        for tag, request in chosen.items():
            result = scores(context, tag, request, models, rows[split], channel)
            if (
                split == "train"
                and not request["issue"]
                and (
                    result["higher"] != request["higher"]
                    or abs(result["separation"] - request["margin"]) > 1e-9
                )
            ):
                raise ValueError("Changed measurement")
            details[tag][split] = result
    for tag, rec in details.items():
        rec["all_targets"] = compare(tag, metrics)
        rec["recipient"] = compare(tag, metrics, channel)
    return {"metrics": metrics, "pairs": details}, extra


def count(book: dict, results: dict) -> dict:
    out = {}
    for cohort in ("frozen", "earlier", "combined"):
        panels = {
            k: v
            for k, v in results.items()
            if cohort == "combined" or v["extra"] == (cohort == "earlier")
        }
        tags = {book["mapping"][k] for k in panels}
        out[cohort] = {}
        for mode in ("primary", "direct", "either", "complete"):
            summaries = Counter()
            marked = {}
            for qid in tags:
                for v in book["prompts"][qid]:
                    if mode == "complete" or mode not in (v["mode"], "either"):
                        continue
                    status = v["check"]
                    summaries[status["status"]] += 1
                    if status["status"] == "distinct":
                        marked.setdefault(qid, set()).add(status["tag"])
            rows = []
            for k, v in panels.items():
                tags_ = (
                    signatures.all_pairs()
                    if mode == "complete"
                    else sorted(marked.get(book["mapping"][k], set()))
                )
                rows.extend(v["pairs"][tag] for tag in tags_)
            labels = {}
            for s in evaluate.SPLITS:
                labels[s] = dict(Counter(r[s]["issue"] or r[s]["match"] for r in rows))
            explicit = [r for r in rows if r["train"].get("match") in ("left", "right")]

            def agreement(r, target):
                v = r[target].get("val", {}).get("practical")
                if not v or v == "same":
                    return v or "unavailable"
                return "agree" if r["train"]["match"] == v else "disagree"

            out[cohort][mode] = {
                "status": dict(summaries),
                "roles": len(tags),
                "proposals": sum(summaries.values()),
                "prompt_pairs": sum(map(len, marked.values()))
                if mode != "complete"
                else None,
                "route_pairs": len(rows),
                "routes": len(panels),
                "covered": sum(
                    1
                    for k in panels
                    if mode == "complete" or book["mapping"][k] in marked
                ),
                "stable_direction": sum(
                    r["train"].get("higher") in ("left", "right")
                    and r["train"]["higher"] == r["val"].get("higher")
                    for r in rows
                ),
                **labels,
                "heldout": {
                    k: dict(Counter(agreement(row, k) for row in explicit))
                    for k in ("all_targets", "recipient")
                },
            }
    return out


def run(folder: Path, decision_id: str, primary_id: str):
    """Verify both independent sets of choices before handling development outcomes."""
    decisions = challenge.verify(folder, decision_id)
    choices, issued, _, _ = evaluate.read(folder, primary_id)
    method, base, routes, sets, _, _ = evaluate.load(folder, choices, issued)
    if decisions["design"] != base["design"] or decisions["fits"] != base["fits"]:
        raise ValueError("Incompatible comparison")
    data = composition.read(
        folder,
        decisions["extra"],
        decisions["fits"],
        routes,
        sets["val"][0][ids.DIGEST],
    )
    replies = ids.read(folder / "first_responses.json", decisions["responses"])[
        "records"
    ]
    book = {
        "refs": {
            "choices": decision_id,
            "primary": primary_id,
            "responses": decisions["responses"],
            "plan": decisions["plan"],
            "extra": decisions["extra"],
            "code": ids.sha(Path(__file__)),
        },
        "mapping": decisions["mapping"],
        "prompts": {
            tag: [
                r | {"check": a}
                for r, a in zip(group, decisions["attempts"][tag], strict=True)
            ]
            for tag, group in replies.items()
        },
    }
    obs = {
        s: evaluate.observations(method, s, idx, pub)
        for s, (idx, pub, _) in sets.items()
    }
    results = {}
    traces = {}
    for k, r in routes.items():
        available = {
            s: (sets[s][1], sets[s][2][k] | {composition.FAMILY: data[s][k]})
            for s in sets
        }
        task = method["tasks"][r["case"]]
        values = {s: obs[s][r["case"]] for s in sets}
        rec, curves = panel(r, task, decisions["choices"][k], available, values)
        results[k] = rec | {
            "extra": bool(r["extra"]),
            "fit": data["train"][k]["optimum"],
        }
        traces[k] = curves
    book.update({"counts": count(book, results), "results": results})
    dest = folder / "review"
    with _lock(dest):
        curves = ids.write(
            dest / "combination.json", {"refs": book["refs"], "traces": traces}
        )
        return ids.write(
            dest / "hypotheses.json", book | {"curves": curves[ids.DIGEST]}
        )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("decisions")
    cli.add_argument("primary_score")
    a = cli.parse_args()
    print(run(a.folder, a.decisions, a.primary_score))
