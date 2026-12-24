"""Assemble verified benchmark evidence for the offline review and analysis tables."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import evaluate, lock, nearby, robust, selection, strength, tally
from . import measurement as m


def experiments(choices: dict, answers: dict) -> dict:
    """Retain each unique question, the literal final answer and its isolated check."""
    return {
        tag: {
            "rival": packet["rival"],
            "role": packet["role"],
            "attempts": {
                mode: [
                    answer | {"isolated": result}
                    for answer, result in zip(answers[mode][tag], records, strict=True)
                ]
                for mode, records in packet["controls"].items()
            },
        }
        for tag, packet in choices["replies"].items()
    }


def protected(context, models, rules, rows, recipient: str):
    """Score preselected alternatives without allowing validation-time switches."""
    menu, _, sd = context
    out = {}
    for rival, items in rules.items():
        tests = selection.tests_for(context, models, rival, "fitted")
        out[rival] = {}
        for policy, choice in items.items():
            requested = choice["protected"].get("test")
            design = m.Test(**requested) if requested else None
            rec = m.result(menu, design, tests)
            out[rival][policy] = evaluate.measure(menu, rec, rows, recipient, sd)
    return out


def trajectories(r: dict, rows: list, models: dict):
    """Store only the observed channel being compared and its simulations."""
    recipient = r["role"]["recipient"]
    tag = r["item"]["target"]
    return [
        {
            "id": row["trajectory_id"],
            "time": row["time"],
            "truth": row["targets"][recipient],
            "inputs": row["inputs"],
            "predictions": {
                phase: {
                    kind: rec[phase]["curves"][i][tag] if rec[phase]["curves"] else None
                    for kind, rec in models.items()
                }
                for phase in selection.PHASES
            },
        }
        for i, row in enumerate(rows)
    ]


def witnesses(scores: dict, diagnostics: dict, sd: float):
    """Bound only selected tests, without qualifying fit-independent family claims."""
    out = {}
    for rival, item in scores["contrasts"]["fitted"].items():
        out[rival] = {}
        for label, row in item["choices"].items():
            if row["issue"]:
                continue
            res = nearby.bounds(diagnostics, row["location"], rival, sd)
            if not res["issue"]:
                central = (row["single"] - row["rival"]) / sd
                if (
                    not res["low"]["signed_gap"] - 1e-9
                    <= central
                    <= res["high"]["signed_gap"] + 1e-9
                ):
                    raise ValueError("Center outside scan")
            out[rival][label] = res
    return out


def profile(p: dict):
    return [
        {k: row[k] for k in ("strength", "nmse", "warnings")}
        | {
            "fit_status": row["optimum"]["status"],
            "winner": row == p["best"],
            "calls": row["optimum"]["calls"],
        }
        for row in p["curve"]
    ]


def inspect(
    folder: Path, scores_pin: str, near_pin: str, protect_pin: str, strength_pin: str
):
    """Authenticate mandatory pre-score commitments before reading any curves."""
    decisions, issued, expected, scores = evaluate.read(folder, scores_pin)
    if expected != protect_pin:
        raise ValueError("Different sensitivity analysis")
    method, choices, routes, sets, train, held = evaluate.load(
        folder, decisions, issued
    )
    if any(part.keys() != routes.keys() for part in scores.values()):
        raise ValueError("Scoring roster changed")
    record = ids.read(folder / "protected.json", protect_pin)
    recheck = robust.prepare(folder, choices, near_pin, method, train, routes)
    if record != recheck | {ids.DIGEST: protect_pin}:
        raise ValueError("Changed sensitivity choices")
    answers = lock.receipts(folder, choices["design"], choices["answers"])
    scan = nearby.read(folder, near_pin, choices["fits"], train)
    sat = strength.read(folder, strength_pin, choices["fits"], train)
    index = {
        "scores": scores_pin,
        "choices": decisions,
        "issued": issued,
        "fits": choices["fits"],
        "design": choices["design"],
        **choices["answers"],
        "frozen": method[ids.DIGEST],
        "strength": strength_pin,
        "nearby": near_pin,
        "robust": protect_pin,
    }
    book = {
        "refs": index,
        "questions": experiments(choices, answers),
        "panels": {},
        "tolerances": list(m.TOLERANCES),
        "primary": m.PRIMARY,
    }
    observed = {
        s: evaluate.observations(method, s, idx, public)
        for s, (idx, public, _) in sets.items()
    }
    plots = {}
    for k, r in routes.items():
        name = r["case"]
        task = method["tasks"][name]
        channel = r["role"]["recipient"]
        sd = task["scales"][channel]
        directions = record["analysis"][k]
        members = {s: rows[k] for s, rows in scores.items()}
        rec, training = train[k]
        panels = {}
        plots[k] = {}
        for split, (_, public, models) in sets.items():
            rows = observed[split][name]
            context = selection.make_menu(r, task, public)
            panels[split] = protected(context, models[k], directions, rows, channel)
            plots[k][split] = trajectories(r, rows, models[k])
        book["panels"][k] = {
            "name": name,
            "unit": next(
                c["unit"]
                for c in task["binding"]["formal"]["channels"]
                if c["name"] == channel
            ),
            "panel": task["panel"],
            "sd": sd,
            "document": r["document"],
            "role": r["role"],
            "item": r["item"],
            "extra": bool(r["extra"]),
            "questions": choices["mapping"][k],
            "calibration": rec["calibration"],
            "estimates": {kind: v["optimum"] for kind, v in training.items()},
            "equivalence": {"train": rec["controls"], "val": held[k]["controls"]},
            "original_gap": held[k]["reference_gap"],
            "scores": members,
            "profile": profile(sat[k]),
            "grid_sizes": {
                kind: len(a) - 1 for kind, a in scan[k].items() if kind != "windows"
            },
            "witnesses": witnesses(members["train"], scan[k], sd),
            "sensitivity": directions,
            "replay": panels,
        }
    book["counts"] = tally.totals(book)
    return book, plots


def build(
    folder: Path, scores: str, nearby_pin: str, robust_pin: str, profile_pin: str
) -> str:
    root = folder / "review"
    with _lock(root):
        book, plots = inspect(folder, scores, nearby_pin, robust_pin, profile_pin)
        chart = ids.write(root / "traces.json", {"refs": book["refs"], "curves": plots})
        result = ids.write(
            root / "data.json",
            book
            | {
                "curves": chart[ids.DIGEST],
                "implementation": [
                    ids.sha(Path(__file__)),
                    ids.sha(Path(tally.__file__)),
                ],
            },
        )
        return result[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("scores")
    cli.add_argument("near")
    cli.add_argument("protected")
    cli.add_argument("strength")
    a = cli.parse_args()
    print(build(a.folder, a.scores, a.near, a.protected, a.strength))
