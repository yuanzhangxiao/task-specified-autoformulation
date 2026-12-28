"""Validate the broad control and its exact reference on identical schedules.

The old allocation study remains source-pinned. This adapter keeps the same
public release interface and matches the charged work including zero-budget stops.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.joint_construction import validation_packet as evaluator
from scripts.model_discovery import forecast
from scripts.verification_feedback import revise

from . import extend, pools, prepare, registry, specificity

CHOICES = tuple(
    sorted(f"{m}/{k}" for m in prepare.CONDITIONS for k in ("broad", "specific"))
)


def runtime() -> str:
    return ids.content_hash(
        [registry.runtime(), specificity.runtime(), ids.sha(Path(__file__))]
    )


def assemble(
    root: Path, pin: str, previous: str, *, reverse=False
) -> tuple[dict, dict]:
    """Bind the campaign to every training choice, before taking requests."""
    base = root / "specificity"
    study = ids.read(base / "lock.json", pin)
    original = ids.read(root / "development/lock.json", previous)
    plan = ids.read(base / "plan.json", study["plan"])
    if (
        plan["code"] != specificity.runtime()
        or plan["config"] != {"training": study["selection"]}
        or study["selection"] != original["selection"]
        or original["runtime"] != registry.runtime()
        or original["evaluator"] != ids.sha(Path(evaluator.__file__))
    ):
        raise ValueError("Unmatched second-search plan")
    roster, items = registry.models(root, study["selection"])
    if (
        original["tasks"].keys() != items.keys()
        or set(study["cases"]) != set(prepare.CONDITIONS)
        or any(group.keys() != roster.keys() for group in study["cases"].values())
    ):
        raise ValueError("Different population")
    tasks = {}
    models = {}
    for key in sorted(items, reverse=reverse):
        name, t, case = items[key]
        old = original["tasks"][key]
        if old["packet"] != name or old["scales"] != t.data.info["sd"]:
            raise ValueError("Different packet")
        seals = {}
        source = {}
        for mode in sorted(case, reverse=reverse):
            record = case[mode]
            seals[mode] = study["cases"][mode][name]
            entry = ids.read(
                pools.location(base, mode, name) / "result.json", seals[mode]
            )
            first = record["strategies"]["initial"]
            matched = record["strategies"]["revision"]
            if (
                entry["packet"] != name
                or entry["mode"] != mode
                or record[ids.DIGEST] != entry["original"]
                or entry["original"] != old["selections"][mode]
                or entry["basis"] != first["last"]
                or entry["plan"] != study["plan"]
                or entry["decision"]["charged"] != matched["charged"]
                or matched["charged"] != extend.CHARGE * entry["triggered"]
                or entry["triggered"] != (matched["action"] == "construct")
                or not entry["decision"]["changes"]["protected"]
            ):
                raise ValueError("Different incumbent")
            source[mode] = {
                "settings": record["settings"],
                "primary": "specific",
                "strategies": {"specific": matched, "broad": entry["decision"]},
            }
        tasks[key] = old | {"choices": list(CHOICES), "selections": seals}
        models[key] = (name, t.brief, source)
    book = {k: original[k] for k in ("phase", "events", "fallback", "evaluator")}
    return book | {
        "tasks": tasks,
        "selection": pin,
        "parent": previous,
        "runtime": runtime(),
    }, models


def freeze(root: Path, pin: str, previous: str, *, reverse=False) -> str:
    dest = root / "specificity/development"
    with _lock(dest):
        meta, _ = assemble(root, pin, previous, reverse=reverse)
        tag = revise.record(dest, "lock", meta, reverse)
        if reverse:
            ids.write(dest / "reversed.json", {"lock": tag})
        return tag


def predict(root: Path, pin: str, ticket: str, *, reverse=False) -> str:
    """Build paired full curves on the same blinded schedules in both orders."""
    base = root / "specificity/development"
    book = ids.read(base / "lock.json", pin)
    meta, models = assemble(root, book["selection"], book["parent"], reverse=reverse)
    req = ids.read(base / "requests/manifest.json", ticket)
    if (
        ids.content_hash(meta) != pin
        or req["lock"] != pin
        or req["tasks"].keys() != models.keys()
    ):
        raise ValueError("Different models or requests")
    output = base / "predictions"
    done = {}
    with _lock(output):
        for k, (packet, brief, case) in models.items():
            tag = req["tasks"][k]
            raw = ids.read(base / "requests" / k / "questions.json", tag)
            if raw["lock"] != pin or raw["key"] != k:
                raise ValueError("Switched question")
            batch = forecast.validate(brief, packet, raw["request"])
            responses = {}
            for slot in sorted(batch, reverse=reverse):
                q = batch[slot]
                rows = {}
                for name in sorted(CHOICES, reverse=reverse):
                    m, policy = name.split("/")
                    rows[name] = forecast.answer(brief, case[m], q, policy)
                responses[slot] = {"design": ids.content_hash(q), "forecasts": rows}
            evaluator.check_predictions(raw["request"], responses, list(CHOICES))
            done[k] = revise.record(
                output / k,
                "curves",
                {"lock": pin, "key": k, "request": tag, "responses": responses},
                reverse,
            )
        if book["runtime"] != runtime():
            raise ValueError("Different runtime")
        stamp = revise.record(
            output, "manifest", {"lock": pin, "request": ticket, "tasks": done}, reverse
        )
        if reverse:
            ids.write(output / "replay.json", {"lock": pin, "predictions": stamp})
        return stamp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="mode", required=True)
    for mode in ("freeze", "predict"):
        p = actions.add_parser(mode)
        p.add_argument("root", type=Path)
        p.add_argument("pin")
        p.add_argument("previous" if mode == "freeze" else "ticket")
        p.add_argument("--reverse", action="store_true")
    args = vars(parser.parse_args())
    print((freeze if args.pop("mode") == "freeze" else predict)(**args))
