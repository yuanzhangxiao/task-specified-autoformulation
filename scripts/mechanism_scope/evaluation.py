"""Lock the training choices and reuse the unchanged public forecast interface."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_construction import deploy, training
from scripts.process_evidence import serve, verification
from scripts.route_replay import api

from . import comparison, refit, review


def decisions(src: training.Sources, pin: str):
    """Load decisions that were reproduced in reverse order."""
    directory = src.root / "selected"
    ids.read(directory / "replay.json", ids.content_hash({"selection": pin}))
    book = ids.read(directory / "manifest.json", pin)
    recipe = ids.read(directory / "plan.json", book["plan"])
    if ids.content_hash(comparison.protocol(recipe["public"])) != book["plan"]:
        raise ValueError("Selection method changed")
    public = ids.read(src.root / "obligations.json", recipe["public"])
    index, briefs, parents = src.original.load()
    expected = training.full_entries(index["tasks"], briefs)
    training_book = ids.read(src.root / "training/manifest.json", refit.MATCHED)[
        "tasks"
    ]
    if (
        sorted(book["tasks"]) != expected
        or book["tasks"].keys() != training_book.keys()
    ):
        raise ValueError("Incomplete study")
    out = {}
    for k in expected:
        code = k.split("/")[0]
        b = briefs[code]
        item = ids.read(directory / k / "selection.json", book["tasks"][k])
        if (
            item["key"] != k
            or item["plan"] != book["plan"]
            or item["parent"] != parents[k]["parent"]
            or item["scope"] != public["tasks"][code]
            or item["training"] != training_book[k]["input"]
            or item["public"] != b.task.model_dump(mode="json")
            or item["packet"] != index["tasks"][k]["intake"]
            or any(
                g + "/primary" not in item["choices"]
                for g in (*comparison.GROUPS, *comparison.PREVIOUS)
            )
        ):
            raise ValueError("Mismatched public task, model or comparison")
        out[k] = (b, item)
    return out


def registration(src, pin, models):
    parent = serve.registration(src, pin, models)
    return parent | {
        "runtime": ids.content_hash([ids.sha(Path(__file__)), parent["runtime"]]),
        "primary": comparison.PRIMARY,
    }


def freeze(src: training.Sources, pin: str):
    return ids.write(
        src.root / "lock.json", registration(src, pin, decisions(src, pin))
    )[ids.DIGEST]


def inputs(src, lock, requests):
    """Verify input-only schedules for all events before producing any predictions."""
    meta = ids.read(src.root / "lock.json", lock)
    models = decisions(src, meta["selection"])
    if ids.content_hash(registration(src, meta["selection"], models)) != lock:
        raise ValueError("Changed forecast runtime")
    ask = src.root / "requests"
    tickets = ids.read(ask / "manifest.json", requests)
    if tickets["lock"] != lock or tickets["tasks"].keys() != models.keys():
        raise ValueError("Incomplete forecast requests")
    batch = {}
    for k, (b, item) in models.items():
        q = ids.read(ask / k / "questions.json", tickets["tasks"][k])
        ids.exact(q, {ids.DIGEST, "key", "lock", "request"})
        if q["key"] != k or q["lock"] != lock:
            raise ValueError("Different forecast assignment")
        deploy.check_questions(b, item["packet"], q["request"])
        batch[k] = q
    return models, batch


def run_batch(src, key, b, item, request, reverse):
    """The selected model cannot access a future measurement."""
    results = {}
    for row in sorted(request["batch"], key=lambda r: r["slot"], reverse=reverse):
        q = row["schedule"]
        (parent,) = api.predict_public(
            src.original.replay / "parents" / key, item["parent"], [q]
        )
        results[row["slot"]] = serve.answer(b, item, q, parent)
    return results


def predict(src: training.Sources, lock: str, requests: str, *, reverse=False):
    models, batch = inputs(src, lock, requests)
    out = src.root / "predictions"
    if reverse and not (out / "manifest.json").exists():
        raise ValueError("First pass missing")
    with _lock(out):
        receipts = {}
        for k in sorted(models, reverse=reverse):
            b, item = models[k]
            responses = run_batch(src, k, b, item, batch[k]["request"], reverse)
            row = {
                "key": k,
                "lock": lock,
                "request": batch[k][ids.DIGEST],
                "responses": responses,
            }
            receipts[k] = ids.write(out / k / "curves.json", locks.plain(row))[
                ids.DIGEST
            ]
            print(k[:5], len(responses), flush=True)
        if inputs(src, lock, requests)[1] != batch:
            raise ValueError("Changed schedules during serving")
        result = ids.write(
            out / "manifest.json",
            {"lock": lock, "request": requests, "tasks": receipts},
        )[ids.DIGEST]
        if reverse:
            ids.write(out / "replay.json", {"lock": lock, "predictions": result})
        return result


def check(src: training.Sources, predictions: str):
    """Reintegrate each distinct reported ODE using the separate DOP853 solver."""
    root = src.root
    book = ids.read(root / "predictions/manifest.json", predictions)
    ids.read(
        root / "predictions/replay.json",
        ids.content_hash({"lock": book["lock"], "predictions": predictions}),
    )
    models, batch = inputs(src, book["lock"], book["request"])
    if models.keys() != book["tasks"].keys():
        raise ValueError("Incomplete response ledger")
    folder = root / "independent"
    tasks = {}
    for k, (b, item) in models.items():
        answer = ids.read(root / "predictions" / k / "curves.json", book["tasks"][k])
        ticket = batch[k]
        if (
            answer["key"] != k
            or answer["request"] != ticket[ids.DIGEST]
            or answer["lock"] != book["lock"]
        ):
            raise ValueError("Unpaired questions and answers")
        events = {
            r["slot"]: verification.compare_event(
                b, item, r["schedule"], answer["responses"][r["slot"]]
            )
            for r in ticket["request"]["batch"]
        }
        if events.keys() != answer["responses"].keys():
            raise ValueError("Mismatched responses")
        tasks[k] = ids.write(
            folder / k / "check.json",
            {"predictions": predictions, "key": k, "events": events},
        )[ids.DIGEST]
        print(k[:5], len(events), flush=True)
    return ids.write(
        folder / "manifest.json",
        {
            "predictions": predictions,
            "tasks": tasks,
            "code": ids.sha(Path(__file__)),
            "verification": ids.sha(Path(verification.__file__)),
            "solver": ids.sha(Path(verification.reintegrate.__file__)),
        },
    )[ids.DIGEST]


def extra(src, pin):
    assignments = decisions(src, pin)
    phase = {}
    for k, (b, item) in assignments.items():
        choices = {
            name: x for name, x in item["choices"].items() if name.endswith("/primary")
        }
        phase[k] = (b, item | {"choices": choices})
    return review.anonymize(src, src.root / "followup", phase)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "predict", "check", "review"))
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("--requests")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    src = training.Sources.at(a.base, a.root)
    if a.mode == "predict" and a.requests:
        print(predict(src, a.pin, a.requests, reverse=a.reverse))
    elif a.requests or a.reverse or a.mode == "predict":
        p.error("Predict requires requests, and only prediction accepts schedules")
    else:
        print({"freeze": freeze, "review": extra, "check": check}[a.mode](src, a.pin))
