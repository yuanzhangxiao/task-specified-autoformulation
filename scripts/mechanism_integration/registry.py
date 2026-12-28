"""Pair an already locked selection with blinded development requests."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.graph_release.release import read_json
from scripts.joint_construction import deploy
from scripts.joint_construction import validation_packet as evaluator
from scripts.model_discovery import forecast, pipeline

from . import pools, prepare

POLICIES = ("initial", "refit", pipeline.MAIN)
CHOICES = tuple(sorted(f"{m}/{v}" for m in prepare.CONDITIONS for v in POLICIES))


def runtime() -> str:
    paths = [
        Path(p)
        for p in (
            __file__,
            forecast.__file__,
            deploy.pilot_check.__file__,
            pools.__file__,
            prepare.__file__,
        )
    ]
    return ids.content_hash([pipeline.sources(), [ids.sha(p) for p in paths]])


def models(root: Path, pin: str) -> tuple[dict, dict]:
    """Authenticate both conditions and exclude any changed eligibility or budget."""
    training = root / "training"
    study = ids.read(training / "lock.json", pin)
    public = root / "entry"
    cases = prepare.roster(public, study["manifest"])
    book = study["cases"]
    if (
        study["coordinator"] != ids.sha(Path(pools.__file__))
        or set(book) != set(prepare.CONDITIONS)
        or any(set(v) != set(cases) for v in book.values())
    ):
        raise ValueError("Missing or changed training decisions")
    items = {}
    for key, case in cases.items():
        task = {}
        for mode in prepare.CONDITIONS:
            path = pools.location(training, mode, key)
            p, _ = prepare.paths(public, key, mode)
            t, rec = forecast.model(p, path, book[mode][key])
            used = rec["strategies"]
            if (
                rec["inputs"] != case["conditions"][mode]
                or (
                    rec["primary"]
                    and (
                        set(used) != set(POLICIES)
                        or used[pipeline.MAIN]["method"] != "static"
                        or used["refit"]["charged"] != used[pipeline.MAIN]["charged"]
                    )
                )
                or rec["charged"] > 40
            ):
                raise ValueError("Unmatched policies or training inputs")
            task[mode] = rec
        items[case["prompt"] + "/full"] = (key, t, task)
    if len(items) != len(cases):
        raise ValueError("Non-unique prompt")
    return cases, items


def freeze(root: Path, pin: str, pilot: Path) -> str:
    """No request schedules or validation targets enter the training registry."""
    roster, items = models(root, pin)
    intake = read_json(pilot / "intake.json")["packets"]
    tasks = {}
    for k, (key, t, task) in items.items():
        meta = intake[key]
        if roster[key]["system"] != meta["system"] or any(
            rec["inputs"]["training"] != meta["files"] for rec in task.values()
        ):
            raise ValueError("Different pilot packet")
        tasks[k] = {
            **meta,
            "packet": key,
            "choices": list(CHOICES),
            "scales": t.data.info["sd"],
            "selections": {name: v[ids.DIGEST] for name, v in task.items()},
        }
    return ids.write(
        root / "development/lock.json",
        {
            "selection": pin,
            "tasks": tasks,
            "phase": deploy.SEMANTICS,
            "events": evaluator.EVENTS,
            "evaluator": ids.sha(Path(evaluator.__file__)),
            "runtime": runtime(),
            "primary": "hybrid/" + pipeline.MAIN,
            "fallback": ["persistence"],
        },
    )[ids.DIGEST]


def predict(root: Path, pin: str, ticket: str, *, reverse: bool = False) -> str:
    folder = root / "development"
    frozen = ids.read(folder / "lock.json", pin)
    _, items = models(root, frozen["selection"])
    requests = ids.read(folder / "requests/manifest.json", ticket)
    if (
        frozen["runtime"] != runtime()
        or set(frozen["tasks"]) != set(items)
        or set(requests["tasks"]) != set(items)
        or requests["lock"] != pin
    ):
        raise ValueError("Invalid request or model manifest")
    output = folder / "predictions"
    done = {}
    with _lock(output):
        for k in sorted(items, reverse=reverse):
            token, t, task = items[k]
            q = ids.read(
                folder / "requests" / k / "questions.json", requests["tasks"][k]
            )
            if (
                q["lock"] != pin
                or q["key"] != k
                or frozen["tasks"][k]["selections"]
                != {n: v[ids.DIGEST] for n, v in task.items()}
            ):
                raise ValueError("Different task or selection")
            batch = forecast.validate(t.brief, token, q["request"])
            if len(batch) != evaluator.EVENTS:
                raise ValueError("Different development event count")
            responses = {}
            for slot in sorted(batch, reverse=reverse):
                schedule = batch[slot]
                values = {}
                for label in sorted(CHOICES, reverse=reverse):
                    mode, policy = label.split("/")
                    values[label] = forecast.answer(
                        t.brief, task[mode], schedule, policy
                    )
                responses[slot] = {
                    "design": ids.content_hash(schedule),
                    "forecasts": values,
                }
            evaluator.check_predictions(q["request"], responses, list(CHOICES))
            payload = {
                "lock": pin,
                "key": k,
                "request": q[ids.DIGEST],
                "responses": responses,
            }
            done[k] = ids.write(output / k / "curves.json", locks.plain(payload))[
                ids.DIGEST
            ]
        if runtime() != frozen["runtime"]:
            raise ValueError("Prediction code changed")
        tag = ids.write(
            output / "manifest.json", {"lock": pin, "request": ticket, "tasks": done}
        )[ids.DIGEST]
        if reverse:
            ids.write(output / "replay.json", {"lock": pin, "predictions": tag})
        return tag


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="mode", required=True)
    for action in ("freeze", "predict"):
        p = actions.add_parser(action)
        p.add_argument("root", type=Path)
        p.add_argument("pin")
        if action == "freeze":
            p.add_argument("pilot", type=Path)
        else:
            p.add_argument("ticket")
            p.add_argument("--reverse", action="store_true")
    a = vars(cli.parse_args())
    print((freeze if a.pop("mode") == "freeze" else predict)(**a))
