"""Lock training choices before requesting schedules and issuing trajectories."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.graph_release.release import read_json
from scripts.joint_construction import deploy, training
from scripts.process_evidence import serve
from scripts.route_replay import api

from . import choices, experiment, guard, panels

MAIN = "joint/feedback/forecast"
EVALUATOR = Path(deploy.__file__).with_name("validation_packet.py")


def method() -> str:
    return ids.content_hash(
        [
            ids.sha(Path(choices.__file__)),
            ids.sha(Path(guard.__file__)),
            ids.sha(Path(__file__)),
            api.identity(),
            ids.sha(EVALUATOR),
        ]
    )


def combine(mark: str, data: dict, parent: str, settings: dict) -> dict:
    """Consolidate fitted vectors only when the entire mathematical record agrees."""
    if set(data) != set(panels.PANELS):
        raise ValueError("Incomplete controls")
    combined = {
        "key": mark,
        "settings": settings,
        "parent": parent,
        "choices": {},
        "decisions": {},
        "records": {},
    }
    for panel, (p, selection) in sorted(data.items()):
        if panel != p["panel"] or mark != p["code"] + "/full":
            raise ValueError("Different public task")
        for key in ("packet", "files", "reading", "covered"):
            v = p["token" if key == "packet" else key]
            if combined.setdefault(key, v) != v:
                raise ValueError("Different public evidence")
        for k in ("choices", "decisions"):
            for label, rec in selection[k].items():
                if not label.startswith(panel + "/") or label in combined[k]:
                    raise ValueError("Unexpected selection")
                combined[k][label] = rec
        for code, rec in selection["records"].items():
            if (
                code != "fit-" + ids.content_hash(rec)
                or combined["records"].setdefault(code, rec) != rec
            ):
                raise ValueError("Ambiguous curve")
    needed = {v["key"] for v in combined["choices"].values()} - {"parent"}
    if needed != combined["records"].keys() or MAIN not in combined["choices"]:
        raise ValueError("Missing or unused forecast")
    return locks.plain(combined)


def registry(root: Path, book: dict):
    """Bind each forecast to the identical expansion training files and scales."""
    pilot = training.Sources.at(root.parent, root).original.pilot
    meta = read_json(pilot / "intake.json")["packets"]
    out = {}
    for k, item in book.items():
        pkt = item["packet"]
        m = meta[pkt]
        if m["files"] != item["files"] or any(
            ids.sha(pilot / "intake" / pkt / n) != h for n, h in item["files"].items()
        ):
            raise ValueError("Different development training data")
        out[k] = {
            **m,
            "packet": pkt,
            "selection": item[ids.DIGEST],
            "scales": item["settings"]["sd"],
            "choices": sorted(item["choices"]),
        }
    return out


def freeze(
    root: Path, pin: str, reverse: bool = False, supplement: str | None = None
) -> str:
    """No observations from new schedules can enter these decisions."""
    base = root.parent
    index, parents, tasks = experiment.read(root, pin)
    follow = guard.load(root, index, pin, supplement) if supplement else None
    sources = training.Sources.at(base, root).original
    _, _, prior = sources.load()
    roster = {v["code"] + "/full" for v in parents.values()}
    if len(roster) * len(panels.PANELS) != len(parents):
        raise ValueError("Different roster sizes")
    path = root / "development"
    runtime = method()
    book = {}
    for key in sorted(roster, reverse=reverse):
        batch = {}
        for k, info in sorted(parents.items(), reverse=reverse):
            if info["code"] + "/full" != key:
                continue
            p, summary = choices.decide(root, index, k, info, tasks[k], reverse, follow)
            batch[p["panel"]] = (p, summary)
        t, _ = panels.intake(base, batch["joint"][0])
        record = combine(key, batch, prior[key]["parent"], t.data.info)
        book[key] = ids.write(
            path / "selections" / key / "choices.json",
            {"training": pin, "supplement": supplement, "runtime": runtime, **record},
        )
        print(key, len(record["choices"]), len(record["records"]), flush=True)
    if method() != runtime:
        raise ValueError("Runtime changed")
    tag = ids.write(
        path / "lock.json",
        {
            "selection": pin,
            "supplement": supplement,
            "tasks": registry(root, book),
            "runtime": runtime,
            "primary": MAIN,
            "fallback": ["common_parent", "persistence"],
            "evaluator": ids.sha(EVALUATOR),
            "phase": deploy.SEMANTICS,
            "events": deploy.EVENTS,
        },
    )[ids.DIGEST]
    if reverse:
        ids.write(path / "reversed.json", {"lock": tag})
    return tag


def assigned(root: Path, pin: str):
    folder = root / "development"
    book = ids.read(folder / "lock.json", pin)
    ids.read(folder / "reversed.json", ids.content_hash({"lock": pin}))
    if (
        book["runtime"] != method()
        or book["phase"] != deploy.SEMANTICS
        or book["evaluator"] != ids.sha(EVALUATOR)
        or book["events"] != deploy.EVENTS
    ):
        raise ValueError("Changed registered methods")
    fitted = {}
    for k, v in book["tasks"].items():
        item = ids.read(folder / "selections" / k / "choices.json", v["selection"])
        if (
            item["key"] != k
            or item["training"] != book["selection"]
            or item["supplement"] != book["supplement"]
            or item["runtime"] != book["runtime"]
        ):
            raise ValueError("Different training lock")
        fitted[k] = item
    if registry(root, fitted) != book["tasks"]:
        raise ValueError("Different forecast choices")
    return book, fitted


def questions(folder: Path, lock: str, pin: str, items: dict, briefs: dict):
    """Reject the entire batch before using a malformed or unblinded request."""
    tickets = ids.read(folder / "manifest.json", pin)
    if tickets["lock"] != lock or tickets["tasks"].keys() != items.keys():
        raise ValueError("Different tasks or lock")
    batch = {}
    for k, item in items.items():
        r = ids.read(folder / k / "questions.json", tickets["tasks"][k])
        ids.exact(r, {ids.DIGEST, "key", "request", "lock"})
        if r["key"] != k or r["lock"] != lock:
            raise ValueError("Different request")
        deploy.check_questions(briefs[k.split("/")[0]], item["packet"], r["request"])
        batch[k] = r
    return batch


def predict(root: Path, pin: str, ticket: str, reverse=False) -> str:
    """Only event times, external signals and initial observations enter simulation."""
    folder = root / "development"
    book, items = assigned(root, pin)
    src = training.Sources.at(root.parent, root).original
    _, briefs, _ = src.load()
    batch = questions(folder / "requests", pin, ticket, items, briefs)
    out = folder / "predictions"
    results = {}
    for k in sorted(items, reverse=reverse):
        b = briefs[k.split("/")[0]]
        item = items[k]
        answers = {}
        for row in sorted(
            batch[k]["request"]["batch"], key=lambda x: x["slot"], reverse=reverse
        ):
            q = row["schedule"]
            (backup,) = api.predict_public(
                src.replay / "parents" / k, item["parent"], [q]
            )
            answers[row["slot"]] = serve.answer(b, item, q, backup)
        results[k] = ids.write(
            out / k / "curves.json",
            locks.plain(
                {
                    "key": k,
                    "lock": pin,
                    "request": batch[k][ids.DIGEST],
                    "responses": answers,
                }
            ),
        )[ids.DIGEST]
        print(k, len(answers), flush=True)
    if method() != book["runtime"]:
        raise ValueError("Different prediction runtime")
    tag = ids.write(
        out / "manifest.json", {"lock": pin, "request": ticket, "tasks": results}
    )[ids.DIGEST]
    if reverse:
        ids.write(out / "replay.json", {"lock": pin, "predictions": tag})
    return tag


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "predict"))
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    parser.add_argument("--requests")
    parser.add_argument("--supplement")
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    if bool(a.requests) != (a.mode == "predict"):
        parser.error("Provide requests only when issuing forecasts")
    with _lock(a.root / "development"):
        if a.mode == "freeze":
            print(freeze(a.root, a.pin, a.verify, a.supplement))
        else:
            print(predict(a.root, a.pin, a.requests, a.verify))


if __name__ == "__main__":
    cli()
