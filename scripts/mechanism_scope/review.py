"""Independent evaluation on anonymized equations, including near misses."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.feedback_paths import graph
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_construction import training
from scripts.process_evidence import review, selection, study

from . import reading, refit

PRIOR = "f325a5755758e4e988c46c350d03d6c41d0071b84c188db6bdebec84aa0f7bc1"
REFERENCE = ("control/primary", "combined/primary")


def anchor(base: Path, folder: Path, cases: dict, fits: dict, reverse=False):
    """Reproduce old decisions from fresh fits with no validation inputs."""
    previous = base / reading.SOURCES / "selected"
    name = ids.content_hash(
        selection.protocol(reading.PUBLIC_NOMINATIONS, refit.MATCHED)
    )
    old = ids.read(previous / "manifest.json", PRIOR)
    if old["tasks"].keys() != cases.keys() or old["plan"] != name:
        raise ValueError("Previous decision protocol drift")
    root = folder / "reproduction"
    tasks = {}
    for key in sorted(cases, reverse=reverse):
        item = selection.assess(cases[key], *fits[key], name)
        if ids.content_hash(item) != old["tasks"][key]:
            raise ValueError("Changed earlier numerical or scientific results")
        tasks[key] = ids.write(root / key / "selection.json", item)[ids.DIGEST]
    seal = ids.write(root / "manifest.json", {"plan": name, "tasks": tasks})[ids.DIGEST]
    if seal != PRIOR:
        raise ValueError("Different previous decisions")
    return seal


def restored(folder: Path, key: str) -> dict:
    root = folder / "reproduction"
    book = ids.read(root / "manifest.json", PRIOR)
    return ids.read(root / key / "selection.json", book["tasks"][key])


def challenge(brief, item: dict, records: dict) -> dict:
    """Choose one distinct graph, preferring a conflict, then low training loss."""
    chosen = {k: item["choices"][k] for k in REFERENCE}

    def structure(k):
        opt = records[k]["option"]
        if "model" in opt:
            return graph.restore(brief, opt["model"]).key
        return ids.content_hash(opt["readout"])

    seen = {structure(c["key"]) for c in chosen.values() if c["key"] in records}
    ranked = []
    for key, row in item["models"].items():
        if key not in records or structure(key) in seen:
            continue
        m = row["strict"]
        grades = {c["status"] for c in m["findings"]}
        order = 0 if "conflict" in grades else (1 if "unresolved" in grades else 2)
        ranked.append((order, m["loss"], key))
    if ranked:
        chosen["comparison"] = {"key": min(ranked)[-1]}
    return chosen


def anonymize(src: training.Sources, folder: Path, items: dict):
    """Release only equations, scaling and training rollouts to the reader."""
    index, docs, curves = {}, {}, {}
    for k, (b, item) in sorted(items.items()):
        index[k], docs[k], curves[k] = review.equation_set(src, k, b, item)
    book = ids.write(folder / "equations.json", locks.plain({"tasks": docs}))[
        ids.DIGEST
    ]
    trajectories = ids.write(
        folder / "curves.json", locks.plain({"equations": book, "tasks": curves})
    )[ids.DIGEST]
    pin = ids.write(
        folder / "index.json",
        {
            "tasks": index,
            "equations": book,
            "curves": trajectories,
            "source": ids.sha(Path(__file__)),
            "render": ids.sha(Path(review.__file__)),
        },
    )[ids.DIGEST]
    print("Unique", sum(len(t["equations"]) for t in docs.values()))
    return book, trajectories, pin


def panel(base: Path, folder: Path, *, reverse=False):
    src = training.Sources.at(base, folder)
    cases = study.enroll(base, base / reading.SOURCES, reading.PUBLIC_NOMINATIONS)
    fits = study.load_fits(folder, cases, refit.MATCHED, reading.PUBLIC_NOMINATIONS)
    anchor(base, folder, cases, fits, reverse)
    items = {}
    for k, c in cases.items():
        item = restored(folder, k)
        models = c.records | fits[k][1]
        choices = challenge(c.brief, item, models)
        items[k] = (c.brief, item | {"choices": choices, "records": models})
    return anonymize(src, folder / "review", items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--reverse", action="store_true")
    opt = parser.parse_args()
    print(*panel(opt.base, opt.folder, reverse=opt.reverse))
