"""Stage a final matched diagnostic with identical instructions in both arms."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as api
from scripts import prompt_20b_worker as worker
from scripts.curve_families import prepare, run
from scripts.graph_release import locks

from . import challenge, geometry, responses, stage, transfer

SETS = ("replay", "crossed", "random")


def identity():
    return {
        "modules": stage.identity(geometry, challenge, transfer),
        "compact": content_hash(Path(__file__).read_text()),
    }


def examples(group: str):
    if group == "random":
        return challenge
    if group == "crossed":
        return transfer
    raise ValueError("Expected an independent simulation panel")


def _archive(g, source, public, name, row, original):
    raw, panel = stage.generate(g, source, public, name, row)
    if worker.request(row["label"], **raw) != original:
        raise ValueError("Unmatched pilot prompt")
    return {
        "request": raw,
        "diagnostic": geometry.describe(panel),
        "source": content_hash(original),
    }


def _blind(group, i):
    box = examples(group).training(i)
    panel = responses.terminal(box)
    return {
        "request": prepare.request(box["case"], box["patterns"]),
        "diagnostic": geometry.describe(panel),
        "source": content_hash(box),
    }


def _attach(tasks, requests, key, item, labels):
    for arm, label in zip(geometry.ARMS, labels, strict=True):
        if label in tasks:
            raise ValueError("Repeated seed and label")
        tasks[label] = {
            "label": label,
            "arm": arm,
            "case": key,
            "signature": content_hash(item),
        }
        requests[label] = geometry.packet(item["request"], item["diagnostic"], arm)


def freeze(root: Path, group: str, family=None, screen=None, public=None):
    path = root / group
    code = identity()
    tasks, requests = {}, {}
    with _lock(path):
        if group == "replay":
            original = stage.archives(family, screen)
            cfg = {g: s["artifact_sha256"] for g, (_, s) in original.items()}
            pin = locks.pin(path, {"archives": cfg}, code)
            for g, (source, index) in original.items():
                old = api._load(source / "20b")
                if content_hash(old) != index.get("batch", index.get("requests")):
                    raise ValueError("Different original requests")
                for name, row in sorted(index["tasks"].items()):
                    if "label" not in row:
                        continue
                    key = g + "-" + row["label"]
                    fn = partial(
                        _archive,
                        g,
                        source,
                        public,
                        name,
                        row,
                        old["requests"][row["label"]],
                    )
                    item = locks.stage(path, key, pin, fn)
                    n = len(tasks)
                    _attach(tasks, requests, key, item, [f"e{n:02d}", f"e{n + 1:02d}"])
            batch = stage.pin_batch(path, pin, tasks, requests)
        else:
            gen = examples(group)
            pin = locks.pin(path, {"simulation": group, "seed": gen.TRAIN}, code)
            for i in range(transfer.N):
                key = f"case-{i:02d}"
                item = locks.stage(path, key, pin, partial(_blind, group, i))
                labels = list(transfer.paired(0, i).values())
                _attach(tasks, requests, key, item, labels)
            batch = stage.pin_batch(path, pin, tasks, requests, worker.SAMPLING)
    return batch


def answers(path: Path):
    code = identity()
    idx = stage.read(path, code)
    results = run.suggestions(path, idx)
    requests = api._load(path / "20b")["requests"]
    out = {}
    for tag, info in idx["tasks"].items():
        case = info["case"]
        card = sealed_read(path / (case + ".json"))
        if idx["plan"] != card["plan"] or info["signature"] != content_hash(
            card["value"]
        ):
            raise ValueError("Changed compact evidence")
        v = card["value"]
        clue = v["diagnostic"]
        arm = info["arm"]
        sample = worker.SAMPLING if case.startswith("case-") else None
        raw = worker.request(
            tag, **geometry.packet(v["request"], clue, arm), sampling=sample
        )
        if raw != requests[tag]:
            raise ValueError("Crossed prompt conditions")
        record = out.setdefault(
            case, {"clue": clue, "hash": v["source"], "answers": {}}
        )
        if arm in record["answers"]:
            raise ValueError("Duplicate prompt arm")
        record["answers"][arm] = results[tag] | {"seed": raw["seed"], "tag": tag}
    for slot in out.values():
        if (
            set(slot["answers"]) != set(geometry.ARMS)
            or len({s["seed"] for s in slot["answers"].values()}) != 1
        ):
            raise ValueError("Unpaired generation requests")
        slot["answers"]["fixed"] = {"forms": geometry.fixed(slot["clue"])}
    return idx["artifact_sha256"], out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=SETS)
    cli.add_argument("--root", type=Path, required=True)
    for k in ("family", "screen", "public"):
        cli.add_argument("--" + k, type=Path)
    result = freeze(**vars(cli.parse_args()))
    print(result["artifact_sha256"], len(result["tasks"]))
