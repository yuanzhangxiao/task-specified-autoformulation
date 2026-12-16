"""Stage a sealed public-language experiment from previous and unseen prompts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import formal_language as lang
from autoformalism.staged_topology import content_hash
from scripts import run_constraint_reader as old

ROOT = Path("output/formal-reader-20261216")


def _public_inventory(data: dict) -> None:
    """Disallow raw numeric column dictionaries at the study boundary."""
    groups = data.get("channels")
    if not isinstance(groups, dict) or any(
        not isinstance(group, list) for group in groups.values()
    ):
        raise ValueError("Only lists of public names may be sent")
    lang.validate(data)


def cases(root: Path) -> dict:
    """No reference, numeric column or previous role answer enters new questions."""
    _, docs, earlier, _ = old.inputs(old.ROOT, "archive")
    tasks = {
        "documents/" + k.split("/", 1)[1]: {"data": v["data"], "spans": v["spans"]}
        for k, v in docs.items()
        if k.startswith("reviewed/")
    }
    for k, item in earlier.items():
        tasks["archive/" + k] = {
            "data": item["data"],
            "spans": {"m1": item["evidence"]},
        }
    for group, path in (("fresh", old.ROOT), ("blind", root)):
        for k, item in json.loads((path / group / "prompts.json").read_text()).items():
            data = {
                "lines": lang.clauses.clauses(item["text"]),
                "channels": item["channels"],
            }
            spans = None if group == "blind" else {"m1": item["evidence"]}
            tasks[group + "/" + k] = {"data": data, "spans": spans}
    for item in tasks.values():
        _public_inventory(item["data"])
    return tasks


def prepare(path: Path, work: dict, sources: dict, prior: str) -> dict:
    """Deduplicate by exact ordered packet. Stable public ordering fixes the shards."""
    packets = {}
    for case, questions in work.items():
        for name, packet in questions.items():
            body = json.loads(packet["messages"][1]["content"])
            if "channels" in body:
                _public_inventory(body)
            h = content_hash(json.dumps(packet, ensure_ascii=False))
            item = packets.setdefault(h, {"packet": packet, "keys": []})
            item["keys"].append([case, name])
    batch, plans = {}, {}
    for i, h in enumerate(sorted(packets)):
        key, label = f"batch{i // 48}", f"p{i % 48:02}"
        batch.setdefault(key, {})[label] = packets[h]["packet"]
        plans.setdefault(key, {})[label] = packets[h]["keys"]
    order = {}
    for n, requests in batch.items():
        content = old.transport.prepare(path / n, requests, keep_order=True)
        order[n] = content["ordered_sha256"]
    return sealed_write(
        path / "plan.json",
        {"source": sources, "input": prior, "order": order, "map": plans},
    )


def read(path: Path, plan: dict) -> dict:
    """Check all receipts before routing answers back to documents."""
    replies = {}
    for name, names in plan["map"].items():
        folder = path / name
        if old.transport._load(folder)["ordered_sha256"] != plan["order"][name]:
            raise ValueError("Changed batch")
        answers = old.prev.earlier.study.cohort.complete(folder)
        for label, keys in names.items():
            for case, slot in keys:
                replies.setdefault(case, {})[slot] = answers.get(label)
    return replies


def first(root: Path, tasks: dict) -> dict:
    return prepare(
        root / "read",
        {k: lang.questions(v["data"], v["spans"]) for k, v in tasks.items()},
        {"language": content_hash(Path(lang.__file__).read_text())},
        content_hash(tasks),
    )


def interpret(root: Path, tasks: dict, plan: dict) -> dict:
    raw = read(root / "read", plan)
    return sealed_write(
        root / "read" / "interpretations.json",
        {
            "plan": plan["artifact_sha256"],
            "tasks": {
                k: lang.interpret(v["data"], v["spans"], raw[k])
                for k, v in tasks.items()
            },
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--resolve", action="store_true")
    args = cli.parse_args()
    tasks = cases(args.root)
    idx = first(args.root, tasks)
    print(idx["artifact_sha256"], {k: len(v) for k, v in idx["map"].items()})
    if args.resolve:
        print(interpret(args.root, tasks, idx)["artifact_sha256"])
