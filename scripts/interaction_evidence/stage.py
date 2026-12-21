"""Reconstruct the original training cases and stage a matched prompt experiment."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as api
from scripts import prompt_20b_worker as worker
from scripts.curve_families import blind, information, positive, prepare
from scripts.graph_release import locks
from scripts.orion_unified import integrated
from scripts.shape_screen import assemble, coupled, diagnose, kernels
from scripts.shape_screen.review import summary

from . import evidence, messages, responses


def identity(*more) -> dict:
    """Seal source and numerical dependencies separately from analysis code."""
    return {
        "base": coupled.identity(),
        "modules": {
            path.name: content_hash(path.read_text())
            for path in [
                Path(__file__),
                *(
                    Path(m.__file__)
                    for m in (
                        information,
                        positive,
                        evidence,
                        messages,
                        responses,
                        *more,
                    )
                ),
            ]
        },
    }


def archives(family: Path, screen: Path) -> dict:
    """Read only the training archives, checking their input and request identities."""
    one = prepare.check(family)
    four, _ = summary(family, "blind", "index")
    two, settings = summary(screen, "extra", "index")
    parents = assemble.index(screen / "source")
    choices, _ = summary(screen, "suite")
    if (
        two["parents"] != parents["artifact_sha256"]
        or settings["selection"] != choices["artifact_sha256"]
        or sealed_read(screen / "extra" / "plan.json")["code"] != coupled.identity()
        or sealed_read(family / "blind" / "plan.json")["code"] != blind._code()
    ):
        raise ValueError("Input archive or method changed")
    return {
        "scalar": (family, one),
        "control": (family / "blind", four),
        "coupled": (screen / "extra", two),
    }


def scalar_box(group: str, source: Path, name: str, row: dict) -> dict:
    if group == "scalar":
        return prepare.snapshot(source, row)
    if group == "control":
        box = positive.make(name)
        if content_hash(box) != row["training"]:
            raise ValueError("Different simulation")
        return box
    raise ValueError("Not a single-output case")


def generate(group: str, source: Path, public: Path, name: str, row: dict) -> tuple:
    """Create the original request independently of any previous LLM output."""
    if group != "coupled":
        box = scalar_box(group, source, name, row)
        return prepare.request(box["case"], box["patterns"]), responses.terminal(box)
    path = source.parent / "source"
    entry = assemble.index(path)["tasks"][name]
    record, rows, _ = assemble.load(path, public, name, entry)
    text, _ = assemble.read_public(public / name, row["public"])
    law = kernels.load(record, [inputs(v) for v in rows])
    i, parts = row["port"], row["parts"]
    if law.ports[i].name != row["location"]:
        raise ValueError("Changed equation")
    aliases = record["equations"]["symbols"]
    spec = integrated.extract(record["method"], record["model"])["spec"]
    packet = coupled.packet(text, spec, rows, law, i, parts, aliases)
    observed = diagnose.arrays([v["targets"] for v in rows], law.targets)
    sd = diagnose._scales(rows)
    scale = np.array([sd[k] for k in law.targets])
    return packet, responses.coupled(law, i, parts, observed, scale, aliases)


def checked(group, source, public, name, row, original):
    packet, panel = generate(group, source, public, name, row)
    if worker.request(row["label"], **packet) != original:
        raise ValueError("Regenerated prompt differs from original")
    return {"original": content_hash(original), "evidence": evidence.describe(panel)}


def pin_batch(root, pin, tasks, requests, sampling=None):
    """Bind every treatment to its on-disk request, including the transport."""
    batch = api.prepare(root / "20b", requests, keep_order=True, sampling=sampling)
    return sealed_write(
        root / "index.json", {"plan": pin, "tasks": tasks, "batch": content_hash(batch)}
    )


def read(root: Path, code: dict) -> dict:
    """Require a complete input plan, intact messages and an exact label match."""
    idx, _ = summary(root, "", "index")
    batch = api._load(root / "20b")
    tasks = idx["tasks"]
    if (
        sealed_read(root / "plan.json")["code"] != code
        or idx["batch"] != content_hash(batch)
        or set(tasks) != set(batch["requests"])
        or any(k != v["label"] for k, v in tasks.items())
    ):
        raise ValueError("Changed prompt manifest")
    return idx


def stage(root: Path, family: Path, screen: Path, public: Path) -> dict:
    """Refresh the preflight without looking at model suggestions or later fits."""
    original = archives(family, screen)
    with _lock(root):
        cfg = {g: i["artifact_sha256"] for g, (_, i) in original.items()}
        pin = locks.pin(root, cfg, identity())
        tasks, requests = {}, {}
        for group, (source, idx) in original.items():
            old = api._load(source / "20b")
            if content_hash(old) != idx.get("batch", idx.get("requests")):
                raise ValueError("Changed original request set")
            for name, row in sorted(idx["tasks"].items()):
                if "label" not in row:
                    continue
                label = row["label"]
                body = old["requests"][label]
                key = content_hash([pin, group, name, row, body])
                result = locks.stage(
                    root,
                    f"{group}-{label}",
                    key,
                    partial(checked, group, source, public, name, row, body),
                )
                packet = {
                    "messages": body["messages"],
                    "schema": body["response_format"]["json_schema"]["schema"],
                }
                for arm in messages.ARMS:
                    tag = f"e{len(tasks):02d}"
                    tasks[tag] = {
                        "label": tag,
                        "group": group,
                        "case": name,
                        "original": label,
                        "arm": arm,
                        "key": key,
                    }
                    requests[tag] = messages.extend(packet, result["evidence"], arm)
                print(group, label, result["evidence"]["status"], flush=True)
        return pin_batch(root, pin, tasks, requests)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ("root", "family", "screen", "public"):
        cli.add_argument("--" + opt, type=Path, required=True)
    batch = stage(**vars(cli.parse_args()))
    print(batch["artifact_sha256"], len(batch["tasks"]))
