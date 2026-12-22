"""Request operations for prior training parents, including latent drivers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as api
from scripts import prompt_20b_worker as worker
from scripts.curve_families import grammar, prepare
from scripts.graph_release import locks
from scripts.interaction_evidence import stage
from scripts.open_expansion import proposals

from . import operations, packets

PLAN = packets.PLAN.with_name("PHASE_C_SHAPE_ARGUMENTS_TRANSFER.md")


def identity() -> dict:
    return {
        "base": packets.identity(),
        "public": prepare.identity(),
        "implementation": content_hash([Path(__file__).read_text(), PLAN.read_text()]),
    }


def packet(box: dict, evidence: dict) -> dict:
    """Adapt only the description of what the protected solver can fit."""
    request = operations.packet({"box": box, "evidence": evidence})
    s = request["messages"][0]["content"]
    s = s.replace(
        "the\nintercept and linear raw input gains", "the\nadjustable output gains"
    )
    request["messages"][0]["content"] = (
        s
        + """
Here T is a local placeholder regardless of any names in the public description.
The joint evidence comes from perturbing a fitted model. Possible drivers
include simulated states. The algorithm tests argument scales on a grid
before protected rollout fitting. Treat the full problem description as
background. This request only asks for three scalar operations."""
    )
    return request


def freeze(root: Path, parents: Path) -> dict:
    """Derive the entire task list from prior eligibility, independent of labels."""
    metadata = prepare.check(parents)
    code = identity()
    requests, labels, items = {}, {}, {}
    with _lock(root):
        pin = locks.pin(root, {"source": metadata["artifact_sha256"]}, code)
        for name, record in metadata["tasks"].items():
            if record["status"] != "eligible":
                continue
            tag = record["label"]
            box = prepare.snapshot(parents, record)
            if len(box["slots"]) < 2:
                continue
            detail = locks.stage(
                root,
                tag,
                content_hash([pin, record]),
                lambda b=box: proposals.describe(b),
            )
            labels[tag] = {"label": tag, "name": name, "snapshot": record["snapshot"]}
            items[tag] = content_hash(detail)
            requests[tag] = packet(box, detail)
            print(tag, "prepared", flush=True)
        batch = stage.pin_batch(root, pin, labels, requests, None)
        return sealed_write(
            root / "summary.json",
            {
                "plan": pin,
                "index": batch["artifact_sha256"],
                "items": items,
                "total": len(metadata["tasks"]),
            },
        )


def load(root: Path, parents: Path, *, replies: bool) -> tuple[dict, dict]:
    metadata = prepare.check(parents)
    code = identity()
    batch = stage.read(root, code)
    saved = sealed_read(root / "summary.json")
    if (
        saved["index"] != batch["artifact_sha256"]
        or saved["plan"]
        != locks.pin(root, {"source": metadata["artifact_sha256"]}, code)
        or set(saved["items"]) != set(batch["tasks"])
    ):
        raise ValueError("Changed transfer protocol")
    source = root / "20b"
    requests = api._load(source)["requests"]
    if replies:
        responses, log = api._collect(source)
    info = {}
    for label, item in batch["tasks"].items():
        record = metadata["tasks"][item["name"]]
        box = prepare.snapshot(parents, record)
        detail = sealed_read(root / (label + ".json"))
        extra = detail["value"]
        if (
            record["label"] != label
            or record["snapshot"] != item["snapshot"]
            or detail["plan"] != content_hash([saved["plan"], record])
            or content_hash(extra) != saved["items"][label]
            or worker.request(label, **packet(box, extra)) != requests[label]
        ):
            raise ValueError("Transfer evidence changed")
        data = {"box": box, "evidence": extra, "name": item["name"]}
        if replies:
            if log[label]["status"] == "pending":
                raise ValueError("Missing operation request")
            replyfile = source / "generate-responses" / (label + ".json")
            data["reply"] = {
                **log[label],
                "digest": api._sha(replyfile),
                "forms": [responses[label][k] for k in grammar.SLOTS]
                if label in responses
                else [],
            }
        info[label] = data
    return saved, info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("parents", type=Path)
    args = cli.parse_args()
    first = freeze(args.root, args.parents)
    saved, info = load(args.root, args.parents, replies=False)
    if saved != first:
        raise ValueError("Prompt bundle changed")
    print(
        json.dumps(
            {
                "proposals": len(info),
                "total": saved["total"],
                "sha256": saved["artifact_sha256"],
            }
        )
    )
