"""Check the sealed experiment, including the route from each answer to its trials."""

from __future__ import annotations

from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash

from . import dispatch, protocol, run


def same(left, right, message: str) -> None:
    if content_hash(left) != content_hash(right):
        raise ValueError(message)


def sources(*names: str) -> dict:
    return {
        n: content_hash(Path(__file__).with_name(n + ".py").read_text()) for n in names
    }


def cases(root: Path, src: Path) -> tuple[dict, dict]:
    refs, pin, code = run.plan(root, src)
    ready, controls, hybrid = [run.load(root, v, pin, refs) for v in run.PHASES]
    aliases = {}
    physical = None
    if (root / "dispatch/mapping.json").exists():
        physical = dispatch.restore(root)["artifact_sha256"]
        aliases = sealed_read(root / "dispatch/mapping.json")["aliases"]
    answers, receipts = run.answers(root, code, ready)
    same(receipts, hybrid["receipts"], "Changed logical receipts")
    checked = {}
    for name, ref in refs.items():
        preparation = ready["tasks"][name]
        c = hybrid["tasks"][name]
        response = answers.get(name)
        receipt = receipts.get(name, {})
        if bool(receipt) != bool(preparation["packet"]):
            raise ValueError("Unexpected or omitted 20B request")
        same(
            c["response_key"],
            content_hash([preparation["ready"], response]),
            "Answer used for another case",
        )
        if receipt:
            lab = receipt["label"]
            receipt = {**receipt, "charged": aliases.get(lab, lab)}
        checked[name] = {
            "name": name,
            "ref": ref,
            "pin": pin,
            "ready": preparation,
            "controls": controls["tasks"][name],
            "hybrid": c,
            "receipt": receipt,
            "response": response,
        }
    manifest = {
        "plan": pin,
        **{
            k: m["artifact_sha256"]
            for k, m in zip(run.PHASES, (ready, controls, hybrid), strict=True)
        },
        "physical": physical,
    }
    return manifest, checked


def selected(root, info):
    folder, key = protocol.assignment(root, info["pin"], info["ref"])
    if (folder / "competition.json").exists() != (info["response"] is not None):
        raise ValueError("Unexpected competition")
    parent, arms, contest = protocol.models(
        folder, key, info["ready"]["ready"], info["controls"], info["hybrid"]
    )
    same(
        contest.get("packet"), info["ready"]["packet"], "Request differs from evidence"
    )
    return folder, key, parent, arms, contest
