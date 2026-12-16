"""Plan targeted clarification from frozen public answers only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import constraint_reader as reader
from autoformalism.staged_topology import content_hash
from scripts import run_grounded_reader as prev

ROOT = Path("output/constraint-reader-20261216")
transport = prev.transport
solver = reader.solver


def examples(root: Path) -> dict:
    """Read the independent prompts alone. Labels remain outside the call path."""
    return json.loads((root / "fresh/prompts.json").read_text())


def baseline(root: Path) -> dict:
    return prev.prepare(root / "baseline", {}, {}, examples(root))


def inputs(root: Path, arm: str) -> tuple:
    """Reconstruct and validate the original prompts and receipt hashes."""
    if arm == "archive":
        cases, base, probes = prev.load()
        origin = prev.ROOT
        index = prev.prepare(origin, cases, base, probes)
    elif arm == "fresh":
        cases, base, probes = {}, {}, examples(root)
        origin = root / "baseline"
        index = baseline(root)
    else:
        raise ValueError("Unknown cohort")
    receipts = prev.earlier.study.cohort.complete(origin / "review")
    paired, raw = {}, {}
    for code, (kind, key, slot) in index["map"].items():
        if kind == "paired":
            paired.setdefault(key, {})[slot] = receipts.get(code)
        else:
            raw[key] = receipts.get(code)
    docs = {
        "reviewed/" + k: reader.document(text, rows, base[k], paired[k])
        for k, (_, text, rows) in cases.items()
    }
    docs.update(
        {
            "direct/" + k: reader.direct(text, rows, base[k], paired[k].get("sign"))
            for k, (_, text, rows) in cases.items()
        }
    )
    short = {}
    for k, item in probes.items():
        body = json.loads(prev.transfer_packet(item)["messages"][1]["content"])
        evidence = body.pop("highlighted")
        plan = solver.short_plan(body, evidence, raw[k])
        short[k] = {"data": body, "evidence": evidence, "prior": raw[k], "plan": plan}
    return cases, docs, short, index["artifact_sha256"]


def prepare(path: Path, docs: dict, short: dict, origin: str) -> dict:
    """Bind clarifications to exact solver inputs, including the no-call result."""
    requests = []
    for key, record in docs.items():
        for slot, packet in reader.questions(record).items():
            requests.append((packet, "paired", key, slot))
    for key, item in short.items():
        packet = solver.question(item["data"], item["evidence"], item["plan"])
        if packet:
            requests.append((packet, "short", key, "decision"))
    calls, mapping = {}, {}
    for packet, kind, key, slot in sorted(requests, key=lambda r: content_hash(r[0])):
        digest = content_hash(packet)
        if digest not in mapping:
            mapping[digest] = {"label": f"p{len(calls):02}", "consumers": []}
            calls[mapping[digest]["label"]] = packet
        mapping[digest]["consumers"].append([kind, key, slot])
    manifest = transport.prepare(path, calls, keep_order=True) if calls else {}
    return sealed_write(
        path / "questions.json",
        {
            "reader": "constraint-reader-1",
            "code": {
                Path(m.__file__).name: content_hash(Path(m.__file__).read_text())
                for m in (
                    solver,
                    reader,
                    reader.constraint_policies,
                    reader.grounded_reader,
                    reader.role_completion,
                    reader.role_evidence,
                    reader.clauses,
                    solver.role_reader,
                )
            },
            "origin": origin,
            "inputs": content_hash([docs, short]),
            "order": manifest.get("ordered_sha256"),
            "hash": manifest.get("sha256"),
            "mapping": mapping,
        },
    )


def receipts(path: Path, index: dict) -> tuple[dict, dict]:
    responses = prev.earlier.study.cohort.complete(path) if index["mapping"] else {}
    paired, short = {}, {}
    for info in index["mapping"].values():
        for kind, key, slot in info["consumers"]:
            reply = responses.get(info["label"])
            if kind == "short":
                short[key] = reply
            else:
                paired.setdefault(key, {})[slot] = reply
    return paired, short


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=["baseline", "archive", "fresh"])
    cli.add_argument("--root", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.arm == "baseline":
        idx = baseline(args.root)
        print(idx["artifact_sha256"], len(idx["map"]))
    else:
        _, docs, short, origin = inputs(args.root, args.arm)
        idx = prepare(args.root / args.arm, docs, short, origin)
        print(idx["artifact_sha256"], len(idx["mapping"]))
