"""Compare earlier prompts on the separately authored statements, without the key."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_expansion import delivery
from scripts.latent_hybrid import worker
from scripts.process_evidence import clauses, entailment

from . import questions as q
from . import reading

PLAN = ids.PROJECT / "docs/PHASE_C_MECHANISM_SCOPE_COMPARATOR.md"
MODES = {"original": clauses.packet, "omission": entailment.question}


def supported(p):
    if p.kind in {"accumulation", "shared_loss"}:
        return p.source == p.target
    return p.kind in {"upstream", "adaptation", "opposition"} and p.source.startswith(
        "u"
    )


def stage(root: Path, prompts: Path, pin: str):
    items = [
        r
        for r in reading.checks(ids.read(prompts, pin)["rows"])
        if r.panel == "blind" and supported(r.probe)
    ]
    mapping = defaultdict(list)
    calls = {}
    for i, r in enumerate(items):
        r.message()
        for name, fn in MODES.items():
            packet = fn(r.aliases, r.statement)
            for seed in q.SEEDS:
                request = delivery.request(packet, seed, "direct", "process", cap=1024)
                k = worker.digest(request)
                calls[k] = request
                mapping[k].append([name, i, seed])
    batches = {"previous": delivery.plan([v for _, v in sorted(calls.items())], PLAN)}
    digest = delivery.manifest(
        root,
        "previous",
        batches,
        {
            "prompts": pin,
            "mapping": dict(mapping),
            "source": ids.sha(Path(__file__)),
            "prior": {
                mod.__name__: ids.sha(Path(mod.__file__))
                for mod in (clauses, entailment, reading, q)
            },
        },
    )
    return digest, items, mapping, batches


def binary(r, mode, rows):
    p = r.probe
    if mode == "original":
        opinion = clauses.agree(r.statement, rows)
        match = any(
            (c["kind"], c["source"], c["target"]) == (p.kind, p.source, p.target)
            for c in opinion["claims"]
        )
        if match:
            return "required"
        bad = set(opinion["missing"]) | {v[0] for v in opinion["ungrounded"]}
        return "unclear" if len(bad) >= 2 else "allowed"
    if mode != "omission":
        raise ValueError("Unknown control")
    opinion = entailment.majority(r.statement, rows)
    return next(
        (
            c["verdict"]
            for c in opinion
            if (c["kind"], c["source"], c["target"]) == (p.kind, p.source, p.target)
        ),
        "unclear",
    )


def collect(root: Path, prompts: Path, pin: str, plan: str):
    checked, items, mapping, batches = stage(root, prompts, pin)
    if checked != plan:
        raise ValueError("Different control slate")
    answers = delivery.responses(root, batches)
    votes = defaultdict(list)
    for k, entries in mapping.items():
        for mode, i, seed in entries:
            r = items[i]
            packet = MODES[mode](r.aliases, r.statement)
            votes[mode, i].append(
                {"seed": seed, "request": k, **clauses.decode(answers[k], packet)}
            )
    trials = {
        r.identifier: {mode: binary(r, mode, votes[mode, i]) for mode in MODES}
        for i, r in enumerate(items)
    }
    return ids.write(
        root / "previous.json",
        {
            "plan": checked,
            "prompts": pin,
            "answers": trials,
            "receipts": {k: delivery.cost(v) for k, v in answers.items()},
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("pin")
    parser.add_argument("--collect")
    a = parser.parse_args()
    args = a.folder, a.prompts, a.pin
    print(collect(*args, a.collect) if a.collect else stage(*args)[0])
