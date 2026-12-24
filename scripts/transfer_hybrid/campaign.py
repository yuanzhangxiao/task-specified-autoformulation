"""Stage and verify the same cached Qwen nominations for every paired comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_expansion import delivery
from scripts.latent_hybrid import worker

from . import nominations as q
from . import records as r


def generate(tasks, previous=None):
    """Exactly one identical state request per seed and task, shared by L and LF."""
    kind = "states" if previous is None else "forms"
    batches = {}
    locators = {}
    for seed in r.SEEDS:
        rows = {}
        for key, public in sorted(tasks.items()):
            row = f"{key}-{seed}"
            states = None if previous is None else previous[row]["states"]
            if states == []:
                locators[row] = None
                continue
            call = q.make(public, states)
            payload = delivery.request(call.packet(), seed, "direct", kind, cap=1536)
            uid = worker.digest(payload)
            locators[row] = uid
            rows[uid] = payload
        if rows:
            batches[f"{kind}-{seed}"] = delivery.plan(list(rows.values()), r.PLAN)
    return batches, locators


def stage(root, design, first=None):
    packet = r.release(root, design)
    tasks = {k: q.messages(r.training(root, k, v)) for k, v in packet["cases"].items()}
    prior = None
    if first:
        prior = ids.read(root / "states.json", first)
        if prior["design"] != design or prior["kind"] != "states":
            raise ValueError("Inconsistent upstream journal")
    kind = "forms" if first else "states"
    batches, refs = generate(tasks, None if prior is None else prior["rows"])
    pin = delivery.manifest(
        root,
        kind,
        batches,
        {
            "source": r.sources("signals", "campaign", "nominations"),
            "design": design,
            "stage": kind,
            "first": first,
            "requests": refs,
        },
    )
    return kind, pin, batches, refs


def audit(root, design, first, expected):
    """Rebuild every payload from training alone before accepting a response."""
    kind, pin, jobs, refs = stage(root, design, first)
    if pin != expected:
        raise ValueError("Wrong plan")
    cache = delivery.responses(root, jobs)
    bodies = {k: v for p in jobs.values() for k, v in p["rows"]}
    collected = {}
    for row, ref in refs.items():
        if ref is None:
            collected[row] = {"status": "absent", "groups": {}}
            continue
        req = bodies[ref]
        call = q.Call(req["messages"], req["response_format"]["json_schema"]["schema"])
        rec = cache[ref]
        item = (q.read_forms if first else q.read_states)(rec, call)
        collected[row] = (
            item
            | delivery.cost(rec)
            | {"request": ref, "used": rec["usage"]["completion_tokens"]}
        )
    return ids.write(
        root / f"{kind}.json",
        {
            "kind": kind,
            "design": design,
            "first": first,
            "plan": pin,
            "rows": collected,
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("design")
    cli.add_argument("--first")
    cli.add_argument("--audit")
    a = cli.parse_args()
    if a.audit:
        print(audit(a.root, a.design, a.first, a.audit))
    else:
        print(stage(a.root, a.design, a.first)[1])
