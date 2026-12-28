"""Training-informed control. Require competitive progress before adapting round two."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import experiment, invitations, priority, solver

DOC = ids.PROJECT / "docs/PHASE_C_VERIFICATION_FEEDBACK_FOLLOWUP.md"
NAME = "guard"
N = priority.WIDTH


def history_gate(parent: dict, prior: dict) -> tuple[bool, tuple]:
    """A scientific pass outside the parent's tolerance cannot buy extra slots."""
    log = priority.history(parent, prior)
    return any(x["success"] and not x["score"][0] for x in log), log


def update(t, ctx, parent, menu, controls, prior):
    allowed, log = history_gate(parent, prior)
    if allowed:
        plan = invitations.plan_wave(t, ctx, "feedback", parent, menu, controls, prior)
        return plan | {"adapt": True}
    ranked = priority.choose(menu, set(), N * 2, evidence=parent)
    picks = [("root", x) for x in ranked[N:]]
    return {
        "adapt": False,
        "slots": invitations.slots(t, picks, N, controls),
        "audit": {"branch": None, "history": list(log), "extra_screen": None},
    }


def protocol(index: dict, pin: str) -> dict:
    return {
        "analysis": "exploratory",
        "fit": pin,
        "prescribed": index["plan"],
        "doc": ids.sha(DOC),
        "control": ids.sha(Path(__file__)),
    }


def folder(root: Path, token: str, stamp: str):
    """Reuse a charged start only on exact equality of mathematical inputs."""
    a = root / "fit/cache" / token
    return a if (a / (stamp + ".json")).is_file() else root / "guard/cache" / token


def case(args):
    inputs, job, plan = args
    _, root, _, k, _, n, _, verify = inputs
    p, t, ctx, menu, binding = experiment.inputs(*inputs)
    row = p["rows"][n]
    refits = invitations.continuation(t, p["fits"][n])
    first = ids.read(root / "fit" / k / n / "feedback-0.json", job["feedback-0"])
    before = first["slots"]
    expected = invitations.plan_wave(t, ctx, "feedback", row, menu, refits)["slots"]
    if expected != {s: r["option"] for s, r in before.items()}:
        raise ValueError("Changed first round")
    decision = update(t, ctx, row, menu, refits, before)
    dest = root / "guard" / k / n
    schedule = ids.write(
        dest / "plan.json", {"method": plan, "first": job["feedback-0"], **decision}
    )[ids.DIGEST]
    after = {}
    for label, x in sorted(decision["slots"].items(), reverse=verify):
        stamp = ids.content_hash([binding, solver.recipe(x)])
        where = folder(root, p["token"], stamp)
        after[label] = solver.run(t, ctx, binding, where, x, row, before, verify=verify)
    if decision["adapt"]:
        baseline = ids.read(root / "fit" / k / n / "feedback-1.json", job["feedback-1"])
        if after != baseline["slots"]:
            raise ValueError("Guard changed an allowed update")
    if len(after) != N * 2 or set(before) & after.keys():
        raise ValueError("Changed work limit")
    tag = ids.write(dest / "slots.json", {"schedule": schedule, "slots": after})[
        ids.DIGEST
    ]
    print(k, n, "adapt" if decision["adapt"] else "continue", flush=True)
    return k, n, tag


def study(root: Path, fit: str, workers: int, verify=False):
    index, parents, tasks = experiment.read(root, fit)
    dest = root / "guard"
    plan = ids.write(dest / "method.json", protocol(index, fit))[ids.DIGEST]
    args = [
        (
            (root.parent, root, index["plan"], k, parents[k], n, tasks[k][n], verify),
            calls,
            plan,
        )
        for k, v in sorted(index["pools"].items())
        for n, calls in sorted(v.items())
    ]
    collected = {k: {} for k in parents}
    with ProcessPoolExecutor(workers) as pool:
        for k, n, h in pool.map(case, reversed(args) if verify else args):
            collected[k][n] = h
    if ids.content_hash(protocol(index, fit)) != plan:
        raise ValueError("Changed adaptation control")
    receipt = ids.write(dest / "index.json", {"method": plan, "pools": collected})[
        ids.DIGEST
    ]
    if verify:
        ids.write(dest / "masked.json", {"index": receipt})
    return receipt


def load(root: Path, index: dict, fit: str, pin: str):
    dest = root / "guard"
    note = ids.read(dest / "index.json", pin)
    ids.read(dest / "masked.json", ids.content_hash({"index": pin}))
    if note["method"] != ids.content_hash(protocol(index, fit)):
        raise ValueError("Changed control")
    ids.read(dest / "method.json", note["method"])
    if {k: set(v) for k, v in note["pools"].items()} != {
        k: set(v) for k, v in index["pools"].items()
    }:
        raise ValueError("Different subjects")
    return note


def records(root: Path, key: str, name: str, calls: dict, note: dict):
    base, tags = experiment.records(root, key, name, calls, "feedback")
    dest = root / "guard" / key / name
    rec = ids.read(dest / "slots.json", note["pools"][key][name])
    doc = ids.read(dest / "plan.json", rec["schedule"])
    first = ids.read(
        root / "fit" / key / name / "feedback-0.json", calls["feedback-0"]
    )["slots"]
    if (
        doc["first"] != calls["feedback-0"]
        or doc["method"] != note["method"]
        or doc["slots"] != {k: r["option"] for k, r in rec["slots"].items()}
        or len(rec["slots"]) != N * 2
        or rec["slots"].keys() & first.keys()
    ):
        raise ValueError("Unmatched update")
    final = first | rec["slots"]
    if doc["adapt"] and final != base:
        raise ValueError("Inconsistent adaptation")
    return final, [tags[0], doc["audit"] | {"adapt": doc["adapt"]}]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("fit")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    with _lock(a.root / "guard"):
        print(study(a.root, a.fit, a.workers, a.verify))
