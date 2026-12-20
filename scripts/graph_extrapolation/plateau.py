"""Nominate a sustained response from a constant segment, retaining its history."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_choice import selection
from scripts.graph_release import locks
from scripts.orion_cycles import model as cycle
from scripts.orion_stability import model as oscillator

from . import train

FAMILIES = {"cycle": cycle, "oscillator": oscillator}


def segments(t, u, y):
    """Respect exact linear input interpolation. Boundary extrema do not count."""
    if not (
        len(t) == len(u) == len(y)
        and len(t) >= 2
        and np.ndim(t) == np.ndim(u) == np.ndim(y) == 1
    ) or (not np.isfinite([t, u, y]).all() or (np.diff(t) <= 0).any()):
        raise ValueError("Expected three finite, aligned series")
    record = []
    for ix in np.split(np.arange(len(t)), np.flatnonzero(np.diff(u) != 0) + 1):
        if len(ix) >= 5:
            record.append(
                {
                    "begin": float(t[ix[0]]),
                    "end": float(t[ix[-1]]),
                    "drive": float(u[ix[0]]),
                    "whole": len(ix) == len(t),
                    "turns": cycle.phase._turns(np.asarray(y)[ix]),
                }
            )
    return record


def qualify(data):
    """Only nominate where the original whole-event trigger is silent."""
    evidence = [segments(e.t, e.u, e.y) for e in data]
    turns = [r["turns"] for event in evidence for r in event]
    already = any(r["turns"] >= 3 and r["whole"] for event in evidence for r in event)
    return {
        "trigger": not already and max(turns, default=0) >= 3,
        "previously_triggered": already,
        "segments": evidence,
    }


def provisional(text, rows):
    """Pre-screen via the same public projection as the main constructor."""
    from scripts.automatic_graphs import contract

    role = contract.screen(text, rows)["contract"]
    if not role or role["family"] != "feedback":
        return None
    try:
        _, _, _, raw = cycle.prepare(rows)
    except ValueError as exc:
        if str(exc) == "Unexcited input or constant output":
            return None
        raise
    data, _ = cycle.phase._oriented(raw)
    report = qualify(data)
    return report if report["trigger"] else None


def identity():
    return {
        "parent": train.identity(),
        "plateau": content_hash(Path(__file__).read_text()),
    }


def solve(root, kind, rows):
    """Fit each complete original event exactly once, including varying intervals."""
    fn = FAMILIES[kind]
    src, target, scales, raw = fn.prepare(rows)
    data, signs = fn.phase._oriented(raw)
    evidence = qualify(data)
    if not evidence["trigger"]:
        raise ValueError("Lack of new evidence")
    turns = [max((r["turns"] for r in e), default=0) for e in evidence["segments"]]
    start = fn.start_evidence(data)
    with _lock(root):
        stamp = locks.pin(
            root,
            {"training": content_hash(rows), "family": fn.POLICY, "segments": evidence},
            identity(),
        )

        def save(k, call):
            token = content_hash([stamp, k]) if kind == "cycle" else stamp
            return locks.stage(root, k, token, call)

        def build():
            r = fn.search.choose(data, start["decay"], save)
            # Only the evidence detector changes. All optimizer paths, audits,
            # starts and stress comparisons are inherited from the same family.
            model = fn._export(r, "stable", src, target, scales, signs, turns, start)
            return {
                **r,
                "model": model,
                "training": content_hash(rows),
                "turns": turns,
                "seals": {
                    h["slot"]: sealed_read(root / (h["slot"] + ".json"))[
                        "artifact_sha256"
                    ]
                    for h in r["history"]
                },
            }

        report = locks.stage(root, "comparison", stamp, build)
        fn.verify_history(root, report)
        if report["training"] != content_hash(rows) or report["turns"] != turns:
            raise ValueError("Incorrect fitting events")
        return report


def _work(root, tag, rows, kind):
    result = solve(root / tag / kind, kind, rows)
    print("complete", tag, kind, result["evaluations"], flush=True)
    return f"{tag}/{kind}", content_hash(result)


def jobs(paths, plans):
    for tag, p, job in train.cases(paths, plans):
        text, rows = train.complement(p, job)
        extra = provisional(text, rows)
        if extra:
            yield tag, rows, extra


def prepare(root, paths, count, workers):
    with _lock(root):
        pin, plans = train.plan(root, paths, count)
        requests = list(jobs(paths, plans))
        attachments = {t: e for t, _, e in requests}
        method = identity()
        token = locks.pin(
            root / "training", {"plan": pin, "evidence": attachments}, method
        )
        results = train.execute(
            _work,
            [(root, t, r, k) for t, r, _ in requests for k in sorted(FAMILIES)],
            workers,
        )
        if method != identity() or train.plan(root, paths, count)[0] != pin:
            raise ValueError("Source changed")
        return sealed_write(
            root / "families.json", {"training": token, "records": results}
        )


def gate(base):
    """The original eligibility check must have stopped at the whole-event test."""
    return (
        base["decision"]["oscillator"]
        == "Need sustained oscillation evidence at constant command"
    )


def choose(models):
    if set(models) != set(FAMILIES):
        raise ValueError("Incomplete roster")
    candidates = {k: m for k, m in models.items() if "failure" not in m}
    if len(candidates) < 2:
        return next(iter(candidates), None)
    return (
        "cycle"
        if selection.cycle(models["oscillator"], models["cycle"])["accept"]
        else "oscillator"
    )


if __name__ == "__main__":
    args = train.parser().parse_args()
    print(prepare(args.root, args.paths, args.groups, args.workers)["artifact_sha256"])
