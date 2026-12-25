"""An empirical optimal stopping control. Reconsider after each numerical fit.

Only the sequence of practical improvements on the internal reserve is visible.
A switch hands every remaining fit to the guided search, with normal reuse.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import records as r
from scripts.transfer_hybrid import train

from . import calibrate, lattice, market, planning, profiles

B = market.BUDGET


@dataclass(frozen=True)
class Example:
    progress: tuple[bool, ...]
    losses: np.ndarray
    group: str


def revealed(reference: dict) -> tuple[bool, ...]:
    """One bit per fit. A failed, tied or smaller-than-practical improvement is 0."""
    seen = reference["null"]["selection"]
    answers = []
    for ticket in reference["fits"]:
        updated = seen
        if ticket["candidate"]:
            updated = min(seen, ticket["candidate"]["selection"])
        answers.append(market.improves(updated, seen))
        seen = updated
    return tuple(answers)


def follow(branch: dict, improved: bool):
    """An unobserved branch at calibration inherits the pooled continuation."""
    if "continue" in branch:
        return branch["continue"]
    return branch["yes" if improved else "no"]


def time(tree: dict, bits: tuple[bool, ...]) -> int:
    k = 0
    while "stop" not in tree:
        tree = follow(tree, bits[k])
        k += 1
    if tree != {"stop": k}:
        raise ValueError("Invalid stopping depth")
    return k


def learn(rows: list[Example]) -> dict:
    """Backward induction on the binary prefix tree. Linear in scenarios times B."""
    weights = planning.weighting([w.group for w in rows])
    payoff = np.stack([w.losses for w in rows])
    if (
        payoff.shape != (len(rows), B + 1)
        or any(len(w.progress) != B for w in rows)
        or not np.isfinite(payoff).all()
        or np.any(payoff < 0)
    ):
        raise ValueError("Incomplete stopping evidence")
    rewards = np.rint(planning.UNIT * planning.utility(payoff)).astype(np.int64)
    scores = weights[:, None] * rewards

    def visit(k: int, members: list[int]) -> planning.Result:
        switch = planning.Result(int(scores[members, k].sum()), 0, {"stop": k})
        if k == B:
            return switch
        yes = [j for j in members if rows[j].progress[k]]
        no = [j for j in members if not rows[j].progress[k]]
        if yes and no:
            a = visit(k + 1, yes)
            b = visit(k + 1, no)
            if a.policy == b.policy:
                nxt = planning.Result(a.score + b.score, a.size, {"continue": a.policy})
            else:
                nxt = planning.Result(
                    a.score + b.score,
                    1 + a.size + b.size,
                    {"yes": a.policy, "no": b.policy},
                )
        else:
            nxt = visit(k + 1, members)
            nxt = planning.Result(nxt.score, nxt.size, {"continue": nxt.policy})
        # Prefer fewer effective decisions, then continuing D when exactly tied.
        return max((nxt, switch), key=lambda x: x.priority)

    best = visit(0, list(range(len(rows))))
    when = [time(best.policy, x.progress) for x in rows]
    if best.score < int(scores.sum(axis=0).max()) or best.score != sum(
        int(scores[i, k]) for i, k in enumerate(when)
    ):
        raise ValueError("Optimal stopping replay failed")
    return {
        "policy": best.policy,
        "tests": best.size,
        "utility": best.score / (planning.UNIT * int(weights.sum())),
        "systems": len({w.group for w in rows}),
    }


def execute(backend, rule: dict, limit: int | None = None):
    """Start from an empty search. No input arrives from either held-out forecast."""
    state = market.Market(backend)
    when = B
    for k in range(B):
        if limit is not None and state.calls >= limit:
            break
        if k < when and "stop" in rule:
            if rule != {"stop": k}:
                raise ValueError("Invalid stopping depth")
            when = k
        last = state.best
        if not state.step(
            int(k >= when), None if limit is None else limit - state.calls
        ):
            raise ValueError("Candidate shortage")
        if k < when:
            rule = follow(rule, market.improves(state.best, last))
    if limit is not None and state.calls != limit:
        raise ValueError("Insufficient trials")
    if limit is None and when == B and rule != {"stop": B}:
        raise ValueError("Missing terminal decision")
    return state, when


def calibrate_rules(old: Path, path: Path):
    tasks, ref = train.open_run(old, calibrate.DEVELOPMENT, calibrate.HISTORY)
    panels = {a: [] for a in calibrate.ARMS}
    for key, spec in sorted(tasks["cases"].items()):
        item = r.training(old, key, spec)
        group = calibrate.group(item.full.x)
        bets = ids.read(old / "decisions" / f"{key}.json", ref["results"][key])[
            "primary"
        ]
        bits = revealed(bets["D"])
        for arm in calibrate.ARMS:
            for seed in r.SEEDS:
                tape = profiles.Archive(item, bets["D"], bets[train.name(arm, seed)])
                mesh = lattice.Lattice(tape)
                loss = np.array(
                    [mesh.state(mesh.advance(0, k, B)).best for k in range(B + 1)]
                )
                panels[arm].append(Example(bits, loss, group))
    settings = {"history": calibrate.HISTORY, "source": calibrate.version("stopping")}
    models = {}
    for arm, tasks in panels.items():
        models[arm] = {}
        for omit in [calibrate.FULL, *sorted({w.group for w in tasks})]:
            models[arm][omit] = learn([w for w in tasks if w.group != omit])
    return ids.write(path, settings | {"rules": models})[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("old", type=Path)
    cli.add_argument("dest", type=Path)
    a = cli.parse_args()
    print(calibrate_rules(a.old, a.dest))
