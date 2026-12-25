"""Retrospective check after finding unpaired mechanisms in the mixed arm."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation.identity import sha
from scripts.graph_release import locks
from scripts.graph_release.bayes import Branch
from scripts.graph_release.topology import Graph
from scripts.ordered_assessment.storage import export

from . import completion, control, inference, questions, simulation


def expanded(d: control.Design) -> control.Design:
    """Complete independent choices of slow route, current term and stock input."""
    registered = {}
    parts = {b.name: b.loadings for b in d.bank}
    for b in d.bank:
        route, input_bit = b.name.split("_")
        lag = {"current": "absent", "mixed": "serial"}.get(route, route)
        now = "on" if route in ("current", "mixed") else "off"
        registered[lag, now, input_bit] = b.name

    def compile_branch(name, lag, now, input_bit):
        # Here superposition is exact for D, S and the linear stock equation.
        # A new joint Graph computes the support of the complete system.
        edges = {("u", "R")}
        states = {"R", "G"}
        blocks = [parts[f"{lag}_0"]]
        if lag == "parallel":
            states.add("V")
            edges.update({("u", "V"), ("R", "D"), ("V", "D"), ("D", "G")})
        elif lag != "absent":
            readout = "S" if lag == "supply" else "D"
            states.add("Z")
            edges.update({("R", "Z"), ("Z", readout), (readout, "G")})
        if now == "on":
            edges.update({("R", "D"), ("D", "G")})
            blocks.append(parts["current_0"])
        if input_bit == "1":
            edges.add(("w", "G"))
            blocks.append(parts["absent_1"])
        g = Graph(frozenset(states), frozenset(edges))
        facts = g.support(frozenset({"R", "D", "G"}))
        return Branch(name, facts, d.bank[0].mu, np.column_stack(blocks))

    bank = completion.complete(registered, compile_branch, limit=1000)
    for a, b in zip(d.bank, bank[: len(d.bank)], strict=True):
        if (
            a.name != b.name
            or a.support != b.support
            or not np.array_equal(a.loadings, b.loadings)
            or not np.array_equal(a.mu, b.mu)
        ):
            raise ArithmeticError("Failed to reproduce registered predictions")
    return control.Design(
        bank,
        questions.evaluate(bank, control.CLAIMS),
        questions.evaluate(bank, {"lag": control.STOCK_LAG})["lag"],
        d.channels,
        d.controlled,
        d.identity_error,
    )


def analysis(*, controlled: bool, measured: bool, n: int, draws: int) -> dict:
    """Reuse the registered noise draws, with new independent simulation draws."""
    original = control.design(controlled=controlled, measured=measured)
    d = expanded(original)
    e = inference.compare(
        d.bank,
        d.bank[0].mu[None],
        probabilities=np.ones(len(d.bank)),
        alpha=simulation.ALPHA,
    )
    r = questions.summarize(e, d.labels)
    rivals = {
        key: completion.alternatives(e, a.labels)
        for key, a in {**r.components, "entire": r.entire}.items()
    }
    old = np.random.SeedSequence(
        [simulation.SEED, int(controlled), int(measured)]
    ).spawn(len(original.bank) + 3)
    new = np.random.SeedSequence(
        [simulation.SEED, int(controlled), int(measured), 98761]
    ).spawn(len(d.bank) + 1)
    fixed = {}
    for i, b in enumerate(d.bank):
        seed = old[i] if i < len(original.bank) else new[i]
        noise = np.random.default_rng(seed).standard_normal((n, len(b.mu)))
        y = noise + (b.mu + b.loadings.sum(axis=1))
        fixed[b.name] = simulation._assess(d, y, np.full(n, i))
    prior = simulation._sample_prior(d, draws, np.random.default_rng(new[-1]))
    return {
        "rivals": rivals,
        "fixed": fixed,
        "prior": prior,
        "aliases": [[e.names[i] for i in a] for a in e.aliases if len(a) > 1],
    }


def run(root: Path, *, smoke: bool = False) -> dict:
    here = Path(__file__).resolve().parent
    cfg = {
        "name": "complete_contexts_v1",
        "repetitions": 16 if smoke else 1024,
        "draws": 48 if smoke else 8192,
        "smoke": smoke,
        "seed": simulation.SEED,
    }
    sources = (
        "__init__",
        "inference",
        "geometry",
        "questions",
        "control",
        "simulation",
        "witness",
        "completion",
        "sensitivity",
    )
    with _lock(root):
        seal = locks.pin(
            root,
            cfg,
            {
                "local": {n: sha(here / (n + ".py")) for n in sources},
                "graph": locks.revision("bayes", "topology"),
                "storage": sha(here.parent / "ordered_assessment/storage.py"),
                "identity": sha(here.parent / "formal_evaluation/identity.py"),
            },
        )
        panels = {}
        for h in (False, True):
            for read in (False, True):
                name = ("controlled" if h else "ordinary") + (
                    "_measured" if read else "_hidden"
                )
                panels[name] = locks.stage(
                    root,
                    name,
                    seal,
                    partial(
                        analysis,
                        controlled=h,
                        measured=read,
                        n=cfg["repetitions"],
                        draws=cfg["draws"],
                    ),
                )
        digest = export(
            root / "results.json", {"plan": seal, "config": cfg, "panels": panels}
        )
        return {"digest": digest, "plan": seal, "panels": len(panels)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.output, smoke=args.smoke), indent=2))
