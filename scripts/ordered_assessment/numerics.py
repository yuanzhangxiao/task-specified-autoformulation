"""Post-lock arithmetic replay and an oracle power ceiling on generated systems."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import (
    assessment,
    audit,
    bank,
    exchange,
    ordered,
    predictive,
    simulate,
    storage,
    stress,
    transfer,
)


@dataclass(frozen=True)
class Expanded:
    """Cancel large, opposite constant terms before evaluating a log ratio."""

    ratio: predictive.Ratio

    def scores(self, pos, x, z=None):
        model = self.ratio
        coeff = model.right @ pos
        shift = coeff * model.discount
        # Columns of linear are orthogonal with norm s/sqrt(1+s^2).
        removed = coeff * np.linalg.norm(model.linear, axis=0)
        offset = model.constant - 0.5 * (removed @ removed)
        if z is None:
            a = x @ model.linear
        else:
            n, r = x.shape
            a = (x @ model.linear[:r])[:, None, :] + (z @ model.linear[r:]).reshape(
                n, n, len(coeff)
            )
        return offset + a @ shift + 0.5 * np.einsum("...j,...j->...", a, a)


def reviewed(m):
    t = m.test
    return replace(
        m,
        test=replace(
            t,
            current=Expanded(t.current),
            history=Expanded(t.history) if t.history else None,
        ),
    )


def permutation(m, cfg):
    t = exchange.OrderTest.prepare(m.bank, cfg)
    return replace(
        t,
        numerator=tuple(
            replace(v, integrated=Expanded(v.integrated)) for v in t.numerator
        ),
    )


def ceiling(test, mean):
    """Upper bound for any test of these contrasts given this true Gaussian mean."""
    x, z = [k @ mean for k in test.maps]
    offset = ndtri(test.grid.alpha)
    return [
        float(ndtr(offset + np.linalg.norm(np.r_[x, z]))),
        float(ndtr(offset + np.linalg.norm(z))),
    ]


def monitor(first, second, keys):
    return Counter(
        comparisons=len(keys), changed=sum(first[k] != second[k] for k in keys)
    )


def synthetic(rows):
    cfg = storage.settings()
    src = simulate.Source.build(rows["scenario"])
    truth = bank.CLASSES.index(rows["truth"])
    tests = {
        k: reviewed(assessment.Review.prepare(src.d, k, cfg, cfg["synthetic_grid"]))
        for k in cfg["banks"]
    }
    changes = Counter()
    power = []
    for i, expected in enumerate(rows["rows"], rows["start"]):
        uid = src.trial_seed(3 * i + truth)
        a, b = src.draw(truth, storage.stream(cfg, "observation", uid))
        if src.scenario != "correlated_ignored":
            x = src.matrices[truth]
            mu = x @ storage.stream(cfg, "observation", uid).standard_normal(x.shape[1])
            power.append(ceiling(tests["broad"].test, mu[len(a) :]))
        for k, m in tests.items():
            fitted = m.bank.issue(a)
            decision = m.test.decide(b, *fitted, storage.stream(cfg, "reference", uid))
            changes.update(
                monitor(decision, expected[k]["decisions"], ("ordered", "ordinary"))
            )
    return {
        **changes,
        "mean_limits": np.mean(power, axis=0).tolist() if power else None,
    }


def stress_control(rows):
    cfg, setup = exchange.settings(), storage.settings()
    src = simulate.Source.build("matched")
    m = reviewed(
        assessment.Review.prepare(src.d, "broad", setup, setup["synthetic_grid"])
    )
    test = permutation(m, cfg)
    truth = bank.CLASSES.index(rows["truth"])
    changes = Counter()
    for i, standard in enumerate(rows["rows"], rows["start"]):
        uid = 3 * i + truth
        order = test.groups.orders(cfg, storage.stream(cfg, "permutations", uid))
        for k, (a, b) in stress.panels(
            src, truth, storage.stream(cfg, "observations", uid)
        ).items():
            alt = exchange.decide(
                m, test, a, b, order, storage.stream(cfg, "diagonal", uid)
            )
            changes.update(
                monitor(alt, standard[k], ("permutation", "separate", "diagonal"))
            )
    return dict(changes)


def external(phase, packet, standard):
    study = storage.settings()
    m, a, _, design = transfer.prep(packet, study)
    m = reviewed(m)
    b = m.bank.design.response(np.array(packet["b"]["y"]), fitting=False)
    if phase == "blind":
        decision = m.test.decide(
            b, *m.bank.issue(a), storage.stream(study, "transfer", design)
        )
        return dict(monitor(decision, standard["decisions"], ("ordered", "ordinary")))
    cfg = exchange.settings()
    test = permutation(m, cfg)
    order = test.groups.orders(cfg, storage.stream(cfg, "permutations", design))
    decision = exchange.decide(
        m, test, a, b, order, storage.stream(cfg, "diagonal", design)
    )
    return dict(monitor(decision, standard, ("permutation", "separate", "diagonal")))


def _work(args):
    folder, phase, key, pin, payload = args

    def run():
        if phase == "simulation":
            return synthetic(payload)
        if phase == "stress":
            return stress_control(payload)
        path, digest, standard = payload
        return external(phase, storage.read(path, digest), standard)

    return phase, key, locks.stage(folder / phase, key, pin, run)


def batches(root, first, second, folder, pin, reg):
    for phase, method in [("simulation", simulate), ("stress", stress)]:
        for r in method.checked(root / phase, reg[phase]):
            key = f"{r.get('scenario', 'stress')}-{r['truth']}-{r['start']:04d}"
            yield folder, phase, key, pin, r
    for phase, directory in [("blind", first), ("exchange", second)]:
        data = audit.verified(root, directory, phase)
        for key, digest in data.members.items():
            path = directory / "public" / (key + ".json")
            yield folder, phase, key, pin, (path, digest, data.details[key])


def run(root: Path, first: Path, second: Path, workers: int):
    folder = root / "arithmetic"
    reg = audit.receipts()
    with _lock(folder):
        pin = storage.bind(
            folder,
            reg,
            "numerics",
            "exchange",
            "audit",
            "transfer",
            "challenge",
            "simulate",
            "stress",
        )
        items = batches(root, first, second, folder, pin, reg)
        counts = {k: Counter() for k in ("simulation", "stress", "blind", "exchange")}
        ceilings = {}
        for phase, key, r in storage.parallel(_work, items, workers):
            counts[phase].update({k: r[k] for k in ("changed", "comparisons")})
            if r.get("mean_limits"):
                scenario, truth, _ = key.split("-")
                ceilings.setdefault(scenario, {}).setdefault(truth, []).append(
                    r["mean_limits"]
                )
        ceilings = {
            name: {k: np.mean(v, axis=0).tolist() for k, v in z.items()}
            for name, z in ceilings.items()
        }
        floors = {}
        for n in [200, 400]:
            c2 = ordered.Grid(n).guarantee()
            floors[str(n)] = {
                "first": c2**0.5,
                "joint": c2,
                "reward": (c2**0.5 + c2) / 2,
            }
        done = ids.write(
            folder / "summary.json",
            {"counts": counts, "ceilings": ceilings, "pin": pin, "floors": floors},
        )
        return {"receipt": done[ids.DIGEST], "counts": counts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("root", "first", "second"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
