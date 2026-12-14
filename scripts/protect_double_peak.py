"""Follow up the successful meal cascade with separate target budgets."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from scripts import polish_double_peak as p
from scripts import run_double_peak as f

LIMIT = 200
TARGETS = {"paired": 1.099, "strict": 1.009, "ten": 1.099, "one": 1.009}


def target_slacks(err, events, budgets):
    """Return one scaled slack per channel, using the same time masks as replay."""
    loss = np.mean([[p._square(y[1:]) for y in err[:, s]] for s in events], axis=0)
    a = -loss / np.asarray(budgets)[:, None]
    a[:, 0] += 1
    return a


def reversal_slacks(meal, error, sd):
    """Protect the measured-clock decline and bound the local maximum drop.

    Use ordered, post-onset pairs near the observed turn. Independent replay
    still detects the full peak sequence without windows.
    """
    pair = f.dp.pair(meal.measured)
    i, j, k = pair["minutes"]
    y = sd * error
    y[:, 0] += meal.measured
    left, right = max(1, i - 6), min(j + 6, k - 1)
    z = y[left : right + 1, 0]
    end = np.argmax(np.maximum.accumulate(z) - z)
    first = np.argmax(z[: end + 1])
    depth = (y[left + first] - y[left + end]) / pair["dip"]
    change = (y[i] - y[j]) / pair["dip"]
    a = np.stack([change, depth, -depth])
    a[:, 0] += np.array([-0.30, -0.55, 1.95])
    return a


class Protected(f.parent.assess._Interior):
    """Keep all earlier guards and supplement them with per-target limits."""

    def __init__(self, case, point, mode):
        inputs, prior = case
        search = f.parent.pilot.original.source.runner.search
        obj = search.prepare(*inputs, search.SETTINGS["seed"])
        obj.engine.set_resolution(prior["fit"]["rk4_substeps"])
        original = prior["fit"]["parameters"]
        super().__init__(obj, original, "timed")
        f.parent.pilot.recovery._roundoff(self)
        _, ref = self.e.replay({"parameters": original})
        self.budgets_by_target = [
            TARGETS[mode] * ref["per_target"][k] for k in self.e.names
        ]
        self.enforce_dips = mode in {"paired", "strict"}
        self.fn = lambda errors: f.dp.landmarks(self.meals, errors[self.channel])
        self.e.set_resolution(2)
        self.records = self.e.records + [
            self.e.model.record(r) for r in p.removals(obj)
        ]
        self.derivatives = {
            args[-1].size + 1: p._derivative(flow, self.e.model.ca)
            for flow, args in self.records
        }
        self.origin = self.e.vector(point)
        self.units = np.maximum(abs(self.origin), 0.1)
        _, low, high, self.rate, self.gains = f.controls(
            self, "meal3", f.STARTS[0], point
        )
        high[self.gains] = 200 * np.exp(high[self.rate]) / np.sqrt(300.0)
        self.lo, self.hi = self.encode(low), self.encode(high)

    def evaluate(self, z, derivatives=False):
        err, feat, a = super().evaluate(z, derivatives)
        sd = self.e.scale[self.channel]
        values = p.local_features(self.meals, err[self.channel], sd)
        objective = np.vstack([feat, values])
        a[0] = len(objective) * p._square(objective) + p._square(err)
        rates = self.decode(z)
        cap = 200 * np.exp(rates[self.rate]) / np.sqrt(300.0)
        bounds = np.zeros((len(self.gains), a.shape[1]))
        bounds[:, 0] = cap - rates[self.gains]
        if derivatives:
            bounds[:, 1 + self.rate] = cap * self.units[self.rate]
            bounds[np.arange(len(self.gains)), np.array(self.gains) + 1] = -self.units[
                self.gains
            ]
        events = self.slices[: len(self.e.rows)]
        guards = [a, target_slacks(err, events, self.budgets_by_target), bounds]
        if self.enforce_dips:
            guards.extend(
                reversal_slacks(meal, err[self.channel, meal.section], sd)
                for meal in self.meals
            )
        return err, objective, np.vstack(guards)


def refine(case, point, mode):
    """Keep the cascade parameters free and bound each target separately."""
    protected = Protected(case, point, mode)
    r = protected.solve(point, limit=LIMIT)
    r["feasible_saved"] = r["parameters"] is not None
    r["parameters"] = r["parameters"] or r["terminal"]
    return r


def _job(args):
    root, plan, case, mode, start, fit = args
    label = mode + "-" + start
    record = f.checkpoint(
        root / "target-guards",
        label,
        f.content_hash([plan, label]),
        partial(refine, case, fit["parameters"], mode),
    )
    print(label, record["stop"], record["feature_mse"], flush=True)
    return label, record


def run(root: Path, workers: int):
    prior = f.sealed_read(root / "polished.json")
    if (
        prior["artifact_sha256"]
        != "06c36b1f343e5814209144e9884b8afc0b4b693ef5140d936542238fe6e63d21"
        or not 1 <= workers <= 8
    ):
        raise ValueError("Expected original cascade challenge and valid worker count")
    case = f.dp.edit(f.intake()[0], "meal3")
    with f._lock(root / "target-guards"):
        plan = f.sealed_write(
            root / "target-guards-plan.json",
            {
                "upstream": prior["artifact_sha256"],
                "code": f.identity()
                | {
                    x.name: hashlib.sha256(x.read_bytes()).hexdigest()
                    for x in [Path(__file__), Path(p.__file__)]
                },
            },
        )
        jobs = [
            (root, plan, case, mode, s, prior["fits"]["meal3-" + s])
            for mode in TARGETS
            for s in f.STARTS
        ]
        with ProcessPoolExecutor(workers) as pool:
            fits = dict(pool.map(_job, jobs))
        return f.sealed_write(
            root / "target-replay.json", {"plan": plan["artifact_sha256"], "fits": fits}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=f.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
