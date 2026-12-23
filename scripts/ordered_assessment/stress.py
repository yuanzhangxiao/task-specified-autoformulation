"""Fresh paired noise experiments for whole-event rank inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import assessment, bank, exchange, simulate, storage


def panels(src: simulate.Source, truth: int, rng: np.random.Generator):
    d = src.d
    x = src.matrices[truth]
    n, m = len(d.a), len(d.b)
    mu = x @ rng.standard_normal(x.shape[1])
    eps = rng.standard_normal((n + m, d.steps))
    scale = np.sqrt(3 / rng.chisquare(5, (n + m, 1)))
    u = np.vstack([d.a, d.b])[:, d.query, 1:]
    ar = simulate.noise(eps, 0.8)
    errors = {
        "independent": eps.ravel(),
        "serial": ar,
        "heavy": (scale * ar.reshape(eps.shape)).ravel(),
        "biased": ar + 0.75 * u.ravel(),
    }
    return {k: np.split(mu + e, [n * d.steps]) for k, e in errors.items()}


def block(truth: int, start: int, cfg: dict):
    src = simulate.Source.build("matched")
    study = storage.settings()
    review = assessment.Review.prepare(
        src.d, cfg["working_family"], study, study["synthetic_grid"]
    )
    test = exchange.OrderTest.prepare(review.bank, cfg)
    systems = []
    for i in range(start, start + cfg["block"]):
        uid = 3 * i + truth
        obs = panels(src, truth, storage.stream(cfg, "observations", uid))
        if set(obs) != set(cfg["controls"]):
            raise ValueError("Conditions do not match plan")
        orders = test.groups.orders(cfg, storage.stream(cfg, "permutations", uid))
        systems.append(
            {
                k: exchange.decide(
                    review, test, a, b, orders, storage.stream(cfg, "diagonal", uid)
                )
                for k, (a, b) in obs.items()
            }
        )
    return {
        "truth": bank.CLASSES[truth],
        "start": start,
        "assignments": test.groups.size,
        "rows": systems,
    }


def _work(args):
    root, plan, truth, start, cfg = args
    name = f"{bank.CLASSES[truth]}-{start:04d}"
    record = locks.stage(root / "blocks", name, plan, lambda: block(truth, start, cfg))
    if (
        record["truth"] != bank.CLASSES[truth]
        or record["start"] != start
        or len(record["rows"]) != cfg["block"]
    ):
        raise ValueError("Unexpected block")
    return name, content_hash({"plan": plan, "value": record})


def jobs(root, plan, cfg):
    if not cfg["per_truth"] or cfg["per_truth"] % cfg["block"]:
        raise ValueError("Incomplete study")
    for start in range(0, cfg["per_truth"], cfg["block"]):
        for truth in range(3):
            yield root, plan, truth, start, cfg


def run(root: Path, workers: int, smoke: bool):
    cfg = exchange.settings()
    if smoke:
        cfg.update(per_truth=2, block=2)
    with _lock(root):
        plan = storage.bind(
            root, {"conditions": cfg, "smoke": smoke}, "simulate", "exchange", "stress"
        )
        hashes = dict(storage.parallel(_work, list(jobs(root, plan, cfg)), workers))
        index = ids.write(
            root / "manifest.json", {"plan": plan, "blocks": hashes, "smoke": smoke}
        )
        return {
            "manifest": index[ids.DIGEST],
            "systems": len(hashes) * cfg["block"],
            "conditions": cfg["controls"],
        }


def checked(root: Path, digest: str):
    index = ids.read(root / "manifest.json", digest)
    cfg = exchange.settings()
    plan = ids.read(root / "plan.json", index["plan"])
    if index["smoke"] or plan["config"]["options"] != {
        "conditions": cfg,
        "smoke": False,
    }:
        raise ValueError("Unregistered run")
    if len(index["blocks"]) * cfg["block"] != 3 * cfg["per_truth"]:
        raise ValueError("Missing blocks")
    for _, pin, t, start, _ in jobs(root, index["plan"], cfg):
        name = f"{bank.CLASSES[t]}-{start:04d}"
        r = ids.read(root / "blocks" / (name + ".json"), index["blocks"][name])
        v = r["value"]
        if (
            r["plan"] != pin
            or v["truth"] != bank.CLASSES[t]
            or v["start"] != start
            or len(v["rows"]) != cfg["block"]
        ):
            raise ValueError("Invalid stress replicate")
        yield v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
