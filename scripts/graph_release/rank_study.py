"""Fresh Gaussian cohorts for the registered finite-rank comparison."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash

from . import causal_assess as ca
from . import closure, invariant, invariant_study, language, locks, projection, rank
from . import projection_study as ps

SEED = 4931201
DRAWS = 1024
MC = rank.Plan()


def _evaluate(case, law, env, y, seed, plan):
    atoms = closure.inventory(env)
    if len(atoms) > 8:
        raise ValueError("Controlled study inventory exceeded")
    masks = 1 << len(atoms)
    active = {"v", "y"} if not case.gain else {"u", "v", "y"}
    truth = sum(1 << i for i, f in enumerate(atoms) if f.source not in active)
    u = sum(1 << i for i, f in enumerate(atoms) if f.source == "u")
    v = sum(1 << i for i, f in enumerate(atoms) if f.source == "v")
    raw = np.zeros((2, masks, len(y)), bool)
    cache = {}
    result = {}
    for k in range(masks):
        labels = env.partition(ca.closed(closure.decode(atoms, k)))
        key = labels.tobytes()
        if key not in cache:
            rng = np.random.default_rng([SEED, seed, 1, k])
            cache[key] = rank.local(plan, law, labels, y, rng)
        a, b, draws = cache[key]
        raw[:, k] = a, b
        if k == u:
            result["draws_at_ban"] = float(np.mean(draws))
            result["rank_local_u"] = float(b.mean())
    for method, decisions in zip(("fixed", "rank"), raw, strict=True):
        closed = ps._closed(decisions)
        verified = invariant.traverse(atoms, lambda k, d=decisions: d[k, 0])
        if any(verified.consistent(k) == closed[k, 0] for k in range(masks)):
            raise ArithmeticError("Different sparse and exhaustive decisions")
        for field, k in (
            ("challenge_u", u),
            ("ever_false", truth),
            ("require_v", v),
            ("group", u | v),
            ("incompatible", 0),
        ):
            result[method + "_" + field] = float(closed[k].mean())
    result["gain"] = result["rank_challenge_u"] - result["fixed_challenge_u"]
    return {
        "metrics": result,
        "partitions": len(cache),
        "decisions": content_hash(np.packbits(raw).tolist()),
    }


def _trial(source, parent, key, seed):
    case = ps.CASES[key]
    original = sealed_read(source / "metrics.json")
    if original["plan"] != content_hash([parent, key, seed]):
        raise ValueError("Mismatched source roster")
    a, b = ps.generate(case, seed)
    c = language.interpret(ps.PROMPT, a)
    with TemporaryDirectory() as temp:
        copy = copytree(source, Path(temp) / "audit")
        before = invariant_study._digest(copy)
        bank = ca.train_bank(copy, c, a)
        if before != invariant_study._digest(copy):
            raise ValueError("Missing original training stages")
    design = [inputs(r) for r in b]
    issued = ca.issue(bank, design, c)
    if original["value"]["receipt"] != content_hash(issued):
        raise ValueError("Different forecasts")
    sd = c["independent_gaussian_sd"]
    law = projection.Mixture.bank(issued, sd)
    env = ca.EqualityEnvelope(design, sd)
    mean = ca._values([r["targets"] for r in b], sd)
    rng = np.random.default_rng([SEED, seed, 0])
    y = mean + ps._noise(rng, DRAWS, len(b), case.rho)
    return _evaluate(case, law, env, y, seed, MC) | {"forecast": content_hash(issued)}


def _one(job):
    root, source, parent, pin, key, idx = job
    record = sealed_read(source / "metrics.json")
    with _lock(root):
        return locks.stage(
            root,
            "result",
            content_hash([pin, key, idx, record["artifact_sha256"]]),
            lambda: _trial(source, parent, key, idx),
        )


def _summarize(rows):
    out = {}
    for field in rows[0]["metrics"]:
        x = [r["metrics"][field] for r in rows]
        out[field] = {
            "mean": float(np.mean(x)),
            "across_fit_se": float(np.std(x, ddof=1) / np.sqrt(len(x)))
            if len(x) > 1
            else None,
        }
    return out


def _code():
    return {
        "rank": locks.revision("rank", "rank_study"),
        "source": invariant_study._code(),
    }


def run(root: Path, source: Path, workers: int = 1):
    parent = sealed_read(source / "plan.json")
    results = sealed_read(source / "summary.json")
    origin = parent["artifact_sha256"]
    config = parent["config"]
    if (
        parent["code"] != ps._code()
        or results["plan"] != origin
        or config["seed"] != ps.SEED
        or config["risk"] != MC.reject_ranks / MC.total
        or workers < 1
        or source.resolve() in [root.resolve(), *root.resolve().parents]
    ):
        raise ValueError("Use a verified separate conditional study")
    code = _code()
    with _lock(root):
        pin = locks.pin(
            root,
            {
                "study": results["artifact_sha256"],
                "seed": SEED,
                "draws": DRAWS,
                "rule": asdict(MC),
            },
            code,
        )
        jobs = [
            (root / key / str(idx), source / key / str(idx), origin, pin, key, idx)
            for idx in range(config["fits"])
            for key in ps.CASES
        ]
        values = {key: [] for key in ps.CASES}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for job, row in zip(jobs, pool.map(_one, jobs), strict=True):
                values[job[4]].append(row)
                if job[4] == list(ps.CASES)[-1]:
                    print("Verified fit group", job[5] + 1, flush=True)
        for a, b in zip(values["moderate"], values["shared_discrepancy"], strict=True):
            if a["decisions"] != b["decisions"]:
                raise ArithmeticError("Common shift changed conclusions")
        if _code() != code:
            raise ValueError("Changed calibration study")
        return sealed_write(
            root / "summary.json",
            {
                "plan": pin,
                "theory": MC.performance(),
                "fits": config["fits"],
                "draws": DRAWS,
                "cases": {key: _summarize(rows) for key, rows in values.items()},
                "replay": content_hash(values),
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.source, args.workers)["artifact_sha256"])
