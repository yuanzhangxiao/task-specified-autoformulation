"""Contrast-only Gaussian and whole-event tests on identical frozen ODE fits."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash

from . import causal_assess as ca
from . import closure, invariant, language, locks, projection
from . import projection_study as ps

MODES = ("marginal", "paired")


def _batch(case, design, sd, issued, y):
    env = ca.EqualityEnvelope(design, sd)
    atoms = closure.inventory(env)
    if len(atoms) > 8:
        raise ValueError("Study roster exceeded")
    active = {"v", "y"} if not case.gain else {"u", "v", "y"}
    truth = sum(1 << i for i, f in enumerate(atoms) if f.source not in active)
    u = sum(1 << i for i, f in enumerate(atoms) if f.source == "u")
    v = sum(1 << i for i, f in enumerate(atoms) if f.source == "v")
    laws = [projection.Mixture.bank(issued, sd, reserve=r) for r in (0.1, 0.0)]
    raw = np.zeros((2, 1 << len(atoms), len(y)), bool)
    plans = {}
    for k in range(raw.shape[1]):
        g = env.partition(ca.closed(closure.decode(atoms, k)))
        key = g.tobytes()
        if key not in plans:
            a = invariant.marginal(laws[0], g, y)
            p = projection.score(laws[0], projection.Projection.build(g), y).profile
            if np.any(a < p - 1e-8 * (1 + np.abs(p))):
                raise ArithmeticError("Profile exceeded marginal")
            plan = invariant.pair_plan(design, laws[1], g)
            t = invariant.signs(plan, y)
            plans[key] = (
                np.stack([invariant.separated(a, ps.ALPHA), t.p <= ps.ALPHA]),
                plan.describe(),
            )
        raw[:, k] = plans[key][0]
        if k == u:
            pairs = len(plans[key][1]["pairs"])
    stats = {}
    for rule, part, law in zip(MODES, raw, laws, strict=True):
        z = ps._closed(part)
        sparse, _ = invariant.assess(design, env, law, y[0], rule=rule, alpha=ps.ALPHA)
        if any(z[k, 0] == sparse.consistent(k) for k in range(len(z))):
            raise ArithmeticError("Budgeted traversal differs")
        stats[rule] = {
            "challenge_u": float(z[u].mean()),
            "require_v": float(z[v].mean()),
            "one_or_both": float(z[u | v].mean()),
            "ever_false": float(z[truth].mean()),
            "incompatible": float(z[0].mean()),
            "digest": content_hash(np.packbits(z).tolist()),
            "tested_first": sparse.evaluated,
        }
    return {"stats": stats, "pairs_at_ban": pairs}


def _digest(folder):
    return {
        str(p.relative_to(folder)): content_hash(p.read_text())
        for p in folder.rglob("*.json")
    }


def _run(source: Path, parent: str, key: str, seed: int, draws: int):
    case = ps.CASES[key]
    a, b = ps.generate(case, seed)
    c = language.interpret(ps.PROMPT, a)
    original = sealed_read(source / "metrics.json")
    if original["plan"] != content_hash([parent, key, seed]):
        raise ValueError("Unmatched training receipt")
    design = [inputs(r) for r in b]
    # Replay privately so no code path can modify the registered source.
    with TemporaryDirectory() as temp:
        copy = copytree(source, Path(temp) / "audit")
        before = _digest(copy)
        bank = ca.train_bank(copy, c, a)
        if before != _digest(copy):
            raise ValueError(
                "Assessment requires completed, unchanged fitting checkpoints"
            )
    issued = ca.issue(bank, design, c)
    if original["value"]["receipt"] != content_hash(issued):
        raise ValueError("Mismatched forecast")
    sd = c["independent_gaussian_sd"]
    rng = np.random.default_rng([ps.SEED, seed, 1])
    y = ca._values([r["targets"] for r in b], sd) + ps._noise(
        rng, draws, len(b), case.rho
    )
    results = _batch(case, design, sd, issued, y)
    for v in results["stats"].values():
        v["vs_conditioned"] = (
            v["challenge_u"] - original["value"]["stats"]["conditioned"]["challenge_u"]
        )
    return results | {"receipt": original["artifact_sha256"]}


def _one(job):
    root, source, pin, parent, key, seed, draws = job
    location = root / key / str(seed)
    base = source / key / str(seed)
    model = sealed_read(base / "metrics.json")["artifact_sha256"]
    with _lock(location):
        return locks.stage(
            location,
            "audit",
            content_hash([pin, key, seed, model]),
            lambda: _run(base, parent, key, seed, draws),
        )


def _summary(rows):
    def summarize(x):
        return {
            "mean": float(np.mean(x)),
            "across_fit_se": float(np.std(x, ddof=1) / np.sqrt(len(x)))
            if len(x) > 1
            else None,
        }

    summary = {"informative_pairs_at_ban": summarize([r["pairs_at_ban"] for r in rows])}
    for rule in MODES:
        stats = [r["stats"][rule] for r in rows]
        summary[rule] = {
            k: summarize([r[k] for r in stats]) for k in stats[0] if k != "digest"
        }
    return summary


def _code():
    return {
        "study": locks.revision("invariant", "invariant_study"),
        "parent": ps._code(),
    }


def run(root: Path, source: Path, *, workers: int = 1):
    parent = sealed_read(source / "plan.json")
    summary = sealed_read(source / "summary.json")
    plan = parent["artifact_sha256"]
    policy = parent["config"]
    if (
        parent["code"] != ps._code()
        or summary["plan"] != plan
        or policy["seed"] != ps.SEED
        or policy["risk"] != ps.ALPHA
        or workers < 1
        or root.resolve() == source.resolve()
    ):
        raise ValueError(
            "Use an unchanged conditional study and a separate output folder"
        )
    fits, draws = policy["fits"], policy["draws"]
    code = _code()
    with _lock(root):
        pin = locks.pin(
            root, {"study": summary["artifact_sha256"], "rules": list(MODES)}, code
        )
        jobs = [
            (root, source, pin, plan, key, i, draws)
            for i in range(fits)
            for key in ps.CASES
        ]
        results = {key: [] for key in ps.CASES}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for q, r in zip(jobs, pool.map(_one, jobs), strict=True):
                key = q[4]
                results[key].append(r)
                if key == list(ps.CASES)[-1]:
                    print("Replayed fitting group", q[5] + 1, flush=True)
        for a, b in zip(
            results["moderate"], results["shared_discrepancy"], strict=True
        ):
            for rule in MODES:
                if a["stats"][rule]["digest"] != b["stats"][rule]["digest"]:
                    raise ArithmeticError("Decision changed under a common shift")
        if code != _code():
            raise ValueError("Changed study code")
        return sealed_write(
            root / "summary.json",
            {
                "plan": pin,
                "paired_draws_per_scenario": fits * draws,
                "source": summary["artifact_sha256"],
                "cases": {k: _summary(v) for k, v in results.items()},
                "shift_invariance": "verified all decisions",
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(run(args.root, args.source, workers=args.workers)["artifact_sha256"])
