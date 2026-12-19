"""Exploratory matching-power and observational-alias sensitivity study."""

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

from . import aliases, closure, invariant_study, language, locks, power, projection
from . import causal_assess as ca
from . import projection_study as ps
from .topology import Fact


def evidence(design, issued, c, y, gain):
    env = ca.EqualityEnvelope(design, c["independent_gaussian_sd"])
    atoms = closure.inventory(env)
    if len(atoms) > 8:
        raise ValueError("Unexpected design")
    s = {
        n: sum(1 << i for i, f in enumerate(atoms) if f.source == n) for n in ("u", "v")
    }
    u, v = s["u"], s["v"]
    truth = sum(
        1 << i
        for i, f in enumerate(atoms)
        if f.source not in ({"u", "y", "v"} if gain else {"y", "v"})
    )
    law = projection.Mixture.bank(issued, env.sd, reserve=0.0)
    cache = {}
    raw = []
    for k in range(1 << len(atoms)):
        g = env.partition(ca.closed(closure.decode(atoms, k)))
        if g.tobytes() not in cache:
            plan = power.prepare(design, env, law, g, ps.ALPHA)
            cache[g.tobytes()] = power.p_values(plan, y) <= ps.ALPHA
        raw.append(cache[g.tobytes()])
    result = ps._closed(np.array(raw))
    check, _ = power.assess(design, env, law, y[0], alpha=ps.ALPHA)
    if any(check.consistent(i) == result[i, 0] for i in range(len(result))):
        raise ArithmeticError("Traversal mismatch")
    return {
        "challenge_u": float(result[u].mean()),
        "local_u": float(raw[u].mean()),
        "require_v": float(result[v].mean()),
        "one_or_both": float(result[u | v].mean()),
        "ever_false": float(result[truth].mean()),
        "incompatible": float(result[0].mean()),
    }


def belief(design, issued, c, y, gain):
    law = projection.Mixture.bank(issued, c["independent_gaussian_sd"])
    members = issued["members"]
    ordered = sorted(members)
    supports = [frozenset(Fact(*f) for f in members[k]["support"]) for k in ordered]
    claim = ca._statements(c)["y/forbidden_u"]
    amb = aliases.bounds(claim, supports, aliases.interchangeable(design))
    data, extra, nominal = aliases.weights(law, y, len(ordered))
    both = amb.nominal.any() and not amb.nominal.all()
    if not both:
        return {}
    interval = aliases.posterior(data, extra, amb)
    lo, hi = interval["lower"], interval["upper"]
    midpoint = interval["minimax_brier_forecast"]
    named = nominal @ amb.nominal
    truth = float(gain == 0.0)
    record = aliases.report(c, design, issued, law, y[0])["statements"]["y/forbidden_u"]
    if abs(record["alias_and_outside"]["lower"] - lo[0]) > 1e-8:
        raise ArithmeticError("Inconsistent posterior")
    return {
        "brier_point": float(np.mean((named - truth) ** 2)),
        "brier_mid": float(np.mean((midpoint - truth) ** 2)),
        "confident_wrong_point": float(np.mean(abs(named - truth) > 0.95)),
        "confident_wrong_interval": float(np.mean(hi < 0.05 if truth else lo > 0.95)),
        "confident_correct_interval": float(np.mean(lo > 0.95 if truth else hi < 0.05)),
        "mean_width": float(np.mean(hi - lo)),
        "mean_outside": float(extra.mean()),
    }


def _case(original, study, source, prior, key, idx, draws):
    a, b = ps.generate(ps.CASES[key], idx)
    c = language.interpret(ps.PROMPT, a)
    if original["plan"] != content_hash([study, key, idx]):
        raise ValueError("Changed source")
    with TemporaryDirectory() as temp:
        copy = copytree(source, Path(temp) / "replay")
        before = invariant_study._digest(copy)
        bank = ca.train_bank(copy, c, a)
        if before != invariant_study._digest(copy):
            raise ValueError("Unfinished source study")
    design = [inputs(r) for r in b]
    issued = ca.issue(bank, design, c)
    if (
        original["value"]["receipt"] != content_hash(issued)
        or prior["receipt"] != original["artifact_sha256"]
    ):
        raise ValueError("Issuance changed")
    case = ps.CASES[key]
    y = ca._values([e["targets"] for e in b], c["independent_gaussian_sd"])
    y = y + ps._noise(np.random.default_rng([ps.SEED, idx, 1]), draws, len(b), case.rho)
    stats = evidence(design, issued, c, y, case.gain)
    paired = prior["stats"]["paired"]
    for k in ("challenge_u", "require_v", "ever_false"):
        stats[f"gain_{k}"] = stats[k] - paired[k]
    claims = belief([inputs(r) for r in a] + design, issued, c, y, case.gain)
    return {"tests": stats, "claims": claims}


def _one(q):
    root, source, first, key, seed, pin, study, draws = q
    loc = Path(key) / str(seed)
    original = sealed_read(source / loc / "metrics.json")
    prior = sealed_read(first / loc / "audit.json")
    with _lock(root / loc):
        return locks.stage(
            root / loc,
            "audit",
            content_hash(
                [pin, key, seed, original["artifact_sha256"], prior["artifact_sha256"]]
            ),
            lambda: _case(
                original, study, source / loc, prior["value"], key, seed, draws
            ),
        )


def _summary(rows):
    def summarize(group):
        valid = [r[group] for r in rows if r[group]]
        ans = {"fits": len(valid)}
        if valid:
            for name in valid[0]:
                x = [r[name] for r in valid]
                ans[name] = {
                    "mean": float(np.mean(x)),
                    "across_fit_se": float(np.std(x, ddof=1) / np.sqrt(len(x)))
                    if len(x) > 1
                    else None,
                }
        return ans

    return {k: summarize(k) for k in ("tests", "claims")}


def _code():
    return {
        "analysis": locks.revision("power", "aliases", "allocation_study"),
        "baseline": invariant_study._code(),
    }


def run(root, source, first, workers):
    original = sealed_read(source / "summary.json")
    previous = sealed_read(first / "summary.json")
    if (
        previous["source"] != original["artifact_sha256"]
        or sealed_read(first / "plan.json")["code"] != invariant_study._code()
        or original["plan"] != sealed_read(source / "plan.json")["artifact_sha256"]
        or workers < 1
    ):
        raise ValueError("Incompatible comparison")
    code = _code()
    with _lock(root):
        pin = locks.pin(root, {"previous": previous["artifact_sha256"]}, code)
        jobs = [
            (
                root,
                source,
                first,
                k,
                i,
                pin,
                original["plan"],
                original["evidence_draws_per_fit"],
            )
            for i in range(original["fits_per_scenario"])
            for k in ps.CASES
        ]
        rows = {k: [] for k in ps.CASES}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for job, out in zip(jobs, pool.map(_one, jobs), strict=True):
                rows[job[3]].append(out)
        if code != _code():
            raise ValueError("Code changed")
        return sealed_write(
            root / "summary.json",
            {
                "plan": pin,
                "exploratory": True,
                "cases": {k: _summary(v) for k, v in rows.items()},
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "first"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.source, args.first, args.workers)["artifact_sha256"])
