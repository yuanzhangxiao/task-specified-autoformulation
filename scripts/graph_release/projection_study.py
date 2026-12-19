"""Calibrate simultaneous mechanism statements from real A-only ODE fits.

This simulation is independent of the benchmark suites. Each code path for
construction sees noisy training observations and a public prompt only.
Evaluation knows the generator. No simulator is passed to construction.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash

from . import (
    assessment,
    bayes,
    closure,
    language,
    locks,
    projection,
    specification,
)
from . import (
    causal_assess as ca,
)
from .topology import Fact

PROMPT = (
    "Predict y. Use measured initial conditions. u cannot influence y. "
    "v must influence y. Gaussian SD for y = 0.1."
)
ALPHA = 0.025
SEED = 221219
SD = 0.1
STEPS = 16


@dataclass(frozen=True)
class Scenario:
    gain: float
    mode: str = "crossed"
    offset: float = 0.0
    rho: float = 0.0


CASES = {
    "ban_correct": Scenario(0.0),
    "small": Scenario(0.045),
    "moderate": Scenario(0.085),
    "strong": Scenario(0.25),
    "shared_discrepancy": Scenario(0.085, offset=0.35),
    "indistinguishable": Scenario(0.0, "alias"),
    "different_starts": Scenario(0.25, "different"),
    "unseen_in_fit": Scenario(0.25, "zero"),
    "correlated_null": Scenario(0.0, rho=0.85),
}


def _event(case: Scenario, idx: int, fit: bool) -> dict:
    t = np.linspace(0.0, 1.0, STEPS + 1)
    amp = [-1.0, 1.0][idx % 2]
    b = [-1.0, 0.0, 1.0][(idx // 2) % 3]
    u = amp * ((t >= 0.125) & (t < 0.5))
    v = b * ((t >= 0.25) & (t < 0.75))
    if fit:
        u = amp * ((t >= (1 + idx // 6) / 16) & (t < (9 + idx // 6) / 16))
        v = b * ((t >= 0.125) & (t < 0.875))
        if case.mode == "zero":
            u *= 0
    if case.mode == "alias":
        u = v.copy()
    start = 0.08 * idx if case.mode == "different" and not fit else 0.0
    y = [start]
    decay = np.exp(-4.0 / STEPS)
    for p, q in zip(u[:-1], v[:-1], strict=True):
        y.append(float(decay * y[-1] + (1.0 - decay) * (case.gain * p + 0.6 * q)))
    if not fit and case.offset:
        y = (np.array(y) + case.offset * (1.0 - np.exp(-4 * t))).tolist()
    return {
        "time": t.tolist(),
        "inputs": {"u": u.tolist(), "v": v.tolist()},
        "auxiliaries": {},
        "covariates": {},
        "targets": {"y": y},
    }


def generate(case: Scenario, seed: int) -> tuple[list[dict], list[dict]]:
    """Assign schedules by fixed split. Return noisy A and noise-free means on B."""
    ids = [{"trajectory_id": f"train_{i:03}"} for i in range(24)]
    a, b = assessment.split(ids)
    rng = np.random.default_rng([SEED, seed, 0])
    fit = []
    for i, r in enumerate(a):
        row = r | _event(case, i, True)
        noise = _noise(rng, 1, 1, case.rho).ravel()
        row["targets"]["y"][1:] = (
            np.array(row["targets"]["y"][1:]) + SD * noise
        ).tolist()
        fit.append(row)
    return fit, [r | _event(case, i, False) for i, r in enumerate(b)]


def _noise(rng, draws, n, rho):
    z = rng.standard_normal((draws, n, STEPS))
    if rho:
        for t in range(1, STEPS):
            z[:, :, t] = rho * z[:, :, t - 1] + np.sqrt(1 - rho**2) * z[:, :, t]
    return z.reshape(draws, -1)


def _posterior(issued, y: np.ndarray, c: dict):
    """Exact mixture over named A-fitted point forecasts. No outside labels."""
    members = issued["members"]
    keys = sorted(members)
    support = [frozenset(Fact(*x) for x in members[k]["support"]) for k in keys]
    label = np.array(
        [not ({Fact("u", "y"), Fact("u", "y", "initial")} & g) for g in support]
    )
    if not label.any() or label.all():
        return None
    law = projection.Mixture.bank(issued, c["independent_gaussian_sd"], reserve=0.0)
    density = np.array([-0.5 * np.sum((y - v) ** 2, axis=1) for v in law.means]).T
    post = bayes.normalize(law.log_weights + density)
    return np.minimum(1.0, np.exp(logsumexp(post[:, label], axis=1)))


def _closed(raw: np.ndarray) -> np.ndarray:
    """All supersets must be significant. Subset transform in K 2^K time."""
    out = raw.copy()
    width = len(out)
    if width < 1 or width & (width - 1) or out.dtype != bool:
        raise ValueError("Expected Boolean intersection decisions")
    stride = 1
    while stride < width:
        view = out.reshape(-1, 2, stride, out.shape[1])
        view[:, 0] &= view[:, 1]
        stride *= 2
    return out


def _batch(case, env, law, y):
    atoms = closure.inventory(env)
    if len(atoms) > 8:
        raise ValueError("Study designed for at most eight distinctions")
    n = 1 << len(atoms)
    active = {"v", "y"} if not case.gain else {"u", "v", "y"}
    truth = sum(1 << i for i, f in enumerate(atoms) if f.source not in active)
    key_u = sum(1 << i for i, f in enumerate(atoms) if f.source == "u")
    key_v = sum(1 << i for i, f in enumerate(atoms) if f.source == "v")
    maps = {}
    logs = law.density(y)
    raw = np.zeros((2, n, len(y)), bool)
    for k in range(n):
        groups = env.partition(ca.closed(closure.decode(atoms, k)))
        code = groups.tobytes()
        if code not in maps:
            s = projection.score(law, projection.Projection.build(groups), y, logs=logs)
            # Same conservative roundoff guards as individual inference.
            threshold = projection.threshold(ALPHA)
            maps[code] = np.stack(
                [
                    s.profile
                    > threshold + 1.0e-10 * (1 + np.abs(s.profile) + threshold),
                    s.conditioned
                    > threshold
                    + 1.0e-10
                    * (1 + np.abs(s.profile) + np.abs(s.nuisance) + threshold),
                ]
            )
        raw[:, k] = maps[code]
    profile, conditional = (_closed(r) for r in raw)
    if np.any(profile & ~conditional):
        raise ArithmeticError("Conditional dominance failed")
    # Independent verification with the real budgeted graph routine.
    first = closure.test_graphs(env, law, y[0], alpha=ALPHA)
    if any(conditional[k, 0] == first.consistent(k) for k in range(n)):
        raise ArithmeticError("Lattice replay differs")
    values = {}
    for name, z in (("profile", profile), ("conditioned", conditional)):
        values[name] = {
            "ever_false": float(z[truth].mean()),
            "challenge_u": float(z[key_u].mean()),
            "require_v": float(z[key_v].mean()),
            "one_or_both": float(z[key_u | key_v].mean()),
            "unresolved_u": float((~z[key_u]).mean()),
            "incompatible": float(z[0].mean()),
        }
    return values, first, len(maps)


def _b_sample(rows, noise):
    return [
        r
        | {
            "targets": {
                "y": [
                    r["targets"]["y"][0],
                    *(np.array(r["targets"]["y"][1:]) + SD * x).tolist(),
                ]
            }
        }
        for r, x in zip(rows, noise.reshape(-1, STEPS), strict=True)
    ]


def _run(root: Path, case: Scenario, seed: int, draws: int) -> dict:
    a, b = generate(case, seed)
    c = language.interpret(PROMPT, a)
    if assessment.split(a + b) != (a, b):
        raise ArithmeticError("Fitting and evidence events overlapped")
    bank = ca.train_bank(root, c, a)
    issued = ca.issue(bank, [inputs(r) for r in b], c)
    sd = c["independent_gaussian_sd"]
    law = projection.Mixture.bank(issued, sd)
    env = ca.EqualityEnvelope([inputs(r) for r in b], sd)
    rng = np.random.default_rng([SEED, seed, 1])
    eps = _noise(rng, draws, len(b), case.rho)
    mean = ca._values([r["targets"] for r in b], sd)
    y = mean + eps
    stats, first, distinct = _batch(case, env, law, y)
    assessment_rows = _b_sample(b, eps[0])
    check = ca.probabilities(c, assessment_rows, issued)
    prob = _posterior(issued, y, c)
    truth = float(case.gain == 0.0)
    reported = check["statements"]["y/forbidden_u"]["posterior_named"]
    if (prob is None) != (reported is None) or (
        prob is not None and abs(prob[0] - reported) > 1.0e-8
    ):
        raise ArithmeticError("Posterior differs from the release")
    posterior = (
        {}
        if prob is None
        else {
            "brier": float(np.mean((prob - truth) ** 2)),
            "confident_wrong": float(np.mean(abs(prob - truth) > 0.95)),
            "mean": float(np.mean(prob)),
        }
    )
    return {
        "fits": len(bank["fitted"]),
        "issued": len(issued["members"]),
        "stats": stats,
        "posterior": posterior,
        "receipt": content_hash(issued),
        "partitions": distinct,
        "example": specification.reflect(c, first),
        "queries": first.evaluated,
        "atoms": len(first.atoms),
    }


def _one(job: tuple):
    root, key, seed, draws, pin = job
    folder = root / key / str(seed)
    with _lock(folder):
        return locks.stage(
            folder,
            "metrics",
            content_hash([pin, key, seed]),
            lambda: _run(folder, CASES[key], seed, draws),
        )


def _aggregate(replicas: list[dict]) -> dict:
    def summarize(metrics):
        if not metrics:
            return {}
        out = {}
        for key in metrics[0]:
            x = np.array([t[key] for t in metrics])
            out[key] = {
                "mean": float(x.mean()),
                "across_fit_se": float(x.std(ddof=1) / np.sqrt(len(x)))
                if len(x) > 1
                else None,
            }
        return out

    paired = [
        {
            "power_gain": r["stats"]["conditioned"]["challenge_u"]
            - r["stats"]["profile"]["challenge_u"]
        }
        for r in replicas
    ]
    probs = [r["posterior"] for r in replicas if r["posterior"]]
    return {
        name: summarize([r["stats"][name] for r in replicas])
        for name in ("profile", "conditioned")
    } | {
        "posterior": summarize(probs),
        "both_labels": len(probs),
        "paired": summarize(paired),
        "fit_summary": summarize(
            [
                {k: r[k] for k in ("fits", "issued", "queries", "partitions", "atoms")}
                for r in replicas
            ]
        ),
    }


def _code():
    return {
        "source": locks.revision("projection_study"),
        "analysis": specification.implementation(),
    }


def run(root: Path, *, fits: int = 24, draws: int = 1000, workers: int = 1) -> dict:
    if min(fits, draws, workers) < 1:
        raise ValueError("Need positive study sizes")
    code = _code()
    with _lock(root):
        pin = locks.pin(
            root, {"fits": fits, "draws": draws, "seed": SEED, "risk": ALPHA}, code
        )
        jobs = [(root, key, r, draws, pin) for r in range(fits) for key in CASES]
        results = {key: [] for key in CASES}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for q, row in zip(jobs, pool.map(_one, jobs), strict=True):
                results[q[1]].append(row)
                if q[1] == list(CASES)[-1]:
                    print("Completed fit group", q[2] + 1, flush=True)
        if _code() != code:
            raise ValueError("Analysis changed")
        return sealed_write(
            root / "summary.json",
            {
                "plan": pin,
                "fits_per_scenario": fits,
                "evidence_draws_per_fit": draws,
                "cases": {k: _aggregate(v) for k, v in results.items()},
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--fits", type=int, default=24)
    cli.add_argument("--draws", type=int, default=1000)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(
        run(args.root, fits=args.fits, draws=args.draws, workers=args.workers)[
            "artifact_sha256"
        ]
    )
