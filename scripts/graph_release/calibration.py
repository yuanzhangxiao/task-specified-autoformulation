"""Known-truth, training-only audit of statements, graph tests and omissions.

No private model or application data. Four programs for two controlled inputs.
The scorer receives predictions and the design, never a simulator label.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import beta

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write

from . import bayes, budget, evidence, locks
from .contrasts import design
from .topology import Fact, Graph

T = 20
ALPHA = 0.05
RELIABILITY = 0.8
SCENARIOS = ("independent", "weak", "aliased", "omitted", "correlated", "understated")
CLAIM_U = bayes.Claim((frozenset({Fact("u", "y")}),))
CLAIM_V = bayes.Claim((frozenset({Fact("v", "y", "memory")}),))


def _filtered(x: np.ndarray, rate: float) -> np.ndarray:
    """Exact first-order filter of a linearly interpolated signal at unit steps."""
    out = np.zeros_like(x)
    for i in range(1, T + 1):
        out[:, i] = (
            np.exp(-rate) * out[:, i - 1]
            - np.expm1(-rate) * x[:, i - 1]
            + (1 + np.expm1(-rate) / rate) * (x[:, i] - x[:, i - 1])
        )
    return out


def _inputs(case: str) -> list[dict]:
    t = np.arange(T + 1)
    strength = 0.11 if case == "weak" else 1.0
    programs = []
    for i, (a, b) in enumerate(product((0.0, 1.0), repeat=2)):
        u = strength * a * ((t > 1) & (t <= 8))
        v = u if case == "aliased" else strength * b * ((t > 5) & (t <= 14))
        programs.append(
            {
                "trajectory_id": f"train_{i}",
                "time": t.tolist(),
                "inputs": {"u": u.tolist(), "v": v.tolist()},
                "auxiliaries": {},
                "covariates": {},
                "targets": {"y": [0.0] * (T + 1)},
            }
        )
    return programs


def _support(drivers: tuple[int, ...]) -> frozenset[Fact]:
    g = Graph()
    for name, kind in zip(("u", "v"), drivers, strict=True):
        if kind == 1:
            g |= Graph(edges=frozenset({(name, "y")}))
        if kind == 2:
            state = f"filter_{name}"
            g |= Graph(frozenset({state}), frozenset({(name, state), (state, "y")}))
    return g.support(frozenset({"y"}))


def branches(rows: list[dict]) -> tuple[tuple[bayes.Branch, ...], bayes.Branch]:
    """All nine crosses of absent, current or retained influence and one stress law."""
    u, v = [np.array([r["inputs"][k] for r in rows], float) for k in ("u", "v")]
    drift = np.broadcast_to(1.0 - np.exp(-np.arange(T + 1) / 6), u.shape)

    def make(name, kind, features):
        x = np.stack([col[:, 1:].ravel() for col in features], axis=1)
        return bayes.Branch(name, _support(kind), np.zeros(len(x)), x)

    bank = []
    for i, j in product(range(3), repeat=2):
        features = [drift]
        for x, k in ((u, i), (v, j)):
            if k:
                features.append(2.5 * (x if k == 1 else _filtered(x, 0.4)))
        bank.append(make(f"{i}{j}", (i, j), features))
    # A distinct delayed response outside all nine candidate subspaces.
    extra = make(
        "unavailable",
        (2, 2),
        [
            drift,
            9.0 * (_filtered(u, 0.19) - _filtered(u, 1.8)),
            9.0 * (_filtered(v, 0.19) - _filtered(v, 1.8)),
        ],
    )
    return tuple(bank), extra


def _events(rows, flat):
    shaped = flat.reshape(len(rows), T)
    return [
        r | {"targets": {"y": [0.0, *a.tolist()]}}
        for r, a in zip(rows, shaped, strict=True)
    ]


def _cut_scores(rows, y: np.ndarray, bank: tuple[bayes.Branch, ...]) -> np.ndarray:
    """Batch the exact symmetric cut test over repetitions, not independent pairs."""
    samples = y.reshape(len(y), len(rows), T)
    comparisons = design(rows)
    total = np.zeros((len(y), len(bank), T + 1))
    for c in comparisons:
        idx = np.asarray(c.indices)
        d = (samples[:, c.right, idx - 1] - samples[:, c.left, idx - 1]) / np.sqrt(2.0)
        seq = evidence.log_components(d, 0.0, np.empty((0, T)), np.empty(0))
        lookup = np.searchsorted(idx, np.arange(T + 1), side="right")
        log_e = np.column_stack((np.zeros(len(y)), seq))[:, lookup]
        q = np.exp(np.minimum(0.0, log_e + np.log(ALPHA / len(comparisons))))
        for i, b in enumerate(bank):
            if not b.support & c.clause:
                total[:, i] += q
    flags = total.max(axis=2) >= 1
    audit = evidence.screen(_events(rows, y[0]), {"y": 1.0}, alpha=ALPHA)
    if [audit.obstruction(b.support) is not None for b in bank] != flags[0].tolist():
        raise AssertionError("Vectorized assessment differs from single-graph test")
    return flags


def _metric(binary) -> dict:
    k = int(np.sum(binary))
    n = int(np.size(binary))
    if not n:
        return {"n": 0, "rate": None}
    return {
        "n": n,
        "count": k,
        "rate": k / n,
        "lo": 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)),
        "hi": 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k)),
    }


def _calibration(probability, truth) -> dict:
    bins = np.minimum(9, (probability * 10).astype(int))
    reliability = []
    for b in range(10):
        members = bins == b
        if members.any():
            reliability.append(
                {
                    "bin": b,
                    "n": int(members.sum()),
                    "average": float(probability[members].mean()),
                    "frequency": float(truth[members].mean()),
                }
            )
    return {
        "brier": float(np.mean((truth - probability) ** 2)),
        "calibration_error": sum(
            r["n"] * abs(r["average"] - r["frequency"]) for r in reliability
        )
        / len(truth),
        "reliability": reliability,
        "confident_error": _metric(
            (probability > 0.95) & ~truth | (probability < 0.05) & truth
        ),
    }


def _budget(marginal, upper, log_prior, claims, post) -> dict:
    checks = []
    for i in range(min(len(post), 200)):
        result = budget.bounded_search(
            log_prior[i],
            upper[i],
            lambda j, k=i: marginal[k, j],
            claims,
            tolerance=0.01,
            alpha=ALPHA,
            require_exclusion=True,
        )
        skipped = sorted(set(range(len(upper[i]))) - set(result.evaluated))
        actual = float(post[i, skipped].sum())
        error = max(
            max(lo - float(post[i, mask].sum()), float(post[i, mask].sum()) - hi, 0.0)
            for mask, (lo, hi) in zip(claims, result.intervals, strict=True)
        )
        if (
            actual > result.tv_bound + 1e-10
            or error > 1e-10
            or not set(skipped) <= set(result.excluded)
        ):
            raise AssertionError("Uncertified skipped model or posterior")
        checks.append((len(skipped), actual, result.tv_bound, error))
    return {
        "complete_comparisons": len(checks),
        "branches": len(upper[0]),
        "mean_skipped": float(np.mean(checks, axis=0)[0]),
        "max_tv": float(np.max(checks, axis=0)[1]),
        "max_bound": float(np.max(checks, axis=0)[2]),
        "max_interval_violation": float(np.max(checks, axis=0)[3]),
    }


def simulate(case: str, n: int, seed: int) -> tuple:
    """A matched prior-predictive experiment, plus deliberate violations."""
    if case not in SCENARIOS or n < 1:
        raise ValueError("Unknown scenario or invalid sample count")
    rng = np.random.default_rng(seed)
    rows = _inputs(case)
    bank, extra = branches(rows)
    all_branches = (*bank, extra)
    truth_index = rng.integers(len(bank), size=n)
    if case == "omitted":
        truth_index[:] = len(bank)
    u, v = [
        np.array([c.holds(b.support) for b in all_branches]) for c in (CLAIM_U, CLAIM_V)
    ]
    true_u, true_v = u[truth_index], v[truth_index]
    # One noisy binary sentence per property. Each can be a prohibition.
    s_u = true_u ^ (rng.random(n) > RELIABILITY)
    s_v = true_v ^ (rng.random(n) > RELIABILITY)
    u, v = u[:-1], v[:-1]
    lp = bayes.statement_update(np.zeros(len(bank)), u, s_u, RELIABILITY)
    lp = bayes.statement_update(lp, v, s_v, RELIABILITY)
    observations = rng.normal(size=(n, len(rows) * T))
    if case == "correlated":
        a = observations.reshape(n, len(rows), T)
        for i in range(1, T):
            a[:, :, i] = 0.85 * a[:, :, i - 1] + np.sqrt(1 - 0.85**2) * a[:, :, i]
    if case == "understated":
        observations *= 2.0
    means = np.zeros_like(observations)
    for i, b in enumerate(all_branches):
        subset = truth_index == i
        means[subset] = (
            rng.normal(size=(int(subset.sum()), b.loadings.shape[1])) @ b.loadings.T
        )
    observations += means
    return (
        rows,
        bank,
        extra,
        truth_index,
        u,
        v,
        true_u,
        true_v,
        s_u,
        s_v,
        lp,
        observations,
        means,
    )


def trial(case: str, n: int, seed: int) -> dict:
    """Separate evaluation of simulated data using identical noise and statements."""
    (
        rows,
        bank,
        extra,
        truth_index,
        u,
        v,
        true_u,
        true_v,
        s_u,
        s_v,
        lp,
        observations,
        means,
    ) = simulate(case, n, seed)
    # Independent check of every true affine null, including observational
    # aliases. This calculation is evaluation only and uses no noisy outcomes.
    compatible = np.column_stack(
        [
            np.linalg.norm(
                means
                - (
                    np.linalg.lstsq(b.loadings, means.T, rcond=None)[0].T @ b.loadings.T
                ),
                axis=1,
            )
            < 1e-8
            for b in bank
        ]
    )
    marginal, upper = bayes.model_scores(bank, observations)
    review = bayes.assess(lp, marginal, upper, alpha=ALPHA)
    robust = bayes.assess(
        lp,
        marginal,
        upper,
        alpha=ALPHA,
        outside=extra.scores(observations)[0],
        reserve=0.1,
    )
    ordinary = review.statement(u)
    p_u = ordinary["posterior"]
    p_v = review.statement(v)["posterior"]
    p_joint = review.statement(u & v)["posterior"]
    graph = np.vstack(
        [_cut_scores(rows, observations[i : i + 512], bank) for i in range(0, n, 512)]
    )
    flags = (
        np.column_stack([u, v])[None, :, :] == np.column_stack([s_u, s_v])[:, None, :]
    ).all(axis=-1)
    right = (true_u == s_u) & (true_v == s_v)
    removed = review.mass_removed()
    if np.any(removed > ALPHA * np.sum(np.exp(lp) * review.removed, axis=1) + 1e-12):
        raise AssertionError("Discarded posterior mass exceeded its certificate")
    result = {
        "case": case,
        "trials": n,
        "seed": seed,
        "in_menu": case != "omitted",
        "prior_u": _calibration(ordinary["prior"], true_u),
        "updated_u": _calibration(p_u, true_u),
        "posterior_joint": _calibration(p_joint, true_u & true_v),
        "marginal_product_mean_gap": float(np.abs(p_joint - p_u * p_v).mean()),
        "marginal_product_max_gap": float(np.abs(p_joint - p_u * p_v).max()),
        "max_mass_removed_known_menu": float(removed.max()),
        "budget": _budget(marginal, upper, lp, (u, v, u & v), np.exp(review.log_mass)),
    }
    for name, dropped in (
        ("cuts", graph),
        ("menu", review.removed),
        ("expanded", robust.removed),
    ):
        conflict = ~(flags & ~dropped).any(axis=1)
        no_model = dropped.all(axis=1)
        original = truth_index < len(bank)
        result[name] = {
            "family_inadequate": _metric(no_model),
            "correct_text_challenged": _metric((conflict & ~no_model)[right]),
            "incorrect_text_challenged": _metric((conflict & ~no_model)[~right]),
            "incorrect_text_unresolved": _metric((~conflict)[~right]),
            "false_exclusion": _metric(dropped[original, truth_index[original]]),
            "any_compatible_excluded": _metric(
                (dropped & compatible).any(axis=1)[compatible.any(axis=1)]
            ),
            "mean_survivors": float((~dropped).sum() / n),
        }
    return result


def power(n: int, seed: int) -> list[dict]:
    """Unknown nuisance regression directions, fixed truth in the numerator."""
    rng = np.random.default_rng(seed)
    eps = rng.normal(size=(n, 5))
    table = []
    for rank, d in product((0, 2, 4), (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)):
        ratio = (
            0.5 * d * d
            + d * eps[:, 0]
            - 0.5 * np.sum(eps[:, 1 : rank + 1] ** 2, axis=1)
        )
        bound = bayes.family_power(d, rank, 1.0, ALPHA)
        table.append(
            {
                "rank": rank,
                "separation": d,
                "lower": bound,
                "analytic": float(ndtr(0.5 * d + np.log(ALPHA) / d))
                if rank == 0
                else None,
                "detection": _metric(ratio > -np.log(ALPHA)),
            }
        )
    return table


def run(root: Path, n: int = 20000) -> dict:
    if not 1 <= n <= 100000:
        raise ValueError("Invalid Monte Carlo count")
    with _lock(root):
        code = locks.revision(
            "bayes", "budget", "calibration", "evidence", "contrasts", "topology"
        )
        plan = locks.pin(
            root, {"per_condition": n, "alpha": ALPHA, "cases": SCENARIOS}, code
        )
        results = {}
        for i, case in enumerate(SCENARIOS):
            r = locks.stage(
                root, case, plan, lambda c=case, j=i: trial(c, n, 10000 + j)
            )
            results[case] = r
            print(
                case,
                r["updated_u"]["brier"],
                r["expanded"]["family_inadequate"]["rate"],
                flush=True,
            )
        return sealed_write(
            root / "results.json",
            {
                "plan": plan,
                "results": results,
                "power": locks.stage(
                    root, "power", plan, lambda: {"grid": power(n, 4567)}
                )["grid"],
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--n", type=int, default=20000)
    args = p.parse_args()
    run(args.root, args.n)
