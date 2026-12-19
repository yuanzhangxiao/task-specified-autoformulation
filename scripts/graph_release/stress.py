"""Matched robust error study with a fixed alternate family, blind to true shapes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write

from . import bayes, innovations, locks
from . import calibration as mc


def fallback(rows: list[dict]) -> bayes.Branch:
    """One generic multiscale density. Neither true decay rate is in its grid."""
    features = []
    t = np.arange(1, mc.T + 1) / mc.T
    features.append(np.tile(t, len(rows)))
    for u in sorted(rows[0]["inputs"]):
        x = np.array([e["inputs"][u] for e in rows])
        features.append(3 * x[:, 1:].ravel())
        for windows in (1.0, 4.0, 16.0):
            features.append(4 * mc._filtered(x, 1 / windows)[:, 1:].ravel())
    return bayes.Branch(
        "reserve", frozenset(), np.zeros(len(rows) * mc.T), np.stack(features, axis=1)
    )


def evaluate(case: str, n: int, seed: int) -> dict:
    rows, bank, _, truth, u, v, true_u, true_v, su, sv, lp, y, mean = mc.simulate(
        case, n, seed
    )
    alt = fallback(rows)
    lengths = (mc.T,) * len(rows)
    estimates = []
    for start in range(0, n, 1024):
        sl = slice(start, start + 1024)
        r = innovations.assess(
            y[sl], bank, lengths, lp[sl], outside=alt, reserve=0.1, alpha=mc.ALPHA
        )
        estimates.append((r.rejected, np.exp(r.log_posterior), r.outside_posterior))
    removed, post, other = [
        np.concatenate(a, axis=0) for a in zip(*estimates, strict=True)
    ]
    compatible = np.column_stack(
        [
            np.linalg.norm(
                mean
                - (np.linalg.lstsq(b.loadings, mean.T, rcond=None)[0].T @ b.loadings.T),
                axis=1,
            )
            < 1e-8
            for b in bank
        ]
    )
    matching = (u[None, :] == su[:, None]) & (v[None, :] == sv[:, None])
    ok = (su == true_u) & (sv == true_v)
    reject = ~(matching & ~removed).any(axis=1)
    empty = removed.all(axis=1)
    decision = reject & ~empty
    mask = truth < len(bank)
    return {
        "case": case,
        "trials": n,
        "seed": seed,
        "u": mc._calibration(post[:, u].sum(axis=1), true_u),
        "joint": mc._calibration(post[:, u & v].sum(axis=1), true_u & true_v),
        "average_other_probability": float(other.mean()),
        "false_exclusion": mc._metric(removed[mask, truth[mask]]),
        "any_compatible_excluded": mc._metric(
            (removed & compatible).any(axis=1)[compatible.any(axis=1)]
        ),
        "challenged_correct": mc._metric(decision[ok]),
        "challenged_incorrect": mc._metric(decision[~ok]),
        "all_excluded": mc._metric(empty),
        "remaining": float((~removed).sum() / n),
    }


def run(root: Path, n: int) -> dict:
    if not 1 <= n <= 100000:
        raise ValueError("Invalid repeat count")
    with _lock(root):
        plan = locks.pin(
            root,
            {
                "per_condition": n,
                "noise": innovations.NOISE,
                "alpha": mc.ALPHA,
                "cases": mc.SCENARIOS,
            },
            locks.revision(
                "calibration",
                "bayes",
                "innovations",
                "stress",
                "evidence",
                "contrasts",
                "budget",
                "topology",
            ),
        )
        results = {}
        for i, name in enumerate(mc.SCENARIOS):
            r = locks.stage(
                root, name, plan, lambda case=name, j=i: evaluate(case, n, 10000 + j)
            )
            results[name] = r
            print(
                name,
                *(
                    r[k]["rate"]
                    for k in (
                        "any_compatible_excluded",
                        "challenged_incorrect",
                        "all_excluded",
                    )
                ),
                flush=True,
            )
        return sealed_write(root / "results.json", {"plan": plan, "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--n", type=int, default=20000)
    args = parser.parse_args()
    run(args.root, args.n)
