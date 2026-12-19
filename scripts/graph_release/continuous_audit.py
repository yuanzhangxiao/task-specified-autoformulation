"""Audit a continuous nuisance envelope and an unlabeled reserve alternative."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write

from . import bayes, envelope, innovations, locks, stress
from . import calibration as mc


def evaluate(case: str, n: int, seed: int, cells: int = 32) -> dict:
    rows, bank, _, truth, u, v, true_u, true_v, su, sv, lp, y, mean = mc.simulate(
        case, n, seed
    )
    alt = stress.fallback(rows)
    lengths = (mc.T,) * len(rows)
    blocks = []
    for start in range(0, n, 2048):
        sl = slice(start, start + 2048)
        robust = innovations.assess(
            y[sl], bank, lengths, lp[sl], outside=alt, reserve=0.1, alpha=mc.ALPHA
        )
        faces = [envelope.profile(y[sl], b, lengths, cells=cells) for b in bank]
        cap = np.column_stack([f.log_upper for f in faces])
        gaps = np.column_stack(
            [(f.possible - f.lower) / np.maximum(f.possible, 1e-12) for f in faces]
        )
        removed = robust.log_predictive[:, None] - cap > -np.log(mc.ALPHA) + 1e-9
        blocks.append(
            (removed, np.exp(robust.log_posterior), robust.outside_posterior, gaps)
        )
    removed, post, other, gaps = [
        np.concatenate(a, axis=0) for a in zip(*blocks, strict=True)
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
    joint = post[:, u & v].sum(axis=1)
    a, b = envelope.open_interval(joint, other)
    missed = (a > 0.95) & ~(true_u & true_v) | (b < 0.05) & (true_u & true_v)
    # Controls below share the same fallback. This separates knowing the
    # noise model from knowing the simulator's missing dynamics.
    marginal, bound = bayes.model_scores(bank, y)
    given = bayes.assess(
        lp, marginal, bound, alpha=mc.ALPHA, outside=alt.scores(y)[0], reserve=0.1
    )
    known_empty = given.removed.all(axis=1)
    known_conflict = ~(matching & ~given.removed).any(axis=1) & ~known_empty
    return {
        "case": case,
        "trials": n,
        "seed": seed,
        "cells": cells,
        "known_noise_assumed": {
            "false_exclusion": mc._metric(given.removed[mask, truth[mask]]),
            "challenged_correct": mc._metric(known_conflict[ok]),
            "challenged_incorrect": mc._metric(known_conflict[~ok]),
            "all_excluded": mc._metric(known_empty),
        },
        "median_rss_gap": float(np.median(gaps)),
        "max_rss_gap": float(gaps.max()),
        "wrong_high_confidence_closed": mc._calibration(joint, true_u & true_v)[
            "confident_error"
        ],
        "wrong_high_confidence_open": mc._metric(missed),
        "decided_high_confidence_open": mc._metric((a > 0.95) | (b < 0.05)),
        "decided_high_confidence_closed": mc._metric((joint > 0.95) | (joint < 0.05)),
        "outside_mean": float(other.mean()),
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
                "cells": 32,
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
                "envelope",
                "continuous_audit",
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
