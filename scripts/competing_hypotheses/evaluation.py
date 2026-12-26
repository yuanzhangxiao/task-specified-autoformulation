"""Compare nested model rosters on the same data with one residual space."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np
from scipy.special import logsumexp

from scripts.pathway_assessment import inference, questions
from scripts.pathway_assessment.questions import Decision

from .controls import Control

ALPHA = 0.025


def panels(c: Control) -> dict[str, np.ndarray]:
    """Deletion only, then a single replacement, then every context."""
    return {
        "deletion": np.array([m.base for m in c.roster]),
        "single": np.array([m.base or m.choice["now"] == "off" for m in c.roster]),
        "complete": np.ones(len(c.roster), bool),
    }


def weights(c: Control, mask: np.ndarray) -> np.ndarray:
    """Equal prior mass per attainable joint truth vector in every arm."""
    freq = Counter(x.fails for x, keep in zip(c.roster, mask, strict=True) if keep)
    return np.array(
        [1 / freq[x.fails] for x, keep in zip(c.roster, mask, strict=True) if keep]
    )


def restrict(
    e: inference.Evidence, mask: np.ndarray, p: np.ndarray
) -> inference.Evidence:
    """Keep each candidate's original tests, including the common fit check."""
    if (
        mask.dtype != bool
        or mask.shape != (len(e.names),)
        or p.shape != (int(mask.sum()),)
        or not p.size
        or not np.isfinite(p).all()
        or np.any(p <= 0)
    ):
        raise ValueError("Invalid subset or prior")
    ids = np.flatnonzero(mask)
    index = {int(x): i for i, x in enumerate(ids)}
    groups = [tuple(index[x] for x in g if x in index) for g in e.aliases]
    prior = np.log(p) - logsumexp(np.log(p))
    relative = e.log_mass[:, mask] - e.log_prior[mask] + prior
    return replace(
        e,
        names=tuple(e.names[i] for i in ids),
        aliases=tuple(t for t in groups if t),
        log_prior=prior,
        log_mass=relative - logsumexp(relative, axis=1, keepdims=True),
        branch_df=tuple(e.branch_df[i] for i in ids),
        branch_p=e.branch_p[:, mask],
        survives=e.survives[:, mask],
    )


def _metric(a: questions.Answer, t: np.ndarray) -> tuple[dict, np.ndarray]:
    pos = a.status == Decision.SUPPORT.value
    neg = a.status == Decision.CHALLENGE.value
    nonempty = a.status != Decision.EMPTY.value
    wrong = (pos & ~t) | (neg & t)
    p = a.conditional
    if p is None:
        raise ValueError("Need labelled controls")
    return {
        "decisions": dict(Counter(a.status)),
        "true": int(t.sum()),
        "false_support": int((pos & ~t).sum()),
        "false_challenge": int((neg & t).sum()),
        "mean_p": float(p.mean()),
        "mean_lo": float(a.lower.mean()),
        "mean_hi": float(a.upper.mean()),
        "brier": float(np.mean((p - t) ** 2)),
        "wrong_above_95": int(((p >= 0.95) & ~t).sum()),
        "false_nonempty": int((nonempty & ~t).sum()),
        "issued_wrong_above_95": int(((p >= 0.95) & ~t & nonempty).sum()),
        "wrong_below_05": int(((p <= 0.05) & t).sum()),
    }, wrong


def evaluate(c: Control, y: np.ndarray, truth: np.ndarray) -> dict:
    """Report paired metrics. Generate truths in the full roster in all arms."""
    if (
        truth.shape != (len(y),)
        or truth.dtype.kind not in "iu"
        or np.any(truth < 0)
        or np.any(truth >= len(c.bank))
    ):
        raise ValueError("Invalid ground truth")
    masks = panels(c)
    fit = inference.compare(
        c.bank, y, probabilities=weights(c, masks["complete"]), alpha=ALPHA
    )
    target = {k: np.asarray(v)[truth] for k, v in c.labels.items()}
    target["entire"] = np.logical_and.reduce(list(target.values()))
    shared = fit.survives[:, masks["deletion"]].any(axis=1)
    results = {}
    outcomes = {}
    loss = {}
    for name, mask in masks.items():
        e = restrict(fit, mask, weights(c, mask))
        labels = {
            k: tuple(bool(x) for x in np.asarray(v)[mask]) for k, v in c.labels.items()
        }
        report = questions.summarize(e, labels)
        claims = {}
        any_wrong = np.zeros(len(y), bool)
        for key, a in (report.components | {"entire": report.entire}).items():
            claims[key], wrong = _metric(a, target[key])
            any_wrong |= wrong
        if (any_wrong & mask[truth] & fit.survives[np.arange(len(truth)), truth]).any():
            raise ArithmeticError("Wrong verdict with truth present")
        outcomes[name] = report.entire.status
        loss[name] = (report.entire.conditional - target["entire"]) ** 2
        results[name] = {
            "n": len(y),
            "any_wrong": int(any_wrong.sum()),
            "common_nonempty": int(shared.sum()),
            "common_brier_sum": float(loss[name][shared].sum()),
            "answers": claims,
        }
    for name in ("deletion", "single"):
        before = outcomes[name]
        after = outcomes["complete"]
        change = loss[name] - loss["complete"]
        transitions = Counter(f"{s} to {t}" for s, t in zip(before, after, strict=True))
        for sign in (Decision.SUPPORT.value, Decision.CHALLENGE.value):
            if np.any(
                (after == sign) & (before != sign) & (before != Decision.EMPTY.value)
            ):
                raise AssertionError("Non-monotone confidence sets")
        results[name]["to_complete"] = {
            "decisions": dict(transitions),
            "brier_reduction": float(np.mean(change)),
            "mc_se": float(change.std(ddof=1) / len(y) ** 0.5),
        }
    return results
