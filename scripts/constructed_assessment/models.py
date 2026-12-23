"""Conditional forecast laws for the bridge, in units of the observation SD."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import log

import numpy as np
from scipy.special import logsumexp

from scripts.graph_release import bayes
from scripts.graph_release.topology import Fact
from scripts.ordered_assessment import bank, storage

from .task import Task


def label(facts: frozenset[Fact], source: str, target: str) -> str:
    """Classify formal capacity. This cannot certify an actual nonzero gain."""
    if Fact(source, target, "memory") in facts:
        if Fact(source, target) not in facts:
            raise ValueError("Memory without a directed path")
        return "H"
    return "C" if Fact(source, target) in facts else "N"


@dataclass(frozen=True)
class Member:
    """logweight is relative to the issued roster. A mean may be nonlinear."""

    label: str
    law: bayes.Branch
    logweight: float
    detail: dict

    def __post_init__(self):
        if self.label not in bank.CLASSES or not np.isfinite(self.logweight):
            raise ValueError("Invalid conditional support or weight")

    def record(self):
        return {
            "name": self.law.name,
            "label": self.label,
            "logweight": self.logweight,
            "mean": storage.array_digest(self.law.mu),
            "loadings": storage.array_digest(self.law.loadings),
            "support": [list(f) for f in sorted(self.law.support)],
            "detail": self.detail,
        }


Menu = tuple[Member, ...]


def normalize(items: Menu) -> Menu:
    if not items:
        return ()
    if (
        len({m.law.name for m in items}) != len(items)
        or len({len(m.law.mu) for m in items}) != 1
    ):
        raise ValueError("Repeated member or inconsistent output geometry")
    w = bayes.normalize(np.array([m.logweight for m in items]))
    return tuple(replace(m, logweight=float(v)) for m, v in zip(items, w, strict=True))


def masses(items: Menu, added: np.ndarray | None = None):
    """Log mass for every behavioral class. Missing is never an exclusion."""
    w = np.array([m.logweight for m in items])
    if added is not None:
        if added.shape != w.shape:
            raise ValueError("Inconsistent model update")
        w = w + added
    w = bayes.normalize(w)
    return np.array(
        [
            logsumexp([v for m, v in zip(items, w, strict=True) if m.label == c])
            for c in bank.CLASSES
        ]
    )


def leaders(items: Menu) -> Menu:
    best = {}
    for m in items:
        if m.label not in best or m.logweight > best[m.label].logweight:
            best[m.label] = m
    return normalize(tuple(best.values()))


def combine(first: Menu, second: Menu) -> Menu:
    """An equal mixture of two complete conditional distributions."""
    if not first or not second:
        return ()
    return normalize(
        tuple(replace(m, logweight=m.logweight - log(2)) for m in first + second)
    )


def reference(task: Task, kind: str) -> Menu:
    """Unchanged first blind study comparator, including fitted uncertainty."""
    if kind not in ("small", "broad"):
        raise ValueError("Unknown reference")
    fixed = bank.Bank.prepare(task.d, kind)
    positions, weights = fixed.issue(task.a)
    out = []
    for model, pos, w in zip(fixed.models, positions, weights, strict=True):
        fit = model.predictor(pos)
        out.append(
            Member(
                model.label,
                replace(fit, name=kind + "_" + model.label),
                float(w),
                {"position": pos.tolist()},
            )
        )
    return normalize(tuple(out))


def regression(
    name: str,
    status: str,
    support: frozenset[Fact],
    x: np.ndarray,
    future: np.ndarray,
    data: np.ndarray,
    gain_units: float,
    penalty: float,
    detail: dict,
) -> Member:
    """Exact conjugate fit conditional on the proposed terms.

    Columns predict unscaled displacement for unit physical gain. Multiplying by
    gain_units converts a unit Normal coefficient into an effect in noise units.
    """
    if (
        x.ndim != 2
        or future.ndim != 2
        or x.shape[1] != future.shape[1]
        or data.shape != (len(x),)
    ):
        raise ValueError("Incorrect coefficient dimensions")
    design = x * gain_units
    q, r = np.linalg.qr(np.vstack((design, np.eye(design.shape[1]))))
    pos = q[: len(data)].T @ data
    coeff = np.linalg.solve(r, pos)
    loading = np.linalg.solve(r.T, (future * gain_units).T).T
    marginal = 0.5 * float(pos @ pos) - float(np.log(np.abs(np.diag(r))).sum())
    law = bayes.Branch(name, support, loading @ pos, loading)
    return Member(
        status,
        law,
        marginal - penalty,
        detail
        | {
            "normalized_gains": (gain_units * coeff).tolist(),
            "log_fit": marginal,
            "log_penalty": penalty,
            "training_loss_sd2": float(np.mean((design @ coeff - data) ** 2)),
        },
    )
