"""Components, their conjunction and exactly which subsets can fail together."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from scipy.special import logsumexp, softmax

from scripts.graph_release.bayes import Claim

from .inference import Bank, Evidence

Labels = tuple[bool | None, ...]


class Decision(StrEnum):
    SUPPORT = "support"
    CHALLENGE = "challenge"
    OPEN = "unresolved"
    UNTESTED = "untested"
    EMPTY = "no_family_survives"


@dataclass(frozen=True)
class Answer:
    """Unconditional array calculations. Public readout abstains on empty sets."""

    labels: Labels
    status: np.ndarray
    conditional: np.ndarray | None
    log_bayes_factor: np.ndarray | None
    lower: np.ndarray
    upper: np.ndarray

    def readout(self, row: int) -> dict:
        """Withhold point estimates for uncovered claims and failed families."""
        status = self.status[row]
        result = {"decision": str(status), "probability": None, "range": None}
        if status == Decision.EMPTY:
            return result
        result["range"] = [float(self.lower[row]), float(self.upper[row])]
        if self.conditional is not None and status != Decision.UNTESTED:
            result["probability"] = float(self.conditional[row])
        if self.log_bayes_factor is not None:
            result["log_bayes_factor"] = float(self.log_bayes_factor[row])
        return result


@dataclass(frozen=True)
class Report:
    components: dict[str, Answer]
    entire: Answer
    assumed: tuple[str, ...]


def evaluate(bank: Bank, claims: Mapping[str, Claim]) -> dict[str, Labels]:
    """Use the same graph facts for every clause, including alternative paths."""
    return {
        name: tuple(claim.holds(b.support) for b in bank)
        for name, claim in claims.items()
    }


def _answer(e: Evidence, labels: Labels) -> Answer:
    """Evaluate one formula on each graph before pooling any probabilities."""
    if len(labels) != len(e.names) or any(
        label is not None and type(label) is not bool for label in labels
    ):
        raise ValueError("One Boolean or unknown per graph is required")
    yes = np.array([v is True for v in labels])
    no = np.array([v is False for v in labels])
    mass = softmax(e.log_mass, axis=-1)
    lower = np.zeros(mass.shape[0])
    upper = np.zeros_like(lower)
    for group in e.aliases:
        ids = list(group)
        pooled = mass[:, ids].sum(axis=1)
        if yes[ids].all():
            lower += pooled
        if not no[ids].all():
            upper += pooled

    tested = (yes | no).all()
    posterior = None
    lower = lower.clip(0, 1)
    upper = upper.clip(0, 1)
    if tested:
        point = mass[:, yes].sum(axis=1)
        if (point < lower - 1e-12).any() or (point > upper + 1e-12).any():
            raise ArithmeticError("Probability outside identification range")
        posterior = point.clip(lower, upper)
    factor = None
    if tested and yes.any() and no.any():

        def odds(log_weights):
            return logsumexp(log_weights[..., yes], axis=-1) - logsumexp(
                log_weights[..., no], axis=-1
            )

        factor = odds(e.log_mass) - odds(e.log_prior)

    # Never turn inclusion by construction into evidence for a graph property.
    status = np.full(mass.shape[0], Decision.OPEN.value, dtype=object)
    if yes.all() or no.all() or not (yes | no).any():
        status[:] = Decision.UNTESTED.value
    else:
        status[~e.survives[:, ~yes].any(axis=1)] = Decision.SUPPORT.value
        status[~e.survives[:, ~no].any(axis=1)] = Decision.CHALLENGE.value
    status[~e.survives.any(axis=1)] = Decision.EMPTY.value
    return Answer(labels, status, posterior, factor, lower.clip(0, 1), upper.clip(0, 1))


def summarize(e: Evidence, labels: Mapping[str, Labels]) -> Report:
    """Conjoin *every* submitted obligation. None means unassessed.

    In a row of one graph, any known false clause suffices to refute the
    conjunction. Without a false clause an unassessed one leaves it open.
    One-sided rosters are flagged as conditioning assumptions. Use None for
    any clause that cannot be evaluated even conditionally on this roster.
    """
    if not labels or any(not isinstance(k, str) or not k for k in labels):
        raise ValueError("Supply named obligations")
    components = {name: _answer(e, values) for name, values in labels.items()}
    assumed = tuple(
        name
        for name, values in labels.items()
        if all(v is True for v in values) or all(v is False for v in values)
    )
    joint = tuple(
        False if False in values else None if None in values else True
        for values in zip(*labels.values(), strict=True)
    )
    return Report(components, _answer(e, joint), assumed)


def failure_sets(e: Evidence, report: Report, row: int) -> list[dict]:
    """Distribution of joint violations. Exact named subsets require full labels."""
    if report.entire.status[row] == Decision.EMPTY:
        return []
    grouped: dict[tuple[str, ...], float] = {}
    for i, p in enumerate(softmax(e.log_mass[row])):
        values = {k: a.labels[i] for k, a in report.components.items()}
        if None in values.values():
            raise ValueError("Unassessed component in failure sets")
        failures = tuple(sorted(k for k, value in values.items() if not value))
        grouped[failures] = grouped.get(failures, 0.0) + float(p)
    return [
        {"failed": list(names), "mass": min(p, 1.0)}
        for names, p in sorted(grouped.items(), key=lambda pair: (-pair[1], pair[0]))
    ]
