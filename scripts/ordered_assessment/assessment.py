"""One ordered decision, all five queries and a separate probability report."""

from __future__ import annotations

from dataclasses import dataclass
from math import log

import numpy as np
from scipy.special import logsumexp

from autoformalism.research import specification_revision as revision

from . import bank, geometry, ordered, predictive


def clauses(depth: int, fit: np.ndarray, post: np.ndarray, disclose: bool) -> dict:
    """Interpret the simultaneous set. The wording itself is no source of data."""
    if type(depth) is not int or depth not in range(3):
        raise ValueError("Unknown exclusion depth")
    names = dict(zip(revision.ALL, bank.CLASSES, strict=True))
    evidence = {
        "driver": "u",
        "initialization": "common_hidden_preparation",
        "conflict": None,
        "excluded": {h: {"y": True} for h in revision.ALL[:depth]},
    }

    def convert(parts):
        return [[names[v] for v in r] for r in parts]

    def score(r):
        if not disclose:
            return None
        mask = np.array([v in r for v in revision.ALL])

        def odds(w):
            return logsumexp(w[mask]) - logsumexp(w[~mask])

        if not np.any(~mask):
            return {"mass_a": 1.0, "mass_ab": 1.0, "log_bf_b": None}
        return {
            "mass_a": float(np.exp(logsumexp(fit[mask]))),
            "mass_ab": float(np.exp(logsumexp(post[mask]))),
            "log_bf_b": float(odds(post) - odds(fit)),
        }

    out = {}
    for key, clause in revision.variants("u").items():
        row = revision.decide(clause, evidence)
        row["confidence"] = (
            "simultaneous_exclusion"
            if row["judgement"] != "unresolved"
            else "unresolved"
        )
        row["reading_evidence"] = [score(r) for r in row["readings"]]
        for k in ("readings", "surviving_readings", "proposal"):
            row[k] = convert(row[k])
        out[key] = row
    return out


def disclosure(classes: int, dims: tuple[int, int], warning: bool) -> list[str]:
    """Reasons for withholding probabilities. Never remove a scientific class here."""
    flags = []
    if classes != 3:
        flags.append("incomplete_family")
    if not dims[0]:
        flags.append("no_current_contrast")
    if not dims[1]:
        flags.append("no_history_contrast")
    if warning:
        flags.append("family_or_noise_warning")
    return flags


def posterior_action(post: np.ndarray, confidence: float) -> int:
    """Unprotected threshold comparator, not the simultaneous decision."""
    if len(post) == 3 and post[2] >= log(confidence):
        return 2
    return int(post[0] <= log(1 - confidence))


def witness(g: geometry.Geometry, b: np.ndarray, clock: np.ndarray) -> dict:
    """Illustrate the largest raw contrast in each block. These are not extra tests."""
    y = b.reshape(g.events, g.steps)
    report = {}
    for name, diffs in (("current", g.current), ("history", g.memory)):
        candidates = []
        for d in diffs:
            time = d.time

            def gap(i, j, time=time):
                return float(y[i, time - 1] - y[j, time - 1])

            i = max(d.left, key=lambda k: y[k, time - 1])
            j = min(d.right, key=lambda k: y[k, time - 1])
            low = min(d.left, key=lambda k: y[k, time - 1])
            r = max(d.right, key=lambda k: y[k, time - 1])
            if abs(gap(low, r)) > abs(gap(i, j)):
                i, j = low, r
            candidates.append(
                {
                    "i": i,
                    "j": j,
                    "sample": time,
                    "time": float(clock[time]),
                    "gap_in_sd": gap(i, j),
                }
            )
        report[name] = max(
            candidates, key=lambda row: abs(row["gap_in_sd"]), default=None
        )
    return report


@dataclass(frozen=True)
class Review:
    bank: bank.Bank
    geometry: geometry.Geometry
    test: predictive.Test
    family_alpha: float
    confidence: float

    @classmethod
    def prepare(cls, d: bank.Design, menu: str, config: dict, grid: int):
        if config["prior_n_c_h"] != [1 / 3] * 3:
            raise ValueError("This study uses equal masses over available classes")
        m = bank.Bank.prepare(d, menu)
        g = geometry.build(d.b, d.query)
        t = predictive.Test.prepare(
            m,
            g,
            ordered.Grid(grid, config["path_alpha"]),
            config["unlabelled_test_fraction"],
        )
        return cls(m, g, t, config["family_alpha"], config["confidence"])

    def assess(
        self,
        a: np.ndarray,
        b: np.ndarray,
        pos: tuple,
        weights: np.ndarray,
        rng: np.random.Generator,
        *,
        details: bool = False,
    ) -> dict:
        """Assess one pre-issued mixture. Keep the complete decision denominator."""
        rank = self.test.decide(b, pos, weights, rng)
        log_mass, p = self.bank.audit(a, b)
        warning = p < self.family_alpha
        unavailable = disclosure(len(log_mass), self.geometry.dimensions, warning)
        depth = rank["ordered"]
        prob = np.exp(log_mass).tolist()
        result = {
            "decisions": {
                **{k: rank[k] for k in ("ordered", "ordinary", "energy")},
                "posterior": posterior_action(log_mass, self.confidence),
            },
            "family_p": p,
            "warning": warning,
            "withhold": unavailable,
            "raw": prob,
            "fit": np.exp(weights).tolist(),
        }
        if details:
            keep = list(bank.CLASSES[depth:])
            result.update(
                submission={
                    "keep": keep,
                    "prob": None if unavailable else prob,
                    "reason": f"depth={depth}, "
                    + (", ".join(unavailable) or "conditional_probabilities"),
                },
                ranks=rank,
                dimensions=self.geometry.dimensions,
                clauses=clauses(depth, weights, log_mass, not unavailable),
                illustration=witness(self.geometry, b, self.bank.design.time),
            )
        return result
