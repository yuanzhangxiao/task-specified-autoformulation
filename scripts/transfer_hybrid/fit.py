"""One policy for all outputs. This module only accepts training data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import modes as m
from . import operators as op
from . import profile, screen
from .records import Training

DEPTH = 4
ABS = 1e-4
REL = 0.05


def tolerance(x):
    return max(ABS, REL * x)


def loss(y, pred, variance):
    """Use all points in a record. Common record lengths imply equal weights."""
    return float(np.mean((y - pred) ** 2)) / variance


def structural(terms):
    return sorted({t.role for t in terms if t.dimension})


@dataclass(frozen=True)
class Proposal:
    """Inputs are limited to verified response fields. D receives no LLM content."""

    states: list
    groups: dict


EMPTY = Proposal([], {})


@dataclass(frozen=True)
class Hypothesis:
    terms: tuple[m.Term, ...]
    gains: tuple
    origins: tuple
    fit_loss: float
    selection: float
    branch: int

    @property
    def cost(self):
        return sum(t.cost for t in self.terms)

    def record(self):
        return {
            "terms": [t.record() for t in self.terms],
            "gains": list(self.gains),
            "origins": list(self.origins),
            "fit": self.fit_loss,
            "selection": self.selection,
            "cost": self.cost,
            "branch": self.branch,
        }


def evaluate(t: Hypothesis, inputs: dict, scale: float | None = None):
    """Only a calibration sample must activate every retained contribution."""
    weights = np.array(t.gains)
    basis = m.matrix(inputs, t.terms)
    # A newly added law can make an earlier state unidentifiable.
    values = basis * weights
    if (
        not np.isfinite(values).all()
        or np.max(abs(values)) > 1e10
        or (
            scale is not None
            and t.terms
            and np.min(np.std(values[:, 1:], axis=0)) < 1e-10 * scale
        )
    ):
        raise ValueError("Invalid or inactive term")
    return values.sum(axis=1).reshape(next(iter(inputs.values())).shape)


def records(terms, weights, states, n):
    """Recheck sign and doubled-step statements with all gains at their final values."""
    out = []
    for i, (term, gain) in enumerate(zip(terms, weights[1:], strict=True)):
        claims = []
        pulse = m.pulse(term, gain, n)
        for j, s in enumerate(states, 1):
            if term.role == (s["driver"], s["mode"]):
                claims.append(
                    {
                        "id": j,
                        "match": m.agrees(s, pulse),
                        "specified": sum(s[k] != "open" for k in ("sign", "doubling")),
                    }
                )
        out.append(
            {
                "index": i,
                "claims": claims,
                "pulse": pulse,
                "extended": not m.ordinary(term),
                "native_match": op.native_at(term.op, term.scale),
            }
        )
    return out


def best_list(options: list[Hypothesis]):
    low = min(t.selection for t in options)
    return sorted(
        [v for v in options if v.selection <= low + tolerance(low)],
        key=lambda v: (v.cost, v.selection, v.branch),
    )


class Engine:
    """Keep every slot and its provenance. No scoring file or identity is needed."""

    def __init__(self, data: Training):
        self.full = data.full
        if np.var(data.full.y) <= 0:
            raise ValueError("Undefined NMSE for a constant training output")
        est, self.mask = data.split()
        self.training = est
        self.screening = screen.Screening(est)
        self.all_x = m.controls(data.full.x, est.rms)
        self.variance = max(float(np.var(est.y)), 1e-24)
        self.null = float(np.mean(est.y))
        self.steps: dict = {}
        self.solved: dict = {}

    def _candidate(self, trial, base, origins, branch):
        if trial.best is None:
            return None
        best = trial.best
        v = Hypothesis(
            (*base, best.term),
            best.gains,
            origins,
            best.mse / self.variance,
            0.0,
            branch,
        )
        try:
            y = evaluate(v, self.all_x, self.variance**0.5)
        except (ValueError, ArithmeticError):
            return None
        sel = loss(self.full.y[self.mask], y[self.mask], self.variance)
        return Hypothesis(v.terms, v.gains, origins, v.fit_loss, sel, branch)

    def _round(self, base, origins, depth, proposal, more, limit):
        choices = self.screening.rank(base, proposal.states, more)
        if base not in self.steps:
            self.steps[base] = profile.Projection(
                self.screening.signals, base, self.training.y
            )
        log = []
        valid = []
        for i, c in enumerate(choices):
            if limit == 0:
                break
            index = depth * screen.WIDTH + i + 1
            key = base, c.term
            if key not in self.solved:
                if limit is not None:
                    raise ValueError(
                        "An equal-trial replay must use an existing profile"
                    )
                self.solved[key] = profile.search(
                    self.steps[base], c.term, self.training.x.shape[1]
                )
            result = self.solved[key]
            if limit is not None:
                if result.evaluations > limit:
                    result = result.prefix(limit)
                limit -= result.evaluations
            current = self._candidate(result, base, (*origins, c.sponsor), index)
            log.append(
                {
                    "slot": index,
                    "sponsor": c.sponsor,
                    "initial": c.term.record(),
                    "projection": c.score,
                    "calls": result.evaluations,
                    "invalid": result.invalid,
                    "candidate": None if current is None else current.record(),
                }
            )
            if current is not None:
                valid.append(current)
        return log, valid

    def search(self, proposal: Proposal = EMPTY, *, limit: int | None = None):
        """Optional cutoff replays a prefix without looking at later fit values."""
        if limit is not None and limit < 0:
            raise ValueError("Invalid cutoff")
        extras, review = op.review(proposal.states, proposal.groups)
        more = self.screening.extras(extras)
        v = self.training
        empty = Hypothesis(
            (),
            (self.null,),
            (),
            loss(v.y, self.null, self.variance),
            loss(self.full.y[self.mask], self.null, self.variance),
            0,
        )
        options = [empty]
        slots = []
        current = empty
        for depth in range(DEPTH):
            if limit == 0:
                break
            log, valid = self._round(
                current.terms, current.origins, depth, proposal, more, limit
            )
            if limit is not None:
                limit -= sum(entry["calls"] for entry in log)
            slots.extend(log)
            options.extend(valid)
            if valid:
                current = min(valid, key=lambda z: (z.fit_loss, z.cost, z.branch))
        near = best_list(options)
        winner, final, training_loss = self._refit(near, empty)
        if limit:
            raise ValueError("Budget exceeds available trials")
        estimates = records(winner.terms, final, proposal.states, v.x.shape[1])
        return {
            "arms_cost": {
                "slots": len(slots),
                "calls": sum(item["calls"] for item in slots),
                "invalid": sum(item["invalid"] for item in slots),
                "native_screen": self.screening.base.attempted,
                "extra_screen": more.attempted,
            },
            "operators": review,
            "fits": slots,
            "null": empty.record(),
            "scale": v.rms.tolist(),
            "constant": float(self.full.y.mean()),
            "variance": float(self.full.y.var()),
            "near": [q.branch for q in near],
            "refit_fallback": winner not in near,
            "pick": winner.record(),
            "refit": list(final),
            "graph": m.graph(winner.terms, v.x.shape[2]),
            "predictions": estimates,
            "training": training_loss,
        }

    def _refit(self, near, empty):
        """A constant is the predeclared safe alternative if the shortlist fails."""
        for option in near:
            try:
                x = m.matrix(self.all_x, option.terms)
                b = profile.gains(x, self.full.y)
                fit = Hypothesis(
                    option.terms,
                    tuple(b.tolist()),
                    option.origins,
                    option.fit_loss,
                    option.selection,
                    option.branch,
                )
                pred = evaluate(fit, self.all_x, self.variance**0.5)
            except (ArithmeticError, ValueError, np.linalg.LinAlgError):
                continue
            return option, fit.gains, loss(self.full.y, pred, float(self.full.y.var()))
        return empty, (float(self.full.y.mean()),), 1.0


def as_hypothesis(rec: dict, gains=None):
    """Construct only previously accepted numerical forms, never model-written code."""
    return Hypothesis(
        tuple(m.Term(**v) for v in rec["terms"]),
        tuple(rec["gains"] if gains is None else gains),
        tuple(rec["origins"]),
        rec["fit"],
        rec["selection"],
        rec["branch"],
    )


def rollout(result: dict, x: np.ndarray, *, alternative: dict | None = None):
    """Preserve every valid prefix, including other records in the same batch."""
    trial = (
        as_hypothesis(result["pick"], result["refit"])
        if alternative is None
        else as_hypothesis(alternative)
    )

    def run(events):
        return evaluate(trial, m.controls(events, result["scale"]))

    try:
        return run(x), []
    except (ArithmeticError, ValueError):
        out = np.full(x.shape[:2], result["constant"], dtype=float)
    issues = []
    for j, event in enumerate(x):
        try:
            out[j] = run(event[None])[0]
            continue
        except (ArithmeticError, ValueError):
            pass
        lo, hi = 0, len(event)
        while hi - lo > 1:
            mid = (hi + lo) // 2
            try:
                out[j, :mid] = run(event[None, :mid])[0]
                lo = mid
            except (ArithmeticError, ValueError):
                hi = mid
        issues.append({"event": j, "first_bad": lo})
    return out, issues


def predict(result: dict, x: np.ndarray, *, alternative: dict | None = None):
    """Open-loop forecast with an explicit failure flag."""
    y, issues = rollout(result, x, alternative=alternative)
    return y, bool(issues)
