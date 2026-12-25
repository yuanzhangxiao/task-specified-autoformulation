"""Two outputs from the same independent observations. Never multiply their scores."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from scripts.constructed_assessment import models, task, trial
from scripts.graph_release import locks
from scripts.ordered_assessment import geometry, storage

from . import magnitudes as mag
from . import posterior as post

ALPHA = 0.05


@dataclass(frozen=True)
class Axes:
    """Directions forecast from A, projected using only the designs of B."""

    vectors: np.ndarray
    sources: tuple[str, ...]

    def record(self) -> dict:
        return {
            "sources": list(self.sources),
            "shape": list(self.vectors.shape),
            "digest": storage.array_digest(self.vectors),
        }


def projected(menu: models.Menu, mapping, memory: bool) -> Axes:
    """Give distinct predicted shapes equal voice within the directional prior."""
    directions: list[np.ndarray] = []
    names = []
    for member in menu:
        if member.label == "N" or (memory and member.label != "H"):
            continue
        d = mapping @ member.law.mu
        size = float(np.linalg.norm(d))
        if size <= 1e-10 * max(1, np.linalg.norm(member.law.mu)):
            continue
        u = d / size
        if not any(abs(u @ other) >= 1 - 1e-10 for other in directions):
            directions.append(u)
            names.append(member.law.name)
    axes = np.vstack(directions) if directions else np.empty((0, mapping.shape[0]))
    return Axes(axes, tuple(names))


@dataclass(frozen=True)
class Forecast:
    law: trial.Issued
    prior: post.Prior
    axes: tuple[Axes, Axes]
    training: tuple[float, float] | None
    data_digest: str

    def record(self) -> dict:
        return {
            "forecast": self.law.record,
            "assumptions": asdict(self.prior),
            "training_log_factors": self.training,
            "training_responses": self.data_digest,
            "directions": [x.record() for x in self.axes],
            "interval_error_budget": ALPHA,
        }


def _training(t: task.Task, prior: post.Prior) -> tuple[float, float] | None:
    """Secondary analysis. Never use a direction fitted to A to score A."""

    def factor(matrix):
        n = matrix.shape[0]
        y = post.Energy.measure(matrix @ t.a, np.empty((0, n)))
        s = post.components(y, t.d.sd, prior.scale, prior.delta)
        return post.combine(s, post.REFERENCE, 0.0).log_bf

    x, z = geometry.build(t.d.a, t.d.query).basis()
    try:
        return factor(x), factor(z)
    except ArithmeticError:
        return None


def issue(t: task.Task, prior: post.Prior, cfg: dict) -> Forecast:
    """Lock the competing graphs, projection directions and threshold before B."""
    if not all(1e-10 <= x / t.d.sd <= 1e8 for x in (prior.scale, prior.delta)):
        raise ValueError("Unsupported ratios of scientific units to measurement SD")
    forecast = trial.issue(t, cfg)
    menu = forecast.menus[cfg["primary"]]
    x, z = forecast.geometry.basis()
    return Forecast(
        forecast,
        prior,
        (projected(menu, x, False), projected(menu, z, True)),
        _training(t, prior),
        storage.array_digest(t.y),
    )


def _meaningful(summary: list[mag.Summary], delta: float) -> dict | None:
    """The maximum of the available block RMS values. These limits are simultaneous."""
    if not summary:
        return None
    lo = max(v.lower for v in summary)
    hi = (
        None if any(v.upper is None for v in summary) else max(v.upper for v in summary)
    )
    return {
        "lower": lo,
        "upper": hi,
        "evidence": "above"
        if lo > delta
        else ("at_or_below" if hi is not None and hi <= delta else "unresolved"),
    }


def assess_magnitudes(observations: tuple, sd: float, delta: float) -> dict:
    k = sum(len(y) > 0 for y in observations)
    components = [
        mag.summarize(y, sd, delta, ALPHA / k) if len(y) else None for y in observations
    ]
    return {
        "threshold": delta,
        "joint_coverage": 1 - ALPHA if k else None,
        "different_current": asdict(components[0]) if components[0] else None,
        "same_current_different_history": asdict(components[1])
        if components[1]
        else None,
        "largest_observed_block": _meaningful([s for s in components if s], delta),
    }


def implications(values: dict) -> dict:
    """Probabilities for observable claims. Never assign a probability to intent."""
    return {
        "influence_required": {"consistent": values["effect"]},
        "influence_forbidden": {"consistent": values["none"]},
        "current_only": {"consistent": values["current_only"]},
        "current_or_history": {
            "current_only": values["current_only"],
            "history": values["history"],
            "neither": values["none"],
        },
        "unspecified": {"possible_addition": values["effect"]},
    }


def evaluate(t: task.Task, issued: Forecast, b: np.ndarray, cfg: dict) -> dict:
    """Apply the old protected test unchanged, then compute a distinct probability."""
    law = issued.law
    if (
        storage.array_digest(t.y) != issued.data_digest
        or locks.plain(t.rule) != law.record["background"]
    ):
        raise ValueError("Training observations or background differ from forecast")
    primary = cfg["primary"]
    protected = trial.evaluate(t, law, b, cfg)
    old = protected["probabilities"][primary]
    count = law.geometry.dimensions
    xy = tuple(v @ b for v in law.geometry.basis())
    x, z = (
        post.Energy.measure(v, a.vectors) for v, a in zip(xy, issued.axes, strict=True)
    )
    prior = issued.prior
    size = assess_magnitudes(xy, t.d.sd, prior.delta)
    flags = []
    if not sum(count):
        flags.append("no_matched_change")
    if not count[1]:
        flags.append("memory_not_testable")
    if any(e.n and not e.projected.size for e in (x, z)):
        flags.append("spherical_fallback")
    if "family_or_noise_warning" in old["withhold"]:
        flags.append("full_trajectory_mismatch")
    try:
        probability = post.assess(x, z, t.d.sd, prior, training=issued.training)
    except ArithmeticError:
        probability = {"central": dict.fromkeys(post.KEYS)}
        flags.append("probability_numerically_unresolved")
    claims = {}
    for statement, report in protected["specification"]["questions"].items():
        claims[statement] = {k: v for k, v in report.items() if k != "reading_evidence"}
        claims[statement]["conditional_probability"] = implications(
            probability["central"]
        )[statement]
    return locks.plain(
        {
            "design": t.design_id,
            "source": t.source,
            "target": t.target,
            "dimensions": list(count),
            "survive": protected["submission"][primary]["keep"],
            "one_query_exclusion_level": cfg["alpha"],
            "protected_ranks": protected["ranks"][primary],
            "statements": claims,
            "illustration": protected["illustration"],
            "sizes": size,
            "prior": asdict(prior),
            "probability": probability,
            "used_for_exclusion": False,
            "flags": flags,
            "graph_check": old.get("span"),
            "comparison_only": {
                "previous": old["raw"],
                "withheld": old["withhold"],
            },
        }
    )
