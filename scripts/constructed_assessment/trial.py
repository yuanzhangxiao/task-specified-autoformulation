"""From an anonymous training panel to hypotheses on a separate panel.

No challenge or benchmark identifier, release key or truth is an argument to
this module. An empty or numerically failed construction cannot refute a claim.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from autoformalism.staged_topology import content_hash
from scripts.graph_release import construct, locks
from scripts.ordered_assessment import assessment, exchange, geometry, storage

from . import construction, contrasts, models, review
from .task import Task

NUMERICAL = contrasts.NUMERICAL
PAIRED = ("graph", "broad")


@dataclass(frozen=True)
class Issued:
    menus: dict[str, models.Menu]
    geometry: geometry.Geometry
    groups: exchange.Matches
    orders: np.ndarray
    record: dict


def issue(task: Task, cfg: dict) -> Issued:
    """Fit every competing model before any assessment observations are available."""
    cuts = construct.compile_evidence(task.rule, task.rows)
    menus = {}
    work = {}
    for name, expanded in (("graph", True), ("linear", False)):
        try:
            menus[name], work[name] = construction.search_bank(
                task, cfg, expanded=expanded, cuts=cuts
            )
        except NUMERICAL as e:
            menus[name] = ()
            work[name] = {"failure": type(e).__name__}
    for name in ("dense", "small", "broad"):
        try:
            menus[name] = (
                construction.dense(task, cfg)
                if name == "dense"
                else models.reference(task, name)
            )
        except NUMERICAL as e:
            menus[name] = ()
            work[name] = {"failure": type(e).__name__}
    menus["single"] = models.leaders(menus["graph"])
    menus["hybrid"] = models.combine(menus["graph"], menus["broad"])
    g = geometry.build(task.d.b, task.d.query)
    groups = exchange.Matches.build(task.d)
    orders = groups.orders(cfg, storage.stream(cfg, "orders", task.design_id))
    maps = g.basis()
    records = {}
    for name, menu in menus.items():
        # Fail on mislabeled graphs before exposing the assessment responses.
        try:
            for model in menu:
                contrasts.project(model.law, model.label, maps)
        except NUMERICAL as e:
            menus[name] = ()
            work.setdefault(name, {})["failure"] = type(e).__name__
        records[name] = [m.record() for m in menus[name]]
    record = locks.plain(
        {
            "design": task.design_id,
            "source": task.source,
            "target": task.target,
            "start": task.start,
            "sd": task.d.sd,
            "fit_events": len(task.d.a),
            "assessment_events": len(task.d.b),
            "post_start_samples_per_event": task.d.steps,
            "clock": task.d.time.tolist(),
            "settings": task.info,
            "background": task.rule,
            "diagnostics": cuts.report,
            "work": work,
            "menus": records,
            "geometry": content_hash(asdict(g)),
            "dimensions": list(g.dimensions),
            "orders": storage.array_digest(orders),
            "assignments": len(orders),
            "reference_stream": content_hash([cfg["seed"], "null", task.design_id]),
            "procedures": cfg["methods"],
        }
    )
    return Issued(menus, g, groups, orders, record)


def evaluate(task: Task, law: Issued, b: np.ndarray, cfg: dict) -> dict:
    """Score one previously issued roster. No subsequent fitting or arm choice."""
    if (
        task.design_id != law.record["design"]
        or task.start != law.record["start"]
        or b.shape != (len(task.d.b) * task.d.steps,)
        or not np.isfinite(b).all()
    ):
        raise ValueError("Assessment design or measurement mismatch")
    ranks = contrasts.assess(
        law.geometry, b, law.menus, cfg, storage.stream(cfg, "null", task.design_id)
    )
    summary = {}
    submission = {}
    judgements = {}
    for arm, menu in law.menus.items():
        try:
            report, pre, post = review.weights(menu, b, law.geometry.dimensions, cfg)
        except NUMERICAL:
            report, pre, post = (
                {"withhold": ["numerical_failure"], "cut": 0, "raw": None},
                None,
                None,
            )
            ranks[arm] = {"depth": 0, "reason": "numerical_failure"}
        if not menu:
            ranks[arm] = {"depth": 0, "reason": "no_model"}
        if (
            ranks[arm].get("reason") == "numerical_failure"
            and "numerical_failure" not in report["withhold"]
        ):
            report["withhold"].append("numerical_failure")
        submission[arm] = review.answer(ranks[arm], report)
        summary[arm] = report
        if arm == cfg["primary"]:
            judgements = review.hypotheses(
                ranks[arm]["depth"],
                pre,
                post,
                not report["withhold"],
                task.source,
                task.target,
            )
        if arm in PAIRED:
            try:
                perm = review.permutation(menu, b, law.groups, law.orders, cfg["alpha"])
            except NUMERICAL:
                perm = {"depth": 0, "reason": "numerical_failure"}
            stress = {
                "depth": report["cut"],
                "reason": "unprotected_probability_cutoff",
            }
            if pre is None or not np.isfinite(pre).all():
                stress = {"depth": 0, "reason": "missing_class_or_fit"}
            ranks[arm + "_exchange"] = perm
            ranks[arm + "_posterior"] = stress

    for arm, result in ranks.items():
        if arm not in submission:
            submission[arm] = review.answer(result)
    if set(submission) != set(cfg["methods"]) or not judgements:
        raise ValueError("Incomplete assessment roster")
    return locks.plain(
        {
            "submission": submission,
            "probabilities": summary,
            "ranks": ranks,
            "specification": judgements,
            "illustration": assessment.witness(law.geometry, b, task.d.time),
        }
    )
