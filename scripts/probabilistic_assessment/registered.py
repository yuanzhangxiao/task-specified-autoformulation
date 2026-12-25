"""Register a fixed input question, learn on panel A, then test with A and B."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.constructed_assessment import apply, task
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment import geometry, storage

from . import evidence, magnitudes, posterior, reserve, sequential
from .__main__ import bind


def _schema(design: dict, cfg: dict):
    """Check permitted fields and schedules with no access to response observations."""
    ids.exact(design, {"statement", "background", "assumptions", "experiment", "prior"})
    packet = design["experiment"]
    ids.exact(packet, {"time", "sd", "query", "a", "b"})
    ids.exact(packet["a"], {"x"})
    ids.exact(packet["b"], {"x"})
    public = {k: v for k, v in design.items() if k != "prior"}
    public["experiment"] = {**packet, "a": {"x": packet["a"]["x"]}}
    fit = public["experiment"]["a"]
    fit["y"] = np.zeros((len(fit["x"]), len(packet["time"]))).tolist()
    check = apply.prepare(public, cfg)
    del fit["y"]
    prior = posterior.Prior.read(design["prior"])
    if not all(1e-10 <= a / check.d.sd <= 1e8 for a in (prior.scale, prior.delta)):
        raise ValueError("Unsupported prior and effect size units")
    return check.d, public, prior


def design_summary(d, delta: float) -> dict:
    """Estimate prospective power for each B interval, without fitting or labels."""
    a, b = (geometry.build(s, d.query).dimensions for s in (d.a, d.b))
    tests = sum(n > 0 for n in b)
    return {
        "dimensions_a": a,
        "dimensions_b": b,
        "b_power_for_positive_lower_limit_at_delta": [
            magnitudes.power_at(n, delta, d.sd, evidence.ALPHA / tests) if n else None
            for n in b
        ],
    }


def run(
    stage: str,
    design: Path,
    root: Path,
    registered: str | None = None,
    training: Path | None = None,
    issued: str | None = None,
    outcomes: Path | None = None,
    rule: str = "likelihood",
) -> dict:
    """Require external digests at both data boundaries and refuse changed inputs."""
    steps = {
        "register": (False, False, False, False),
        "issue": (True, True, False, False),
        "assess": (True, True, True, True),
    }
    if steps.get(stage) != tuple(
        q is not None for q in (registered, training, issued, outcomes)
    ):
        raise ValueError("Pass training after register. Pass outcomes only at assess.")
    cfg = task.settings()
    if rule not in ("likelihood", "reserve"):
        raise ValueError("Unknown registered policy")
    assess = sequential.assess if rule == "likelihood" else reserve.assess
    raw = ids.sha(design)
    d, public, prior = _schema(storage.read(design, raw), cfg)
    with _lock(root):
        pin = bind(
            root,
            cfg,
            {"preregistered": raw, "rule": rule},
            extra=("registered", "sequential", "reserve"),
        )
        plan = root / "registration.json"
        forecasts = root / "forecasts.json"
        if registered is not None:
            storage.read(plan, registered)
        ids.write(
            plan,
            {
                "plan": pin,
                "raw_design": raw,
                "alpha": cfg["alpha"],
                "rule": rule,
                "question": public["statement"],
                "query": d.query,
                **design_summary(d, prior.delta),
            },
        )
        if stage == "register":
            return {"registered": ids.sha(plan), **design_summary(d, prior.delta)}
        if issued is not None:
            storage.read(forecasts, issued)
        a = ids.sha(training)
        y = storage.read(training, a)
        ids.exact(y, {"y"})
        public["experiment"]["a"].update(y)
        case = apply.prepare(public, cfg)
        forecast = evidence.issue(case, prior, cfg)
        ids.write(
            forecasts,
            {
                "registered": registered,
                "training": a,
                "value": locks.plain(forecast.record()),
            },
        )
        if stage == "issue":
            return {
                "issued": ids.sha(forecasts),
                "dimensions": forecast.law.geometry.dimensions,
            }
        b = ids.sha(outcomes)
        response = case.outcome(storage.read(outcomes, b))
        marker = ids.write(root / "outcomes.json", {"issued": issued, "response": b})[
            ids.DIGEST
        ]
        report = locks.stage(
            root,
            "assessment",
            marker,
            lambda: assess(case, forecast, response, cfg, public["statement"]),
        )
        answer = report["assessment"]
        return {
            "result": ids.sha(root / "assessment.json"),
            "decision": report["registered"],
            "judgement": answer["judgement"],
            "action": answer["action"],
            "b_magnitude": report["independent_sizes"]["largest_observed_block"],
            "b_flags": report["independent_flags"],
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("register", "issue", "assess"))
    p.add_argument("--design", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--registered")
    p.add_argument("--training", type=Path)
    p.add_argument("--issued")
    p.add_argument("--outcomes", type=Path)
    p.add_argument("--rule", choices=("likelihood", "reserve"), default="likelihood")
    print(json.dumps(run(**vars(p.parse_args())), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
