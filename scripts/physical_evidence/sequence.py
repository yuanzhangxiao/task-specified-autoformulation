"""Plan and assess increasingly specific claims about one frozen state."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pydantic import Field

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.verification_feedback.revise import record

from . import assurance, decision, nested, protocol, testing
from .geometry import Panel, Space


class Alternative(protocol.Strict):
    """Comparison only. New columns never change the prior on sensor means."""

    label: protocol.Name
    positions: list[list[float]]


class Question(protocol.Question):
    """First exclude a constant, then the primary rivals, then each extra group."""

    additional_groups: list[list[Alternative]] = Field(default_factory=list)


def _claims(q: Question, base: Panel) -> nested.Claims:
    """Apply the common measurement contract without looking at the readings."""
    extra = tuple(
        tuple(Space.affine(r.label, r.positions) for r in group)
        for group in q.additional_groups
    )
    return nested.tracking(base.spaces[0], (base.spaces[1:], *extra))


def plan(q: Question) -> dict:
    """Compute conditional power brackets at the proposed pilot prediction."""
    code = protocol.code()
    for path in (Path(__file__), Path(nested.__file__)):
        code["implementation"][f"{path.parent.name}/{path.name}"] = ids.sha(path)
    body = {"question": q.model_dump(), "code": code}
    if q.link != "unique_supported":
        return body | {"status": "withheld", "reason": q.link}
    rule, device, base = protocol.inputs(q)
    sequence = _claims(q, base)
    try:
        maps, prior = protocol.calibrated(q)
    except (ValueError, ArithmeticError) as exc:
        return body | {"status": "withheld", "reason": str(exc)}
    levels = []
    for panel in sequence.panels:
        if reason := panel.blockage:
            if not levels:
                return body | {"status": "withheld", "reason": reason}
            levels.append({"labels": panel.labels, "blocked": reason})
            break
        estimate = assurance.bracket(
            panel,
            prior,
            maps[0].prediction,
            device,
            rule,
            q.target_power,
            q.integer_cap,
        )
        scenario = decision.prospect(
            panel,
            prior,
            maps[0].prediction,
            device,
            [q.repeats, *q.alternatives],
            rule,
            q.target_power,
        )
        levels.append({"labels": panel.labels, "integer_bracket": estimate, **scenario})
    return body | {
        "status": "planned",
        "levels": levels,
        "conditional_mean": maps[0].prediction.tolist(),
        "committed_readings": q.repeats * len(q.positions),
        "pilot_size": len(q.pilot_ids),
    }


def _readings(q: Question, data: protocol.Observation, pin: str) -> np.ndarray:
    if (data.plan_sha256, data.sensor, data.positions) != (pin, q.sensor, q.positions):
        raise ValueError("Wrong commitment, sensor or order")
    a = np.asarray(data.readings, float)
    if a.shape != (q.repeats, len(q.positions)):
        raise ValueError("Incorrect measurement array")
    if len(np.unique(a, axis=0)) != (1 if q.rho == 1 else q.repeats):
        raise ValueError("Duplicate pattern disagrees with declared instrument law")
    return a.mean(axis=0)


def run(
    question: Path,
    dest: Path,
    *,
    measurement: Path | None = None,
    pin: str | None = None,
    verify: bool = False,
) -> dict:
    """Check the externally retained design pin before opening the measurements."""
    if any(p.is_symlink() for p in (question, dest, measurement) if p is not None):
        raise ValueError("Unexpected symbolic link")
    q = Question.model_validate(read_json(question))
    body = plan(q)
    with _lock(dest):
        if measurement is None:
            return {
                "plan": record(dest, "plan", body, verify),
                "status": body["status"],
            }
        if (
            not pin
            or body["status"] != "planned"
            or record(dest, "plan", body, True) != pin
        ):
            raise ValueError("Need the external pin of a supported question")
        data = protocol.Observation.model_validate(read_json(measurement))
        y = _readings(q, data, pin)
        rule, device, base = protocol.inputs(q)
        _, prior = protocol.calibrated(q)
        sequence = _claims(q, base)
        sd = device.effective(q.repeats)
        receipt = sequence.assess(prior, y, sd, rule)
        # Explain which clauses remain open, while keeping the joint verdict.
        for level, panel in zip(receipt["levels"], sequence.panels, strict=False):
            if level["status"] == "withheld":
                break
            d = panel.distances(y)
            p = testing.p_values(panel, d, sd, rule)[0]
            level["observed_rms"] = d[0].tolist()
            level["p_values"] = p.tolist()
            level["open_tests"] = [
                k for k, v in zip(panel.labels, p, strict=True) if v > rule.alpha
            ]
            level["posterior_passed"] = level["posterior_lower"] >= rule.threshold
        result = receipt | {
            "plan": pin,
            "measurement_sha256": ids.content_hash(data.model_dump()),
        }
        return {
            "assessment": record(dest, "assessment", result, verify),
            "endorsed_levels": receipt["endorsed_levels"],
            "endorsed_exclusions": receipt["endorsed_exclusions"],
            "causal_role": receipt["causal_role"],
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(required=True)
    for mode in ("plan", "assess"):
        sub = commands.add_parser(mode)
        sub.add_argument("--question", required=True, type=Path)
        sub.add_argument("--dest", required=True, type=Path)
        sub.add_argument("--verify", action="store_true")
        if mode == "assess":
            sub.add_argument("--measurement", required=True, type=Path)
            sub.add_argument("--pin", required=True)
    print(json.dumps(run(**vars(p.parse_args())), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
