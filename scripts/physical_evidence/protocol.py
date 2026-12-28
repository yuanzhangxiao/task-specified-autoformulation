"""Two-stage numerical interface for a new, independently specified question."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from autoformalism.fitting.public_fitting import _lock, _runtime
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.verification_feedback.revise import record

from . import assurance, bayes, decision
from .geometry import Instrument, Panel, Policy, Space, norm

Name = Annotated[str, Field(min_length=1, max_length=512)]
Digest = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Trace(Strict):
    """One prespecified quantity or a joint proxy with several covariates."""

    label: Name
    pilot: list[list[float]]
    positions: list[list[float]]


class Question(Strict):
    """Freeze calibration data, the role assignment and a single future budget."""

    forecast_sha256: Digest
    role: Name
    sensor: Name
    link: Literal["unique_supported", "ambiguous", "unlinked", "unsupported"]
    positions: list[Name]
    pilot_ids: list[Name]
    pilot_readings: list[float]
    proposed: Trace
    rivals: list[Trace] = Field(min_length=1)
    tolerance: float
    sd: float
    repeats: int = Field(ge=1)
    alpha: float
    posterior_threshold: float
    target_power: float
    alternatives: list[int]
    integer_cap: int = Field(default=128, ge=1, le=4096)
    rho: float = 0.0
    bias: float = 0.0
    outside_mass: float = 0.0


class Observation(Strict):
    """Rows are instruments or replicate trials, columns are frozen positions."""

    plan_sha256: Digest
    sensor: Name
    positions: list[Name]
    readings: list[list[float]]


def code() -> dict:
    here = Path(__file__).parent
    deps = [
        *(
            here / (name + ".py")
            for name in (
                "geometry",
                "testing",
                "bayes",
                "design",
                "assurance",
                "decision",
                "protocol",
            )
        ),
        here.parent / "pathway_assessment/geometry.py",
        here.parent / "probabilistic_assessment/magnitudes.py",
    ]
    return {
        "implementation": {f"{p.parent.name}/{p.name}": ids.sha(p) for p in deps},
        "runtime": _runtime(),
    }


def inputs(q: Question) -> tuple[Policy, Instrument, Panel]:
    used = q.positions + q.pilot_ids
    if len(used) != len(set(used)) or len(q.pilot_ids) != len(q.pilot_readings):
        raise ValueError("Need disjoint, uniquely identified positions")
    if (
        not 0 < q.alpha < q.target_power < 1
        or min([q.repeats, *q.alternatives]) < 1
        or len({q.proposed.label, *(s.label for s in q.rivals)}) != len(q.rivals) + 1
    ):
        raise ValueError("Invalid design")
    if any(len(x) != 1 for x in q.proposed.positions):
        raise ValueError("Prespecify one scalar participant")
    policy = Policy(q.tolerance, q.alpha, q.posterior_threshold, q.bias, q.outside_mass)
    device = Instrument(q.sd, q.rho)
    panel = Panel(
        tuple(Space.affine(t.label, t.positions) for t in (q.proposed, *q.rivals))
    )
    if panel.n != len(q.positions):
        raise ValueError("Traces use different positions")
    return policy, device, panel


def calibrated(q: Question) -> tuple[list[decision.ReadingMap], bayes.Mixture]:
    pilot = np.asarray(q.pilot_readings, float)
    if len(pilot) < 2 or np.ptp(pilot) == 0:
        raise ValueError("A variable pilot is required")
    maps = [
        decision.calibrate(trace.pilot, pilot, trace.positions)
        for trace in (q.proposed, *q.rivals)
    ]
    prior = bayes.centered_prior(
        np.array([link.prediction for link in maps]),
        float(pilot.mean()),
        float(norm(pilot - pilot.mean()) / np.sqrt(len(pilot))),
    )
    return maps, prior


def plan_body(q: Question) -> dict:
    head = {"question": q.model_dump(), "code": code()}
    if q.link != "unique_supported":
        return head | {"status": "withheld", "reason": q.link}
    rule, device, panel = inputs(q)
    if reason := panel.blockage:
        return head | {"status": "withheld", "reason": reason}
    try:
        maps, prior = calibrated(q)
        integer = assurance.bracket(
            panel,
            prior,
            maps[0].prediction,
            device,
            rule,
            q.target_power,
            q.integer_cap,
        )
        forecast = decision.prospect(
            panel,
            prior,
            maps[0].prediction,
            device,
            [q.repeats, *q.alternatives],
            rule,
            q.target_power,
        )
    except (ArithmeticError, ValueError) as exc:
        return head | {"status": "withheld", "reason": str(exc)}
    return head | {
        "pilot_coefficients": [[link.intercept, *link.slopes] for link in maps],
        "pilot_rms": [link.rms_pilot for link in maps],
        "prospective_means": [link.prediction.tolist() for link in maps],
        "labels": panel.labels,
        "df": panel.df.tolist(),
        "integer_bracket": integer,
        **forecast,
    }


def assess_body(q: Question, pin: str, data: Observation) -> dict:
    rule, device, panel = inputs(q)
    if q.link != "unique_supported" or panel.blockage:
        raise ValueError("Assessment withheld")
    if (
        data.plan_sha256 != pin
        or data.sensor != q.sensor
        or data.positions != q.positions
    ):
        raise ValueError("Measurements do not match the precommitted design")
    raw = np.asarray(data.readings, float)
    if raw.shape != (q.repeats, panel.n):
        raise ValueError("One complete, precommitted measurement array required")
    count = len(np.unique(raw, axis=0))
    if count != (1 if device.rho == 1 else q.repeats):
        raise ValueError("Repeated rows disagree with declared dependence")
    _, prior = calibrated(q)
    return {
        "plan": pin,
        "measurement_sha256": ids.content_hash(data.model_dump()),
        **decision.assessment(
            panel, prior, raw.mean(axis=0), device.effective(q.repeats), rule
        ),
    }


def run(
    dest: Path,
    question: Path,
    *,
    measurement: Path | None = None,
    pin: str | None = None,
    verify: bool = False,
) -> dict:
    """Commit before reading new observations. Replay independently on verification."""
    if (
        dest.is_symlink()
        or question.is_symlink()
        or (measurement is not None and measurement.is_symlink())
    ):
        raise ValueError("Unexpected symbolic link")
    q = Question.model_validate(read_json(question))
    body = plan_body(q)
    with _lock(dest):
        if measurement is None:
            digest = record(dest, "plan", body, verify)
            return {"plan": digest, "status": body["status"]}
        if (
            not pin
            or body["status"] != "planned"
            or record(dest, "plan", body, True) != pin
        ):
            raise ValueError("Need the external plan commitment for this question")
        obs = Observation.model_validate(read_json(measurement))
        result = assess_body(q, pin, obs)
        return {
            "assessment": record(dest, "assessment", result, verify),
            "status": result["status"],
        }
