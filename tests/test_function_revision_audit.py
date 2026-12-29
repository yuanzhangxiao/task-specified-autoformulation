"""Check evidence against the modified dynamical system, never the old rate."""

import json
from dataclasses import asdict

import numpy as np
import pytest

from scripts.flow_verifier import engine
from scripts.function_revision import audit, field
from scripts.independent_verifier import training
from scripts.joint_fitting import recovery
from tests.test_feedback_paths_fit import oscillator
from tests.test_flow_verifier_engine import reading
from tests.test_function_revision_field import term
from tests.test_function_revision_geometry import profile
from tests.test_independent_verifier_measurement import law
from tests.test_process_evidence_interpret import B


def example(k="path"):
    rows, m = oscillator()
    t = training.Training.prepare(B, rows)
    req = reading(k)
    noise = law() | {"target_sd": {"position": 0.0}}
    checks = [
        {
            "feature": "peak",
            "target": "y1",
            "role": "optional",
            "lower": 1e4,
            "upper": 1e6,
        }
    ]
    ctx = engine.context(t, req, noise, checks)
    return t, ctx, asdict(m)


@pytest.mark.parametrize(
    "k",
    [
        "path",
        "route_via",
        "gain_via",
        "opposing_recovery",
        "exclusive_production",
        "accumulated_opposition",
    ],
)
def test_actual_rate_activity_and_separate_optional_evidence(k):
    t, c, model = example(k)
    aug = field.build(B, model, term())
    f, d, p = profile()
    new = np.r_[p, 0.01]
    real = recovery.assess(B, d, aug, new)
    old = recovery.assess(B, d, f, p)
    row = audit.assess(t, c, model, term(), real)
    assert row["optional"][0]["status"] == "conflict"
    assert row["cost"][1] == len(model["flows"]) + 1
    assert row["checks"][0]["status"] == "consistent"
    if k in {"opposing_recovery", "route_via", "gain_via", "exclusive_production"}:
        assert row["checks"][1]["status"] != "consistent"
    json.dumps(row, allow_nan=False)
    m, sys = audit.realize(t, c, model, term(), real)
    assert m.r.profile.details != old["edges"]
    assert m.field.count == len(new)
    assert sys.rhs.numel() == 2
    with pytest.raises(ValueError, match="activity"):
        audit.assess(t, c, model, term(), real | {"edges": old["edges"]})


def test_cannot_trade_away_a_single_matched_recovery_or_output():
    a = {
        "kind": "opposing_recovery",
        "role": "required",
        "status": "unresolved",
        "evidence": {"expected": [1, 1], "fitted": [1, 0]},
    }
    b = a | {"evidence": {"expected": [1, 1], "fitted": [0, 1]}}

    def entry(loss, per, event, claim):
        return {
            "result": {"loss": loss, "per_target": per, "per_event": event},
            "review": {"checks": [claim]},
        }

    before = entry(1, [0.1, 1.9], [1.2, 0.8], a)
    r = audit.compare(before, entry(0.8, [0.12, 1.48], [1.4, 0.2], b), larger=True)
    assert r["reasons"] == [
        "lost_matched_response",
        "companion_regression",
        "worst_event_regression",
    ]
    assert not audit.compare(
        before,
        entry(0.8, [0.08, 1.52], [1, 0.6], a | {"status": "conflict"}),
        larger=True,
    )["passed"]
    assert audit.compare(before, entry(0.8, [0.08, 1.52], [1, 0.6], a), larger=True)[
        "passed"
    ]


def test_univariate_term_never_uses_a_decoy_coordinate():
    t, c, model = example()
    add = term() | {
        "term": {"operation": "tanh(T)", "template": "A*Y", "settings": [1.5]}
    }
    f = field.build(B, model, add)
    _, d, p = profile()
    actual = recovery.assess(B, d, f, np.r_[p, 0.02])
    m, _ = audit.realize(t, c, model, add, actual)
    assert m.r.model.flows[-1].factors == ("z1",)
    assert not any(
        s.startswith("X =") for s in field.equations(B, model, add, actual["theta"])
    )


def test_quantitative_losses_cannot_hide_behind_aggregate_failure():
    from scripts.flow_verifier import features

    def row(a, b):
        bound = features.Bound("peak", 0.9, 1.1, "required")
        points = [
            features.assess([0.0, 1.0], [0.0, 1.0], [0.0, v], 0.0, bound)
            for v in (a, b)
        ]
        check = {
            "kind": "peak",
            "source": "y1",
            "target": "y1",
            "role": "required",
            "basis": "explicit_interval",
            "status": "conflict",
            "events": points,
        }
        result = {
            "loss": ((a - 1) ** 2 + (b - 1) ** 2) / 2,
            "per_target": [((a - 1) ** 2 + (b - 1) ** 2) / 2],
            "per_event": [(a - 1) ** 2, (b - 1) ** 2],
        }
        return {"result": result, "review": {"checks": [check]}}

    old, changed = row(1.0, 2.0), row(1.3, 1.4)
    assert audit.compare(old, changed, larger=True)["reasons"] == [
        "lost_interval_event"
    ]
    changed["review"]["checks"][0]["events"][1]["model"]["interval"] = [0.0, 2.0]
    with pytest.raises(ValueError, match="Unmatched"):
        audit.compare(old, changed, larger=True)
