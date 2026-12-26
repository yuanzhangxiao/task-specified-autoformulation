"""Do not conflate an upstream relay with restorative feedback."""

from dataclasses import asdict

from scripts.feedback_paths import audit, integrate
from scripts.process_evidence import determine, interpret, optimize, proposals
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator
from tests.test_process_evidence_interpret import B, claim, prior, record
from tests.test_process_evidence_proposals import seed


def test_pure_and_leaky_interpretations_are_separate():
    m, theta = seed()
    active = {("y1", "z1"): "+", ("z1", "y1"): "-", ("u1", "y1"): "+"}
    p = audit.Profile(m.z, m.edges, active, None, [])
    assert determine.accumulated(p, m, theta, "y1")["status"] == "unresolved"
    (pure, init), _ = proposals.simplify(brief(), m, theta, "y1", False)
    assert determine.accumulated(p, pure, init, "y1")["status"] == "consistent"
    assert determine.opposition(p, "u1", "y1")["status"] == "consistent"
    active["z1", "y1"] = "+"
    assert determine.opposition(p, "u1", "y1")["status"] == "unresolved"


def test_scoring_unchanged_equation_under_both_hypotheses():
    raw, m = oscillator()
    b = brief()
    data = integrate.Data.prepare(b, raw)
    scope = interpret.bind(
        B,
        prior(claim("hidden_relay")),
        record(claim("opposition"), claim("driver_unspecified_opposition")),
    )
    point = optimize.attempt(b, data, {"model": asdict(m), "start": 1}, [], budget=52)
    result = determine.evaluate(b, data, raw, point, "slot", scope)
    assert result["process"].grade("protected") == "supported"
    assert result["strict"].grade("protected") == "conflicting"
    assert result["strict"].loss == result["process"].loss
