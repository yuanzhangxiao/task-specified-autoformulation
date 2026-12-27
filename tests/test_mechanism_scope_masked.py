"""Exercise the name-free replay after the public responsibilities are bound."""

from dataclasses import asdict

from scripts.feedback_paths import integrate
from scripts.mechanism_scope import masked
from scripts.process_evidence import interpret, study
from tests.test_feedback_paths_fit import oscillator
from tests.test_process_evidence_interpret import B, claim, prior, record


def test_task_mask_retains_only_typed_nominations_and_roles():
    rows, m = oscillator()
    d = integrate.Data.prepare(B, rows)
    bound = interpret.bind(B, prior(claim("hidden_relay")), record())
    previous = {
        "r": {
            "option": {"model": asdict(m), "text": "retired-claims"},
            "result": {"issues": [], "loss": 0.25, "theta": [1]},
        }
    }
    x = study.Case("identity", B, d, rows, {"text": "old"}, previous, bound, "secret")
    other = masked.mask(x)
    assert other.brief.text == "" and other.old == {} and other.binding == ""
    assert not set(B.keys.values()) & set(other.brief.keys.values())
    assert other.brief.clauses() == B.clauses()
    assert set(other.bound["process"][0]) == {"source", "target", "kind", "citation"}
    assert "retired-claims" not in str(other.records)
    assert "position" not in str(other.rows)
    assert masked.scores({}) == {}
