"""Regression probes for completion-time certificates on synthetic commands."""

from dataclasses import asdict

import pytest

from scripts.feedback_paths.graph import Flow, Model
from scripts.graph_completion import trace
from scripts.information_revision import masked
from scripts.information_revision.evidence import Evidence, Uncertainty
from tests.test_integrated_revision_evidence import TARGETS, pair

Z = [0.0] * 4
X = [0.0, 1.0, 0.0, 0.0]


def blocked(*, upstream=False, extra=False, shape="level"):
    g = [
        Flow(("+z1",), "level", ("u1", "u2") if upstream else ("u1",)),
        Flow(("+y1",), shape, ("z1",) if upstream else ("u2", "z1")),
    ]
    if extra:
        g.append(Flow(("+y1",), "level", ("z1", "z1")))
    return asdict(Model(("zero",), tuple(g)))


def test_completed_support_survives_failure_of_every_gain_on_its_seed():
    ev = Evidence(pair((Z, Z), (X, Z), TARGETS))
    d = trace.diagnose(ev, blocked())
    assert d.gaps[0].sources == ("u1",)
    assert d.gaps[0].zero_factors == ("u2",)
    assert d.gaps[0].masked_processes == (1,)
    assert d.gaps[0].pair() == ev.pairs[0]
    assert d.total == pytest.approx(masked.study(ev, {"model": blocked()})["floor"])
    assert d.total > 0 and not trace.diagnose(ev, blocked(extra=True)).gaps
    assert not trace.diagnose(ev, blocked(shape="inhibit")).gaps
    # No level or sampled derivative is used to clear a contradiction.
    assert (
        trace.eligibility(ev, {"model": blocked(), "result": {"loss": d.total}})[0]
        == "complete"
    )
    with pytest.raises(ArithmeticError):
        trace.eligibility(ev, {"model": blocked(), "result": {"loss": 0}})


def test_upstream_gate_cannot_recall_lost_commands_but_downstream_can():
    v = [0.0, 0.0, 0.0, 1.0]
    ev = Evidence(pair((Z, v), (X, v), TARGETS))
    d = trace.diagnose(ev, blocked(upstream=True))
    e = trace.diagnose(ev, blocked())
    assert d.locations() - e.locations() == {(0, 1, "y1", 3)}
    # A product that vanishes at BOTH knots can be active between them.
    ramps = Evidence(
        pair((Z, [1.0, 0.0, 0.0, 0.0]), (X, [1.0, 0.0, 0.0, 0.0]), TARGETS)
    )
    assert not trace.diagnose(ramps, blocked(upstream=True)).gaps
    uncertain = Evidence(ev.t, Uncertainty("gaussian", {"y1": 0.001}))
    with pytest.raises(ValueError, match="clean"):
        trace.diagnose(uncertain, blocked())
    assert trace.eligibility(uncertain, None)[0] == "uncertain_data"


def test_near_zero_unknown_function_and_ambiguous_design():
    tiny = [1e-13] * 4
    assert not trace.diagnose(
        Evidence(pair((Z, tiny), (X, tiny), TARGETS)), blocked()
    ).gaps
    ev = Evidence(pair((Z, Z), (X, Z), TARGETS))
    assert not trace.diagnose(
        ev, blocked(), {"axes": [{"name": "u1"}], "target": "y1"}
    ).gaps
    duplicate = Evidence(pair((Z, Z), (Z, Z), TARGETS))
    assert trace.eligibility(duplicate, None)[0] == "inconsistent_inputs"
    assert trace.eligibility(ev, None)[0] == "outside_ode_scope"
    different = Evidence(pair((Z, Z), (X, Z), TARGETS, starts=(0.1, 0.2)))
    assert not trace.diagnose(different, blocked()).gaps
