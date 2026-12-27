"""Regression checks for the held-fixed controls and diagnostic denominators."""

from copy import deepcopy

import pytest

from scripts.effect_verifier import contrasts, supplement, sweep
from scripts.effect_verifier.language import Atom
from tests.test_effect_verifier_checks import mod


def control(method):
    r = {
        "earlier": {},
        "loss": 0.002,
        "cost": [1],
        "witness": "abc",
        "signature": "def",
        "cases": {method: {"supported": True}},
    }
    return {
        "original": "p",
        "selection": {method: {"primary": "p"}},
        "models": {"p": r},
    }


def test_control_rejects_recomputed_forecast_or_scientific_grade_drift():
    old, new = control("effects"), control("reverse")
    supplement.match(old, new)
    for path, value in (
        (("original",), "q"),
        (("selection", "reverse", "primary"), "q"),
        (("models", "p", "cases", "reverse", "supported"), False),
        (("models", "p", "cost"), [2]),
        (("models", "p", "loss"), 0.002001),
        (("models", "p", "signature"), "abc"),
        (("models", "p", "witness"), "changed"),
    ):
        bad = deepcopy(new)
        obj = bad
        for k in path[:-1]:
            obj = obj[k]
        obj[path[-1]] = value
        with pytest.raises(ValueError):
            supplement.match(old, bad)


def test_uniform_questions_retain_basis_and_separate_structures_from_fits():
    m = mod()
    claim = Atom("u1", "y1", "opposition")
    probe = sweep.inquiry(m, claim)
    assert probe["effects"]["status"] == "consistent"
    assert probe["effects"]["basis"] == "training_grid"
    assert probe["analytic"]["status"] == "unresolved"
    recovery = Atom("u1", "y1", "adaptation")
    q = {claim.code(): probe, recovery.code(): sweep.inquiry(m, recovery)}
    case = {"questions": q, "pairs": []}
    one = ("k", "model", "structure", case)
    two = ("k", "restart", "structure", case)
    stats = contrasts.count([one, two])
    assert stats["fits"] == 2 and stats["structures"] == 1 and stats["questions"] == 4
    assert stats["cross_checks"]["opposition_to_recovery"] == {"unresolved": 2}
    with pytest.raises(ValueError, match="Repeated fit"):
        contrasts.count([one, one])


def test_hypothetical_probes_cannot_change_the_question_during_replay():
    claim = Atom("u1", "y1", "opposition")
    probe = sweep.inquiry(mod(), claim)
    case = {"questions": {claim.code(): probe}, "pairs": []}
    prop = {"kind": claim.kind, "source": claim.source, "target": claim.target}
    record = {
        "signature": "s",
        "cases": {
            k: {"checks": [{}, prop | {"positive": v.copy()}]} for k, v in probe.items()
        },
    }
    item = {
        "models": {"slot": record},
        "selection": {"effects": {"qualified": ["slot"], "band": ["slot"]}},
        "original": "slot",
    }
    evidence = {"k": {"slot": case}}
    case["questions"][claim.code()]["effects"]["status"] = "conflict"
    with pytest.raises(ValueError, match="mathematical question changed"):
        contrasts.collect({"k": item}, evidence)
