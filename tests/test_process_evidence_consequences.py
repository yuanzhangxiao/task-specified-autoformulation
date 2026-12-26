"""Recover a scaled hidden integral and check an actual attracting limit."""

from dataclasses import asdict
from fractions import Fraction

import pytest

from scripts.process_evidence import consequences, coordinates, proposals
from tests.test_process_evidence_coordinates import varying
from tests.test_process_evidence_proposals import seed


def test_held_limit_is_distinct_from_exact_return():
    b, _, data = varying()
    law = coordinates.Link("odds", "log", "linear", 1.0, "u1", "y1")
    x = [0.125, 0.25, -0.35, 0.2, 0.4]
    unit = data.info["scale"]["position"]
    a = consequences.equilibrium(b, law, x, data.info, [unit / 2])
    lo, hi = map(Fraction, a["bracket"])
    assert lo <= Fraction(unit) / 2 <= hi and a["equal_to_every_start"]
    assert a["status"] == "attracting" and a["response_sign"] == -1
    assert not consequences.equilibrium(b, law, x, data.info, [unit * 0.4])[
        "equal_to_every_start"
    ]
    assert (
        consequences.equilibrium(b, law, x, data.info, [unit * 2])["status"]
        == "invalid_start"
    )
    x[0] = 0.6
    assert (
        consequences.equilibrium(b, law, x, data.info, [unit * 0.4])["status"]
        == "no_interior_root"
    )
    x[2] = 0.0
    assert (
        consequences.equilibrium(b, law, x, data.info, [unit * 0.4])["status"]
        == "inactive"
    )


def test_sign_reversal_and_original_physical_units():
    b, _, data = varying()
    model, point = seed()
    opt, alt = proposals.simplify(b, model, point, "y1", False)
    m, x = opt

    def check(m, x):
        return consequences.pure_return(
            b, {"option": {"model": asdict(m)}, "result": {"theta": x}}, data.info
        )

    assert check(*alt) is None
    facts = check(m, x)
    assert facts["integral_rate"] == pytest.approx(
        x[3] / (x[4] * data.info["duration"] * data.info["scale"]["position"])
    )
    assert facts["hidden_start"] == pytest.approx(x[5] / x[4])
    assert facts["feedback"] < 0
    with pytest.raises(ValueError):
        check(m, x[:-1])
