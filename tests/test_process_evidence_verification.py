"""The independent solution must use one latent start and linear interpolation."""

from dataclasses import asdict

import numpy as np
import pytest

from scripts.feedback_paths import integrate
from scripts.graph_release import locks
from scripts.process_evidence import coordinates, masking, proposals, verification
from tests.test_process_evidence_coordinates import varying
from tests.test_process_evidence_interpret import claim
from tests.test_process_evidence_proposals import seed


@pytest.mark.parametrize(
    ("driver", "link", "power"),
    [
        ("ratio", "odds", "mixed"),
        ("level", "linear", "linear"),
        ("log", "log", "quadratic"),
        ("asinh", "odds", "linear"),
        ("tanh", "log", "cubic"),
        ("sat", "linear", "linear"),
    ],
)
def test_independent_readout(driver, link, power):
    b, rows, data = varying()
    s = coordinates.Link(link, driver, power, 1.1, "u1", "y1")
    v = [0.3] * len(s.names)
    v[2] = -0.18
    r = {"option": {"readout": asdict(s)}, "result": {"theta": v, "issues": []}}
    q = integrate.inputs(rows[-1])
    given = coordinates.simulate(b, data.info, r, q)[0]
    actual = verification.compute(b.keys, data.info, r, q)
    np.testing.assert_allclose(actual["position"], given["position"], rtol=1.0e-7)
    r["result"]["theta"].append(3.0)
    with pytest.raises(ValueError):
        verification.compute(b.keys, data.info, r, q)


def test_all_text_and_identifying_names_can_be_hidden_before_nomination():
    b, events, d = varying()
    m, p = seed()
    previous = {
        "r": {
            "option": {"model": asdict(m)},
            "result": {"theta": p, "loss": 3.0, "issues": []},
        }
    }
    claims = [claim("shared_loss", "y1") | {"quote": "test"}]
    bound = {"strict": claims, "process": claims, "triggers": ["shared_loss"]}
    result = masking.anonymous(b, events, previous, bound)
    offers, ledger = proposals.nominate_all(b, d, events, previous, bound)
    assert offers and result == locks.plain(
        {"options": offers, "trace": ledger, "contrasts": []}
    )
