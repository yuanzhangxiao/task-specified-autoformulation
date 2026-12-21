"""A family can be right even when its two fixed scales are inadequate."""

import math

import numpy as np
import pytest

from scripts.interaction_evidence import argument_scale as scaling
from scripts.interaction_evidence import transfer


def test_fit_a_common_unknown_scale():
    box = transfer.training(2)
    m = scaling.profile(box, {"sine": ["sin(X*Y)", "X**2"], "empty": []})
    assert m["sine"]["grid"]["training"] > 1e-6
    selected = m["sine"]["fitted"]
    assert selected["training"] < 1e-12
    assert selected["term"]["scale"] == pytest.approx(math.sqrt(3), abs=1e-6)
    assert m["empty"]["grid"] == m["empty"]["fitted"]
    assert m["empty"]["fitted"]["term"] is None


def test_bounds_are_checked_for_every_continuous_argument():
    box = transfer.training(0)
    form = {"family": "exp(X*Y)", "arguments": ["u", "v"]}
    assert "exp" in scaling.term(box, form, 1)
    for n in (1.5, 3, 4, np.nan, 0):
        with pytest.raises(ValueError):
            scaling.term(box, form, n)
