"""Support substitution cannot import coefficients or change the fitting problem."""

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.orion_support import joint


def test_names_only_and_order(tmp_path):
    names = ["speed/Q", "storage/v"]
    for i in range(2):
        path = tmp_path / f"choice-{i}.json"
        sealed_write(
            path,
            {
                "choice": {"selected": {"terms": names, "point": [i], "loss": i}},
                "model": {"scales": i},
            },
        )
        assert joint.terms_only(path) == tuple(names)
    for terms in (["speed/Q", "speed/Q"], ["missing"], [3], {"a": 1}):
        with pytest.raises(ValueError):
            joint.support(terms)


def test_identical_parent_and_zero_start(monkeypatch):
    low, hi = joint.edits.bounds(())
    p = 0.5 * (low + hi)
    monkeypatch.setattr(joint.optimize, "basis", lambda rows, parent: (rows, True, p))

    class Recorder:
        def __init__(self, data):
            assert data == ["retained"]

        def fit(self, terms, point, locked, cap):
            assert locked and cap == 720
            np.testing.assert_array_equal(point[: len(p)], p)
            assert not point[len(p) :].any()
            return {
                "point": point.tolist(),
                "terms": list(terms),
                "start": point.tolist(),
                "cap": cap,
                "calls": 2,
            }

    monkeypatch.setattr(joint.optimize, "Panel", Recorder)
    for terms in [(), ("activation/M",), ("speed/Q", "storage/v")]:
        out = joint.solve(["retained"], {}, terms)
        joint.check_trial(out, p, terms, True)
        out["point"][1] += 0.01
        with pytest.raises(ValueError, match="Invalid fitted"):
            joint.check_trial(out, p, terms, True)
        with pytest.raises(ValueError, match="Different training"):
            joint.check_trial(out | {"cap": 15}, p, terms, True)
    with pytest.raises(ValueError, match="unexpanded"):
        joint.initial(np.r_[p, 1], ())


def test_qualified_failure_and_missing_endpoint(monkeypatch):
    p = np.ones(joint.edits.N)
    monkeypatch.setattr(joint.optimize, "basis", lambda *args: ([], False, p))

    def fail(_):
        raise ArithmeticError("bad mesh")

    monkeypatch.setattr(joint.optimize, "Panel", fail)
    z = joint.solve([], {}, ())
    assert z["audit"]["failure"] == "bad mesh"
    joint.check_trial(z, p, (), False)
    with pytest.raises(ValueError, match="failure reason"):
        joint.check_trial(z | {"audit": {}}, p, (), False)
