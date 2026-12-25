"""Fail closed on a reused history or a command mismatch."""

import numpy as np
import pytest

from scripts.fit_allocation import calibrate, issue, study
from scripts.transfer_hybrid import records as r


def test_guard_against_reused_input_history(tmp_path):
    x = np.ones((1, 32, 2))
    pin = r.save(tmp_path / "train/p.npz", x=x, y=x[..., 0], groups=np.array([0]))
    spec = {
        "training": pin,
        "description": "secret label",
        "dt": 1.0,
        "answers": "sealed",
        "command": "unused",
        "cut": 0,
    }
    books = {"cases": {"p": spec}}
    label = calibrate.group(x)
    assert study.scopes({"p": label}, books, tmp_path, True) == {"p": label}
    with pytest.raises(ValueError, match="reused"):
        study.scopes({"z": label}, books, tmp_path, False)
    with pytest.raises(ValueError, match="Misaligned"):
        study.scopes({"p": "wrong"}, books, tmp_path, True)
    assert study.scopes({"k": "elsewhere"}, books, tmp_path, False) == {
        "p": calibrate.FULL
    }


def test_issue_without_target():
    pick = {
        "terms": [],
        "gains": [-0.5],
        "origins": [],
        "branch": 0,
        "fit": 1.0,
        "selection": 1.0,
    }
    row = {
        "models": {"abc": {"pick": pick, "refit": [2.4]}},
        "variance": 0.01,
        "constant": 1.2,
        "scale": [1.0, 1.0],
    }
    request = r.Request(np.ones((1, 50, 2)), 30)
    out, problems = issue.predict(row, request)
    assert not problems and out["pabc"].shape == (1, 20)
    np.testing.assert_allclose(out["pabc"], 2.4)
