"""The continuation test adds no terms, privileges or target information."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.boundary_portfolio import (
    continuation as k,
)
from scripts.boundary_portfolio import (
    continue_panel as m,
)
from scripts.boundary_portfolio import (
    continue_release as release,
)
from scripts.discovery_llm import protocol as p
from scripts.joint_admission import fit


def test_no_changes_outside_invitation(tmp_path):
    method = m.version()
    assert len(p.digest(method)) == 64 and release.BATCHES == ("followup",)
    assert set(m.labels([0])) == {"prior.s0", "resume.s0", "coupled.s0"}
    with pytest.raises(ValueError, match="separate"):
        m.run(tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, "x")
    with pytest.raises(ValueError, match="Unverified"):
        release.authorized(tmp_path, tmp_path, "x")
    with pytest.raises(ValueError, match="Unmatched"):
        m._expect(False)


def test_only_finer_mesh_or_winner_reversal_cannot_promote():
    pt = {
        "model": {},
        "addition": None,
        "result": {
            "theta": [1.0],
            "per_target": [1.0],
            "per_event": [1.0],
            "loss": 1.0,
        },
        "admissible": True,
        "rejected": [],
        "review": {"checks": []},
        "response": {"whole": {"mean_sq_error": 1.0}},
        "shape": {
            "design": [],
            "mse": 1.0,
            "rows": [
                {
                    "informative": True,
                    "captured": True,
                    "signed_at_peak": True,
                    "own_direction": True,
                }
            ],
        },
    }
    s = {"selected": pt, "supported": False}
    ref = fit.Reference(1.0, (1.0,), 1.0, 1.0)
    q = deepcopy(pt)
    q["shape"]["rows"][0]["own_direction"] = False
    q["shape"]["mse"] = 0.7
    score, why = k.filter_point(SimpleNamespace(), s, None, ref, q)
    assert score["merit"] < 1.5 and why == ["winner_sign_0"]
    q["result"]["factor"] = 2
    assert k.filter_point(None, s, None, ref, q) == (None, ["other_precision"])
    with pytest.raises(ValueError, match="structural"):
        k.filter_point(None, s, None, ref, q | {"addition": 1})
