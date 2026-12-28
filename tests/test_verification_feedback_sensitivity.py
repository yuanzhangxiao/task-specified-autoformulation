"""Train-only perturbations preserve the vector and never accredit invalid curves."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.graph_release.release import read_json
from scripts.independent_verifier import training
from scripts.verification_feedback import sensitivity as s
from tests.test_verification_feedback_revise import setup


def test_equal_event_weight_despite_different_lengths():
    t = SimpleNamespace(
        data=SimpleNamespace(
            reference=np.ones((1, 5)),
            mesh=SimpleNamespace(
                weight=np.array([2.0]), batch=SimpleNamespace(sizes=np.array([2, 3]))
            ),
        )
    )
    a = t.data.reference
    row = s.standardized(t, a, np.array([[0, 0, 1, 1, 1]]))
    assert row["rms_change"] == pytest.approx(np.sqrt(2))
    assert row["rms_by_event"] == [2, 0]
    with pytest.raises(ValueError):
        s.standardized(t, a, a[:, :2])


def test_intervention_preserves_original_record(tmp_path):
    packet, request, _ = setup(tmp_path)
    trial = read_json(request)["trials"]["alpha"]
    old = deepcopy(trial)
    t = training.receive(packet)
    checks = s.probe(t, trial)
    assert trial == old and len(checks) == len(trial["option"]["model"]["flows"])
    assert any(x.get("rms_change", 0) > 0.01 for x in checks)
    trial["result"]["loss"] = 2
    with pytest.raises(ValueError):
        s.probe(t, trial)
