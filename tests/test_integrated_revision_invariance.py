"""Metamorphic evidence checks. Deliberately change units, spelling and order."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.independent_verifier.training import Training
from scripts.information_revision.evidence import Evidence
from scripts.information_revision.ports import opportunities
from scripts.robust_transfer import models
from tests.test_protected_functions_roles import _brief
from tests.test_protected_functions_routes import matched_problem


def relabel(problem):
    def convert(array, scale):
        return (np.asarray(array) * scale).tolist()

    brief = _brief(("late", "alpha", "first"))
    rows = [
        {
            "trajectory_id": f"train_{500 - i}",
            "time": convert(r["time"], 32),
            "inputs": {"late": convert(r["inputs"]["drive"], 8)},
            "auxiliaries": {"first": convert(r["auxiliaries"]["load"], 0.25)},
            "targets": {"alpha": convert(r["targets"]["position"], 16)},
            "covariates": {},
        }
        for i, r in enumerate(reversed(problem.data.rows))
    ]
    return replace(problem, data=Training.prepare(brief, rows))


def test_observable_history_and_every_legal_position_are_equivariant():
    p, _, parent = matched_problem()
    a, b = (Evidence(problem.data) for problem in (p, relabel(p)))
    for k in ("decision", "inactive_only", "active_ancestors"):
        assert a.bound(parent)[k] == b.bound(parent)[k]
    assert a.groups == b.groups
    assert a.bound(parent)["declared"]["floor"] == pytest.approx(
        b.bound(parent)["declared"]["floor"]
    )
    model = models.restore(p.data.brief, parent["model"])
    assert opportunities(a, model) == opportunities(b, model)
