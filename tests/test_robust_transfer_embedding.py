"""Equality of predictions and qualification of an active graph are separate."""

from dataclasses import replace

import pytest

from scripts.robust_transfer import embedding, models, solver, surgery
from tests.test_function_revision_field import term
from tests.test_robust_transfer_models import one
from tests.test_robust_transfer_surgery import pair


def _checked(problem, base, small):
    t = problem.data
    full, shared, positions = embedding.lift(problem, base, small)
    assert [full.theta[i] for i in shared] == small.theta
    f = models.build(t.brief, small.model, small.addition)
    result = solver.simulate(
        t, f, models.allowed(t, f, small.theta, small.addition is not None)
    )
    assert not result["issues"]
    report = embedding.compare(t, full, small, positions, result)
    assert report["status"] == "equal"
    assert max(report["state_errors"]) <= 1e-14
    with pytest.raises(ValueError, match="Changed compact"):
        embedding.compare(
            t, full, small, positions, result | {"loss": result["loss"] + 1}
        )
    return full, report


def test_loss_of_active_latent_is_separate_from_reproducing_each_sample():
    p = one()
    base = pair()
    child = surgery.retarget(p, base, latent="z1")
    child = replace(child, theta=[v * 0.91 for v in child.theta])
    full, report = _checked(p, base, child)
    assert full.theta[2:4] == [0.0, 0.0] and full.theta[8] == base.theta[8]
    assert "contribution of z1" in report["issues"]


def test_zero_process_reproduces_fit_and_no_inert_state_is_needed():
    p = one()
    base = pair()
    child = surgery.retarget(p, base, drop=3)
    full, report = _checked(p, base, child)
    assert full.theta[3] == 0 and base.theta[3] > 0
    assert not report["issues"]
    with pytest.raises(ValueError, match="one deletion"):
        embedding.lift(p, base, base)
    with pytest.raises(ValueError, match="round trip"):
        embedding.lift(p, base, replace(child, model=base.model))


def test_hidden_argument_coefficient_and_axes_survive_state_reindexing():
    p = one()
    operation = term()
    operation["axes"][1]["name"] = "z2"
    base = replace(pair(), addition=operation, theta=[*pair().theta, 0.02])
    small = surgery.retarget(p, base, latent="z1")
    small = replace(small, theta=[*small.theta[:-1], 0.12])
    full, _, _ = embedding.lift(p, base, small)
    assert small.addition["axes"][1]["name"] == "z1"
    assert full.addition["axes"][1]["name"] == "z2" and full.theta[-1] == 0.12
    with pytest.raises(ValueError, match="transport"):
        embedding.lift(p, base, replace(small, theta=small.theta[:-1]))
