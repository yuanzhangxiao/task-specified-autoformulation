"""Checks for fixed-rate projections, certified limits and safe checkpointing."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import lsim

from autoformalism.research import insulin_rate_profile as rates
from autoformalism.research import insulin_rate_recovery as campaign
from autoformalism.research.insulin_rate_exclusion import certify, cover
from scripts.run_insulin_rate_recovery import run


@pytest.mark.parametrize(
    "k,ell", [(0.011, 0.043), (0.17, 0.03), (0.03, 0.03), (0.03, 0.0300000000001)]
)
def test_continuous_projection_matches_direct_simulation(k, ell):
    t = np.arange(101, dtype=float)
    u = np.maximum(0.0, 1.0 - np.abs(t - 4) / 4)
    one, two, initial = rates.response(k, ell, u[None, :])
    out = lsim(
        (
            np.array([[-k, 1.0], [0.0, -ell]]),
            np.array([[2.0], [3.0]]),
            np.eye(2),
            np.zeros((2, 1)),
        ),
        u,
        t,
        X0=[0.0, 4.0],
    )[1]
    assert np.max(abs(out[:, 0] - (2 * one[0] + 3 * two[0] + 4 * initial))) < 1e-10


def _study():
    inputs = np.zeros((32, 301))
    inputs[:11, 1:10] = np.arange(11)[:, None] * np.arange(1, 10)
    inputs[15] = inputs[3]
    inputs[31, 30:45] = 0.35
    obs = np.full((16, 301), rates.BASE)
    study = rates.Profile(
        obs, inputs, 20.0, 0.1, {"pr": np.log(0.03), "pr0": np.log(0.02)}
    )
    offset, design = study.design(*study.rates)
    gains = [1.0, -1.0, 0.4, 0.2, 2.0, 0.1]
    study.insulin = offset + design @ gains
    study.anchor.update(zip(rates.GAINS, gains, strict=True))
    return study


def test_profile_recovers_a_realizable_signal():
    study = _study()
    fit = study.solve(*study.rates)
    assert fit["dose"]["wave"] < 1e-12
    assert fit["pooled"]["insulin_nmse"] < 1e-20
    assert campaign.seed(study, study.rates) == pytest.approx(study.anchor)
    with pytest.raises(ValueError, match="Unknown profile"):
        study.optimize(study.rates, "unknown")
    with pytest.raises(ValueError, match="Positive rates"):
        study.design(0, 0.1)


def test_limits_require_full_coverage_and_positive_evidence():
    true = SimpleNamespace(excludes=lambda *args: True)
    false = SimpleNamespace(excludes=lambda *args: False)
    assert cover(true, false)["excluded"]
    # The dose proof cannot be used outside its restricted pole interval.
    assert not cover(false, true, depth=4)["excluded"]
    assert not cover(false, false, budget=1)["excluded"]
    assert not cover(false, false, depth=0)["excluded"]
    study = _study()
    ref = {"events": {"train_003": {"I": 1.0}}, "per_target": {"I": 1.0}, "nmse": 1.0}
    with pytest.raises(ValueError, match="relax both"):
        certify(study, ref, tail_limit=0.1)


def test_fixed_study_rejects_other_graphs_and_bad_receipts(tmp_path):
    with pytest.raises(ValueError, match="frozen graph"):
        rates.Profile.from_training(SimpleNamespace(graph={}), {})
    with pytest.raises(ValueError, match="mandatory contrast"):
        rates.mandatory({"contrasts": {"pairs": []}})
    with pytest.raises(ValueError, match="separate destination"):
        run(tmp_path, tmp_path, tmp_path / "child")


def test_timeout_with_no_candidate_does_not_suggest_success():
    failure = {
        "calls": 10,
        "parameters": None,
        "terminal": None,
        "terminal_matches": False,
        "success": False,
        "stop": "budget",
    }
    trial = campaign._record(None, None, 0, {}, [failure], None)
    assert trial["violations"] == ["no_feasible_checkpoint"] and not trial["eligible"]
