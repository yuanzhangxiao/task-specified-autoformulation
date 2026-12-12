"""From public roles and intervals to a shortlist of conservative equations."""

import json

import numpy as np
import pytest

from autoformalism.research.discovery_transfers import _mean, generate
from autoformalism.research.trajectory_basin_balance import check_transfer_balance
from autoformalism.research.trajectory_function_fitting import _Rollout, _rows

TASK = """
Internal volumetric transfer from alpha to beta and a separate outlet.
Threshold stores have areas `area_alpha` and `area_beta`, and thresholds
`threshold_alpha` and `threshold_beta`. Supplies `supply_alpha` and
`supply_beta` are linearly interpolated. We predict `level_beta` and
measure `initial_alpha` once per event.
"""


def _events(p=1.33, q=1.83):
    """Vary the levels independently in synthetic steady observations."""
    events = []
    for i, (x, y) in enumerate(
        [(0.1, 0.6), (0.3, 1.2), (0.1, 1.8), (0.7, 1.1), (1.2, 1.5), (1.7, 1.8)]
    ):
        inside = 2 * max(x - 0.4, 0) ** p
        outside = 5 * (y - 0.2) ** q
        events.append(
            {
                "trajectory_id": f"train_{i:03d}",
                "time": [0.0, 1.5, 3.5, 4.0],
                "inputs": {
                    "supply_alpha": [inside] * 4,
                    "supply_beta": [outside - inside] * 4,
                },
                "targets": {"level_beta": [y] * 4},
                "auxiliaries": {},
                "covariates": {
                    "area_alpha": 25.0,
                    "area_beta": 70.0,
                    "threshold_alpha": 0.4,
                    "threshold_beta": 0.2,
                    "initial_alpha": x,
                },
            }
        )
    return events


@pytest.mark.parametrize("powers", [(1.33, 1.83), (1.75, 1.25)])
def test_ranks_from_observed_intervals_and_compiles_free_rollouts(powers):
    events = _events(*powers)
    candidates = generate(TASK, events, 12)
    assert len({c["family"] for c in candidates}) == 12
    assert generate(TASK, events, 2) == candidates[:2]
    json.dumps(candidates, allow_nan=False)
    scores = [c["evidence"]["balance_rate_rmse"] for c in candidates]
    assert scores == sorted(scores) and scores[0] < 1e-4
    best = candidates[0]
    assert best["evidence"]["power_starts"] == pytest.approx(powers, abs=1e-4)
    assert best["evidence"]["isolated_intervals"] == 9
    assert best["graph"]["initializers"]["level_alpha"]["channel"] == "initial_alpha"
    rollout = _Rollout(best["graph"], best["formula"], ["level_beta"], 2)
    vector = [best["formula"]["parameters"][k] for k in rollout.parameters]
    result = rollout.run([rollout.record(e) for e in _rows(events, "train")], vector)
    for (ys, _), row in zip(result, events, strict=True):
        assert ys[0] == pytest.approx(row["targets"]["level_beta"], abs=1e-5)


def test_conservation_proof_with_registered_role_names():
    prompt = TASK.replace(
        "from alpha to beta", "where what leaves upstream enters downstream"
    )

    def renamed(text):
        return (
            text.replace("level_", "h_")
            .replace("alpha", "up")
            .replace("beta", "down")
            .replace("threshold_", "crest_")
            .replace("supply_", "inflow_")
        )

    rows = json.loads(renamed(json.dumps(_events())))
    case = {"provenance": {"case": "phase_c_detention_coupled_noise0_v1"}}
    candidates = generate(renamed(prompt), rows, 36)
    assert len(candidates) > 1
    for c in candidates:
        proof = check_transfer_balance(case, c["graph"], c["formula"])
        assert proof["status"] == "pass"


def test_no_inferred_link_from_channel_names_alone_or_ambiguous_survey():
    assert not generate(TASK.replace("from alpha to beta", ""), _events(), 1)
    assert not generate(TASK + " What leaves beta enters alpha.", _events(), 1)
    assert not generate(TASK + " No internal transfer.", _events(), 1)
    rows = _events()
    for row in rows:
        row["covariates"]["crest_alpha"] = 0.5
    assert not generate(TASK + " Or use `crest_alpha`.", rows, 1)


def test_missing_evidence_and_invalid_data():
    assert not generate(TASK, _events()[:3], 1)  # no transfer
    assert not generate(TASK, _events()[3:], 1)  # no isolated intervals
    assert not generate(TASK, _events()[:1] + _events()[3:], 1)  # only one level
    rows = _events()
    rows[0]["trajectory_id"] = "val_000"
    with pytest.raises(ValueError, match="train"):
        generate(TASK, rows, 2)
    with pytest.raises(ValueError, match="positive"):
        generate(TASK, _events(), 0)
    rows = _events()
    rows[0]["inputs"]["supply_alpha"][0] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        generate(TASK, rows, 1)


def test_mean_on_crossings_and_constant_excess():
    a = np.array([1.0, -2, 0, -1, 2])
    b = np.array([-2.0, 1, 0, -1, 2])
    assert _mean(a, b, 2) == pytest.approx([1 / 9, 1 / 9, 0, 0, 4])
