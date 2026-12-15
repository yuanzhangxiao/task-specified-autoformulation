"""A terminal structure probe must survive an optimistic conditional refit."""

import json

import numpy as np
import pytest

from autoformalism.research.revision_search import MARGIN_SD
from autoformalism.research.staged_fit_search import Search
from autoformalism.research.terminal_diagnostic import diagnose

PARAMS = {"a": 0.5, "k": -1.0, "v": 1.0}


def _engine(*observations, equation="a + abs(k) * y + b", domain="nonnegative"):
    spec = {
        "formula": {
            "parameters": PARAMS.copy(),
            "equations": {"y": "v * u", "d": equation},
            "initializers": {},
        },
        "graph": {
            "sources": {"y": ["u"], "d": ["y", "b"]},
            "variable_types": {"y": "differential", "d": "algebraic"},
            "initializers": {"y": {"mode": "observed_initial", "channel": "y"}},
        },
        "evidence": {"offsets": {"d": "b"}},
    }
    rows = []
    for i, obs in enumerate(observations):
        time = list(range(len(obs)))
        rows.append(
            {
                "trajectory_id": f"train_{i}",
                "time": time,
                "inputs": {"u": [1] * len(obs)},
                "auxiliaries": {"b": [1] * len(obs)},
                "covariates": {},
                "targets": {"y": time, "d": obs},
            }
        )
    return Search(
        {"target_domains": {"y": "nonnegative", "d": domain}},
        spec,
        rows,
        {"fixed": {"v": 1.0}, "unused_inputs": []},
        100,
    )


def test_initial_floor_free_relaxation_and_guarded_refit():
    e = _engine([1, 3, 5])
    sd = e.scales["d"]
    before = e.start.copy()
    r = diagnose(e, "d", PARAMS, [], [1], reference=0.001)
    assert r["action"] == "refit"
    assert r["current_nmse"] == pytest.approx((0.5**2 + 1.5**2) / (2 * sd**2))
    assert r["unrestricted_nmse"] < 1e-20
    # The factual floor includes the initial sample even though it gets no loss.
    assert r["guarded_parameters"] == pytest.approx(
        {"a": MARGIN_SD * sd, "k": 2 - 0.6 * MARGIN_SD * sd, "v": 1.0}
    )
    assert r["guarded_nmse"] == pytest.approx(r["floor_nmse"])
    np.testing.assert_array_equal(e.start, before)
    assert PARAMS["k"] == -1.0
    json.dumps(r, allow_nan=False)


def test_extra_rows_impose_only_nonnegativity_and_never_supply_labels():
    e = _engine([1, 3, 5])
    reverse = e.rows[0].model_copy(update={"inputs": {"u": [-0.4] * 3}})
    r = diagnose(e, "d", PARAMS, [reverse], [1], reference=0.001)
    assert r["action"] == "review_constraints"
    p = r["guarded_parameters"]
    assert 1 + p["a"] - 0.8 * p["k"] == pytest.approx(MARGIN_SD * e.scales["d"])
    assert r["unrestricted_nmse"] < 1e-20
    assert len(r["events"]) == 1
    other = reverse.model_copy(update={"targets": reverse.targets | {"d": [99] * 3}})
    assert diagnose(e, "d", PARAMS, [other], [1], reference=0.001) == r


def test_unequal_lengths_equal_event_weights_and_binding_cap():
    e = _engine([1, 3, 5], [1, 2, 3, 4])
    sd = e.scales["d"]
    caps = np.array([0.05, 20]) / sd**2
    r = diagnose(e, "d", PARAMS, [], caps, reference=1e-4)
    assert r["action"] == "probe_structure"
    design = np.column_stack([np.ones(5), [1, 2, 1, 2, 3]])
    y = np.array([2, 4, 1, 2, 3])
    weights = np.sqrt([1 / 2, 1 / 2, 1 / 3, 1 / 3, 1 / 3])
    free = np.linalg.lstsq(design * weights[:, None], y * weights, rcond=None)[0]
    expected = np.sum(((design @ free - y) * weights / sd) ** 2) / 2
    assert r["numerical_lower_bound"] == pytest.approx(expected)
    assert r["unrestricted_nmse"] == pytest.approx(expected)
    p = r["guarded_parameters"]
    errors = ((design @ [p["a"], p["k"]] - y) / sd) ** 2
    assert r["events"][0]["guarded_nmse"] == pytest.approx(caps[0])
    assert r["events"][1]["guarded_nmse"] == pytest.approx(errors[2:].mean())
    assert r["guarded_nmse"] == pytest.approx(
        (errors[:2].mean() + errors[2:].mean()) / 2
    )
    assert r["guarded_nmse"] > r["floor_nmse"]


def test_infeasible_cap_does_not_establish_structural_failure():
    e = _engine([1, 4, 2])
    r = diagnose(e, "d", PARAMS, [], [0.01], reference=0.1)
    assert r["unrestricted_nmse"] < 1e-20
    assert r["action"] == "unresolved"
    assert r["guarded_parameters"] is None
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize("equation", ["a + k**2 * y + b", "a + k * v * y + b"])
def test_non_affine_or_shared_parameter_is_unsupported(equation):
    e = _engine([1, 3, 5], equation=equation)
    assert diagnose(e, "d", PARAMS, [], [1], reference=0)["action"] == "unsupported"


def test_rank_failure_and_invalid_inputs_never_trigger_a_probe():
    e = _engine([1, 3, 5], equation="(a + k) * y + b")
    r = diagnose(e, "d", PARAMS, [], [1], reference=0)
    assert r["action"] == "unresolved"
    assert r["unrestricted_nmse"] is None
    assert "rank" in r["unresolved"]
    with pytest.raises(ValueError, match="training schedules"):
        other = e.rows[0].model_copy(update={"trajectory_id": "validation_0"})
        diagnose(e, "d", PARAMS, [other], [1], reference=0)
    for caps in ([], [np.nan], [-0.01], [True], [1, 1]):
        with pytest.raises(ValueError, match="budget"):
            diagnose(e, "d", PARAMS, [], caps, reference=0)
    for p in ({"a": 1}, PARAMS | {"v": 0}, PARAMS | {"k": np.nan}):
        with pytest.raises(ValueError, match="parameters"):
            diagnose(e, "d", p, [], [1], reference=0)
