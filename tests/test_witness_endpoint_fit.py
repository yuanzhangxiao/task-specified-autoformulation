"""Check endpoint inequalities against the existing trajectory-shape verification."""

from itertools import product

import numpy as np
import pytest

from autoformalism.research import witness_endpoint_fit as fit
from tests.test_quiet_memory_fit import generated_case
from tests.test_witness_memory_product import pulse_case


def _observed_panel(problem):
    return {
        "events": {
            k: fit.measure_shape(e.time, e.target, e.target, problem.scale)
            for k, e in problem.events.items()
        }
    }


def test_check_inheritance_and_validity_on_quiet_and_uncovered_events():
    m, rows, _ = pulse_case()
    rows[0]["targets"]["y"][:] = 1
    r = rows[2]
    r["time"] = [0.0, 1.0, 10.0]
    r["supplied"] = {k: x[[0, 1, -1]] for k, x in r["supplied"].items()}
    r["targets"]["y"] = [2.0, 5.0, 0.1]
    p = fit.product.prepare(m, rows, [], [], driver="v")
    panel = _observed_panel(p)
    panel["events"]["train_1"]["features"]["terminal_level"] = False
    panel["events"]["train_3"] = {"error": "unavailable parent"}
    retained = fit.endpoint_constraints(p, panel)
    assert [(r["event"], r["feature"]) for r in retained] == [
        ("train_0", "terminal_level"),
        ("train_1", "late_change"),
        ("train_2", "terminal_level"),
    ]
    with pytest.raises(ValueError, match="applicability"):
        panel["events"]["train_0"]["features"]["late_change"] = False
        fit.endpoint_constraints(p, panel)
    with pytest.raises(ValueError, match="fitting events"):
        fit.endpoint_constraints(p, {"events": {"val_001": {}}})
    for bad in (
        [*retained, retained[-1]],
        [retained[0] | {"tolerance": 100.0}],
        [retained[1] | {"tail_start": 0.0}],
    ):
        with pytest.raises(ValueError, match="observation"):
            fit.fit_cell(p, -0.8, 0.8, ["u", "v"], endpoints=bad)


def test_matrix_rows_use_the_same_interpolated_late_change_as_shape_measurement():
    m, rows, _ = pulse_case()
    r = rows[0]
    r["time"] = [1.0, 3.0, 5.0, 8.0, 11.0, 12.0]
    r["supplied"] = {k: np.ones(6) for k in r["supplied"]}
    r["targets"]["y"] = [5.0, 3.0, 5.0, 8.0, 8.0, 7.0]
    p = fit.product.prepare(m, rows, [], [], driver="u")
    req = list(fit._observed(p, r["id"]).values())
    key = r["id"]
    # The 20% tail starts at 9.8, between 8 and 11.
    assert req[1]["tail_start"] == pytest.approx(9.8)
    design = {key: np.array([[0, 0], [3, 2], [0, 2], [1, 2], [0, -1], [1, 0.5]], float)}
    offset = {key: np.array(r["targets"]["y"])}
    A, b = fit._endpoint_rows(p, req, design, offset)
    for x in product([-1.0, -0.1, 0.0, 0.1, 1.0, 5.0], repeat=2):
        predicted = {key: offset[key] + design[key] @ x}
        assert (np.asarray(A) @ x >= b).all() == fit.audit_endpoints(p, req, predicted)[
            "passed"
        ]


@pytest.mark.parametrize("feature", fit.FEATURES)
def test_active_constraint_repairs_old_optimum_and_increases_its_loss(feature):
    m, rows, term = pulse_case()
    rows[-1]["targets"]["y"][-1] += 1.0
    p = fit.product.prepare(m, rows, [], [], driver="v")
    req = [fit._observed(p, "train_3")[feature]]
    old = fit.fit_cell(p, -0.8, 0.8, term)
    old_curves = {
        r["id"]: fit.product.forecast(
            old["model"], r["time"], r["targets"]["y"][0], r["supplied"]
        )
        for r in rows
    }
    assert old["endpoint_audit"]["passed"] and not old["endpoint_audit"]["applicable"]
    assert not fit.audit_endpoints(p, req, old_curves)["passed"]
    constrained = fit.fit_cell(p, -0.8, 0.8, term, endpoints=req)
    assert constrained["endpoint_audit"]["passed"]
    assert constrained["train_nmse"] > old["train_nmse"]


def test_parent_features_with_exact_contrasts_turns_quiet_and_separated_fallback(
    monkeypatch,
):
    args, quiet = generated_case()
    m, ev, turns = args[:3]
    rows = [
        {
            "id": k,
            "time": e.time,
            "targets": {"y": e.target},
            "supplied": {"u": e.signals[:, 0]},
        }
        for k, e in ev.items()
    ]
    p = fit.product.prepare(m, rows, turns, quiet, driver="u")
    req = fit.endpoint_constraints(p, _observed_panel(p))
    bounds = [
        {
            "weights": {"train_1": "1", "train_2": "-1"},
            "index": 4,
            "sign": 1,
            "minimum_change": 0.8
            * float(ev["train_1"].target[4] - ev["train_2"].target[4]),
        }
    ]
    phase = fit.product.profile._phase_one
    for separated in (False, True):
        if separated:

            def skip_extended(matrix, limits, objective):
                return 4 if objective.shape[1] > 4 else phase(matrix, limits, objective)

            monkeypatch.setattr(fit.product.profile, "_phase_one", skip_extended)
        res = fit.fit_cell(
            p, -0.8, 0.5, ["u", "u"], endpoints=req, contrast_bounds=bounds
        )
        for name in ("audit", "quiet_audit", "endpoint_audit", "contrast_audit"):
            assert res[name]["passed"]
        assert res["train_nmse"] < 1e-10
        if separated:
            assert res["certificate"]["constraint_form"] == "separated_sample_pairs"


def test_identically_driven_events_with_incompatible_endpoints_have_no_model():
    m, rows, term = pulse_case()
    rows[1]["supplied"] = rows[0]["supplied"]
    rows[1]["targets"]["y"][-1] = rows[0]["targets"]["y"][-1] + 100.0
    p = fit.product.prepare(m, rows, [], [], driver="v")
    req = [
        c
        for c in fit.endpoint_constraints(p, _observed_panel(p))
        if c["feature"] == "terminal_level" and c["event"] in {"train_0", "train_1"}
    ]
    result = fit.fit_cell(p, -0.8, 0.8, term, endpoints=req)
    assert result["status"] == "conditional_lp_infeasible" and "model" not in result
