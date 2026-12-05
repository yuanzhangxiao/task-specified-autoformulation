"""Protected sampled ranges, original forecast replay and fixed-rate bounds."""

import numpy as np
import pytest

from autoformalism.research import witness_range_fit as fit
from tests.test_witness_endpoint_fit import _observed_panel
from tests.test_witness_memory_product import pulse_case


def test_range_inheritance_excludes_quiet_failed_and_missing_events():
    m, rows, term = pulse_case()
    rows[0]["targets"]["y"][:] = 2.0
    p = fit.ep.product.prepare(m, rows, [], [], driver="v")
    panel = _observed_panel(p)
    panel["events"]["train_1"]["features"]["excursion"] = False
    panel["events"]["train_3"] = {"error": "parent unavailable"}
    req = fit.range_constraints(p, panel)
    assert [r["event"] for r in req] == ["train_2"]
    # An underprediction passes the upper half and fails the original range check.
    event = p.events["train_2"]
    flat = np.full_like(event.target, event.target[0])
    assert fit.audit_ranges(req, {"train_2": flat})["passed"]
    assert not fit.ep.measure_shape(event.time, event.target, flat, p.scale)[
        "features"
    ]["excursion"]
    for bad in (
        req + req,
        [req[0] | {"tolerance": 5}],
        [req[0] | {"event": "val_000"}],
    ):
        with pytest.raises(ValueError, match="excursion"):
            fit.fit_cell(p, -0.8, 0.8, term, ranges=bad)
    panel["events"]["train_0"]["features"]["excursion"] = True
    with pytest.raises(ValueError, match="applicability"):
        fit.range_constraints(p, panel)
    del panel["events"]["train_0"]
    with pytest.raises(ValueError, match="complete parent"):
        fit.range_constraints(p, panel)


def test_envelope_matches_pairwise_width_with_different_levels_on_each_event():
    a = np.eye(2)
    design = {"train_0": a, "train_1": np.array([[0.0, 1.0], [1.0, 0.0]])}
    offset = {"train_0": np.array([-7.0, -8.0]), "train_1": np.array([101.5, 101.0])}
    ranges = [{"event": k, "observed_range": 2.0, "tolerance": 0.5} for k in design]
    obj, mat, rhs = fit._extend(
        a, np.zeros((0, 2)), np.zeros(0), design, offset, ranges
    )
    assert obj.shape == (2, 4) and not obj[:, 2:].any()
    for x in ([-1, 5], [-1, 1], [11, 10], [-3, -4]):
        curves = {k: v @ x + offset[k] for k, v in design.items()}
        aux = [min(curves[k]) - offset[k][0] for k in design]
        assert (mat @ np.r_[x, aux] >= rhs).all() == fit.audit_ranges(ranges, curves)[
            "passed"
        ]


@pytest.mark.parametrize("full_envelope", [False, True])
def test_active_upper_range_repairs_old_optimum(full_envelope, monkeypatch):
    m, rows, term = pulse_case()
    m["terms"].append({"kind": "constant", "channels": [], "coefficient": 0.0})
    for row in rows[1:]:
        row["supplied"] = rows[0]["supplied"]
    y = rows[0]["targets"]["y"]
    rows[1]["targets"]["y"] = y[0] + 0.4 * (y - y[0])
    p = fit.ep.product.prepare(m, rows, [], [], driver="v")
    req = [
        r
        for r in fit.range_constraints(p, _observed_panel(p))
        if r["event"] == "train_1"
    ]
    old = fit.fit_cell(p, -0.8, 0.8, term)
    assert old["range_fit_source"] == "endpoint_only"
    assert not fit.audit_ranges(req, fit._forecasts(p, old["model"]))["passed"]
    if full_envelope:
        monkeypatch.setattr(fit, "_range_cuts", lambda *_: ())
    result = fit.fit_cell(p, -0.8, 0.8, term, ranges=req)
    assert result["range_audit"]["passed"]
    assert result["range_fit_source"] == "range_constrained_solve"
    assert result["train_nmse"] > old["train_nmse"]
    if full_envelope:
        assert result["certificate"]["constraint_form"] == "auxiliary_lower_levels"
    if not full_envelope:
        # A pinned decay and removal of the offset can preclude even this range.
        m["terms"].pop()
        restricted = fit.ep.product.prepare(m, rows, [], [], driver="v")
        assert (
            fit.fit_cell(restricted, -0.8, 0.8, term, ranges=req)["status"]
            == "conditional_lp_infeasible"
        )


def test_cached_feasible_optimum_and_tighter_conservative_certificate(monkeypatch):
    m, rows, term = pulse_case()
    p = fit.ep.product.prepare(m, rows, [], [], driver="v")
    panel = _observed_panel(p)
    ranges, endpoints = (
        fit.range_constraints(p, panel),
        fit.ep.endpoint_constraints(p, panel),
    )
    ws = dict(zip((r["id"] for r in rows), ("1", "-1", "-1", "1"), strict=True))
    curve = sum(int(ws[r["id"]]) * r["targets"]["y"] for r in rows)
    bounds = [
        {
            "weights": ws,
            "index": int(i),
            "sign": s,
            "minimum_change": 0.99 * float(s * curve[i]),
        }
        for i, s in ((np.argmin(curve), -1), (np.argmax(curve), 1))
    ]
    old = fit.ep.fit_cell(
        p, -0.8, 0.8, term, endpoints=endpoints, contrast_bounds=bounds
    )

    def no_fit(*_):
        pytest.fail("A feasible optimum should reuse the certified fit")

    monkeypatch.setattr(fit, "_fit", no_fit)
    result = fit.fit_cell(
        p,
        -0.8,
        0.8,
        term,
        endpoints=endpoints,
        ranges=ranges,
        contrast_bounds=bounds,
        incumbent=old,
    )
    assert result["model"] == old["model"]
    assert result["range_fit_source"] == "replayed_endpoint_optimum"
    assert result["range_audit"]["passed"]
    with pytest.raises(ValueError, match="fixed-rate"):
        fit.fit_cell(
            p,
            -0.8,
            0.7,
            term,
            endpoints=endpoints,
            ranges=ranges,
            contrast_bounds=bounds,
            incumbent=old,
        )
    with pytest.raises(ValueError, match="replay"):
        fit.fit_cell(
            p,
            -0.8,
            0.8,
            term,
            endpoints=endpoints,
            ranges=ranges,
            contrast_bounds=bounds,
            incumbent=old | {"train_nmse": 100.0},
        )
    looser, tighter = (
        fit.fraction_certificate(p, term, (-0.8, 0.8), endpoints, rs, bounds)
        for rs in ([], ranges)
    )
    assert 1 <= tighter["upper_fraction"] < looser["upper_fraction"]
    assert any("/excursion/" in v["row"] for v in tighter["multipliers"])
    unsupported = fit.fraction_certificate(
        p,
        term,
        (-0.8, 0.8),
        endpoints,
        ranges,
        [bounds[1] | {"weights": {"train_3": "1"}, "minimum_change": 0.1}],
    )
    assert (
        unsupported["status"] == "unresolved" and unsupported["upper_fraction"] is None
    )
