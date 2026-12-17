"""Checks for paired-response area and active constraint derivatives."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import indirect_refit, response_area
from tests.test_indirect_refit import _study


def _make(delta=(0, 1, 3, -1), ratio=1, change=None):
    c, s, train, timing = _study()
    time = np.arange(31, dtype=float)
    time[9:12] = [8.5, 9.5, 11.5]
    for row, curve in zip(train, timing["curves"], strict=True):
        row["time"] = time.tolist()
        row["targets"]["flow"] = [10.0] * len(time)
        row["targets"]["stock"] = [5.0] * len(time)
        curve["predicted"]["flow"] = [10.0] * len(time)
    for j, value in enumerate(delta, 8):
        train[1]["targets"]["flow"][j] += value
        timing["curves"][1]["predicted"]["flow"][j] += value * ratio
    train[1]["targets"]["stock"][11] = 3
    if change:
        change(train[1])
    engine = indirect_refit._engine(c, s, train, 4)
    return response_area.prepare(engine, timing, "stock")


@pytest.mark.parametrize("sign", [1, -1])
def test_signed_area_uses_actual_spacing_and_observed_endpoint(sign):
    y = sign * np.array([0, 1, 3, -1, 1000])
    area, info = _make(y, 0.98)
    assert (info["start_time"], info["end_time"]) == (8, 11.5)
    assert info["observed"]["signed"] == pytest.approx(4.25 * sign)
    assert info["reference"]["relative_error"] == pytest.approx(0.02)
    whole = np.zeros(31)
    whole[8:13] = y
    assert area.measure(whole)["preserved"]
    stats = area.measure(whole * 1.1)
    assert stats["within_ceiling"] and not stats["preserved"]
    assert not area.measure(-whole)["within_ceiling"]
    assert stats["positive"] + stats["negative"] == pytest.approx(stats["signed"])
    with pytest.raises(ValueError, match="samples"):
        area.measure(whole[:10])


def test_decline_cancellation_inaccurate_reference_or_censored_peak():
    assert _make([0, 2, -1, 0])[1]["status"] == "weak_or_cancelling"
    assert _make(ratio=1.3)[1]["status"] == "upstream_already_inaccurate"
    for j, v in [(12, 3), (9, 2), (30, 2)]:

        def change(row, j=j, v=v):
            row["targets"]["stock"][j] = v

        assert _make(change=change)[1]["status"] == "unresolved_extremum"


def test_changed_onset_or_auxiliary_rejected():
    c, s, train, timing = _study()
    for key in ("start", "aux"):
        rows, trial = deepcopy((train, timing))
        if key == "start":
            trial["conflict"]["start"] += 1
        else:
            rows[0]["auxiliaries"]["base"][-1] += 1
        engine = indirect_refit._engine(c, s, rows, 4)
        with pytest.raises(ValueError, match="matched"):
            response_area.prepare(engine, trial, "stock")


def _route():
    c, s, train, timing = _study()
    edit = indirect_refit.indirect_route.propose(
        c,
        s,
        driver="pulse",
        target="flow",
        parameters=timing["report"]["fit"]["parameters"],
    )
    engine = indirect_refit._engine(c, edit["spec"], train, 4)
    area, _ = response_area.prepare(engine, timing, edit["downstream"])
    return engine, timing, edit, area


@pytest.mark.parametrize("peak", [False, True])
def test_search_derivatives_and_intermediate_retention(peak):
    from autoformalism.research import indirect_search

    e, timing, edit, area = _route()
    method = indirect_search.AmplitudeSearch if peak else indirect_search.RouteSearch
    params = dict(indirect_search.coordinates(edit, timing["proposal"]))["joint"]
    search = method(e, params, [timing["report"]], timing["comparisons"], area=area)
    search.restrict(edit, timing["proposal"])
    # This small increase satisfies the former event and response limits.
    # It may never become the fallback on a timeout or failed line search.
    trial = search.encode(e.vector(edit["parameters"] | {"direct": 1.0001}))
    err, _, m = search.evaluate(trial, True)
    assert search.best is None
    assert (m[1:, 0] < 0).sum() == 1
    assert search.additional_guards(err)[0][:, 0].min() < 0
    n = 3 if peak else 2
    for k, d in enumerate(np.eye(len(params))):
        a, b = [search.evaluate(trial + step * d)[2] for step in (1e-6, -1e-6)]
        rows = [0, *range(-n, 0)]
        np.testing.assert_allclose(
            (a[rows, 0] - b[rows, 0]) / 2e-6, m[rows, k + 1], atol=2e-8, rtol=2e-5
        )
    search.evaluate(np.zeros(len(params)))
    assert search.best[1] == edit["parameters"]


def test_change_passes_original_gates_but_loses_area_on_replay():
    e, timing, edit, area = _route()
    shot = {"parameters": edit["parameters"] | {"direct": 1.0001}}
    result = indirect_refit._evaluate(
        e, edit, [timing["report"]], timing, shot, "joint", area=area
    )
    assert result["original_checks_passed"] and not result["area_preserved"]
    assert result["status"] == "declined" and result["area"]["within_ceiling"]
    assert len(result["path"]["checks"]) == 2
    assert all(not x["area"]["preserved"] for x in result["path"]["checks"])


def test_projection_constrains_area_before_replay():
    from autoformalism.research.decay_refit import fit_gains

    # A gain affecting just one output raises its slow tail. Matching the
    # absolute observations forces a contrast offset against the fixed control.
    signals = np.array([[0.0, 1.0, 1.0, 1.0, 1.0]])
    zeros = np.zeros_like(signals)
    area = response_area.Area(
        0,
        slice(1, 5),
        slice(1, 5),
        slice(6, 10),
        np.array([0.5, 1.0, 1.0, 0.5]),
        3.0,
        0.005,
    )
    # Require compensation of the negative control forecast at its last sample.
    other = zeros.copy()
    other[0, -1] = -0.4
    data = (zeros, signals[:, :, None], signals, zeros, other, np.ones(1), np.ones(1))
    raw = fit_gains(*data, start=1)[0]
    fit = fit_gains(*data, start=1, area=area)[0]
    assert not area.measure((signals * raw - other)[0])["preserved"]
    assert area.measure((signals * fit - other)[0])["preserved"]
    with pytest.raises(ValueError, match="window"):
        fit_gains(*data, start=2, area=area)


def test_grid_exclusion_avoids_projection(monkeypatch):
    from autoformalism.research import indirect_search

    e, timing, edit, area = _route()
    edit["parameters"]["read"] *= 0.01

    def fail(*args, **kwargs):
        pytest.fail("unnecessary projection")

    monkeypatch.setattr(indirect_search.decay_refit, "_fit_local", fail)
    rows = indirect_search.rate_grid(
        e, edit, timing["proposal"], timing["conflict"], [timing["report"]], area=area
    )
    assert len(rows) == 9 and all(r["status"] == "excluded" for r in rows)
    assert all(r["amplitude_bound"]["upper"] < 0.8 for r in rows)
