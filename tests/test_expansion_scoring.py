"""Scoring of withheld consequences: invalid forecasts, edge cases and controls."""

import numpy as np
import pytest

from autoformalism.benchmarks.expansion import (
    consequences,
    holdout,
    scoring,
    simple_controls,
    submission,
)
from autoformalism.benchmarks.expansion.events import (
    KNOTS,
    clock,
    event_knots,
    segments,
    training,
)
from autoformalism.benchmarks.expansion.holdout import development
from autoformalism.benchmarks.expansion.scoring import (
    Claim,
    Component,
    Reading,
    Trace,
    score,
    tally,
)
from autoformalism.benchmarks.expansion.systems import LAWS, SYSTEMS
from tests.expansion_runs import held, trained

T = np.arange(KNOTS) / 5.0  # the A1 clock: 0.2 time units per knot
TAIL = np.arange(KNOTS) >= 120  # the input has returned
PULSE = (np.arange(KNOTS) >= 80) & ~TAIL
OWN = {"baseline": "pre_pulse"}


def _bump(center, width, size):
    return size * np.exp(-(((T - center) / width) ** 2))


def _claim(*components):
    return Claim("c", "s", "event", "y", components, control="control")


AFTEREFFECT = _claim(
    Component("size", "aftereffect_size", options=OWN),
    Component("time", "aftereffect_time", "factor", "time", 0.2, OWN, "size"),
    Component("recovery", "recovery_time", "factor", "time", 0.2, OWN, "size"),
    Component("contrast", "aftereffect_size", options={"baseline": "control"}),
)
TRUTH = 1 + 1.0 * PULSE + _bump(31, 3, -0.4) * TAIL


def _reference(event=TRUTH, control=None, sd=1.0):
    control = np.ones(KNOTS) if control is None else control
    return Trace(T, event, control, ((80, 120),), sd)


def _raw(event, control=None, time=T):
    control = np.ones(KNOTS) if control is None else control
    return {
        "event": {"time": time, "targets": {"y": event}},
        "control": {"time": time, "targets": {"y": control}},
    }


def _contract(event=1.0, control=1.0, domain="unspecified", time=T):
    starts = {"event": {"y": float(event)}, "control": {"y": float(control)}}
    return submission.Contract(dict.fromkeys(starts, time), starts, {"y": domain})


def _submit(event, control=None):
    """Checked curves whose own starts are the declared ones: features alone count."""
    raw = _raw(event, control)
    starts = (raw[k]["targets"]["y"][0] for k in ("event", "control"))
    checked = submission.check(_contract(*starts), raw)
    assert all(f.valid for f in checked.events.values())
    return checked


def _outcomes(claim, reference, forecast, simple=None):
    simple = reference.event + 0.2 * TAIL if simple is None else simple
    rows = score(claim, reference, forecast, simple, 2.0)
    return {r["component"]: r["outcome"] for r in rows}


# ----------------------------------------------- the synthetic probes of the review
@pytest.mark.parametrize(
    "forecast",
    [
        {},
        None,
        {"event": _raw(TRUTH)["event"]},
        {"event": None, "control": _raw(TRUTH)["control"]},
        _raw(np.full(KNOTS, np.inf)),
        _raw(np.where(T == 7, np.nan, TRUTH)),
        _raw(TRUTH, np.full(KNOTS, np.nan)),
        _raw(TRUTH[:-1]),
        _raw(TRUTH, time=T + 0.1),
        _raw(TRUTH[::2], time=T[::2]),
        {"event": {"failed": "solver"}, "control": _raw(TRUTH)["control"]},
        {"event": {"time": T, "targets": {"x": TRUTH}}, "control": {}},
        {"event": {"time": T, "targets": {"y": "text"}}, "control": {}},
        _raw([str(v) for v in TRUTH]),
        _raw([None, *TRUTH[1:]]),
        _raw([True] * KNOTS),
        _raw([True, *TRUTH[1:].tolist()]),
        _raw([[1.0], [1.0, 2.0]]),
        {"event": [1, 2], "control": 3},
        _raw(TRUTH - 5),  # a perfect shape on an impossible curve
        _raw(TRUTH, np.zeros(KNOTS)),  # only the control starts wrongly
    ],
)
def test_invalid_forecasts_are_failures_and_never_reuse_the_reference(forecast):
    checked = submission.check(_contract(domain="positive"), forecast)
    rows = score(AFTEREFFECT, _reference(), checked, TRUTH + 0.2 * TAIL, 2.0)
    assert {r["outcome"] for r in rows} == {"failure"}
    assert all(r["forecast"] is None and r["forecast_detail"] for r in rows)
    counts = tally(rows)
    assert counts["failure"] == counts["informative"] == counts["planned"] == 5
    assert counts["invalid_forecasts"] == 5


def test_a_dip_without_recovery_matches_in_size_only():
    flat = np.where(T > 31, TRUTH.min(), TRUTH)
    found = _outcomes(AFTEREFFECT, _reference(), _submit(flat))
    assert found["recovery"] == "miss"
    assert found["size"] == "sign_only"  # the extreme lasts to the end of the window


def test_a_late_but_completed_dip_keeps_its_size_and_loses_recovery():
    slow = 1 + PULSE - 0.4 * TAIL * np.exp(-(((T - 31) / 90) ** 2))
    slow = np.where((T > 24) & (T < 31), 1 - 0.4 * (T - 24) / 7, slow)
    found = _outcomes(AFTEREFFECT, _reference(), _submit(slow))
    assert found["size"] == "match" and found["recovery"] == "miss"


def test_a_minimum_cut_off_by_the_window_is_sign_only():
    falling = np.where(TAIL, 1 - 0.4 * (T - 24) / (T[-1] - 24), TRUTH)
    rows = score(AFTEREFFECT, _reference(), _submit(falling), TRUTH + 0.2 * TAIL, 2.0)
    size = rows[0]
    assert (size["forecast_status"], size["outcome"]) == ("censored", "sign_only")


@pytest.mark.parametrize(
    ("truth", "predicted", "status", "outcome"),
    [
        (-0.02, -0.02, "weak", "not_scored"),  # a weak reference supports no claim
        (-0.08, -0.04, "informative", "miss"),  # negligible, although the ratio is 0.5
        (-0.08, -0.06, "informative", "match"),
        (-0.40, 0.40, "informative", "miss"),
        (-0.40, -0.90, "informative", "sign_only"),
        (-0.40, 0.0, "informative", "miss"),
    ],
)
def test_size_rule_in_units_of_the_training_sd(truth, predicted, status, outcome):
    for sd in (1.0, 0.01):  # the same rule in any output unit
        a = 1 + sd * _bump(31, 3, truth) * TAIL
        b = 1 + sd * _bump(31, 3, predicted) * TAIL
        claim = _claim(Component("size", "aftereffect_size", options=OWN))
        row = score(claim, _reference(a, sd=sd), _submit(b), a, 2.0)[0]
        assert (row["reference_status"], row["outcome"]) == (status, outcome)
        assert row["negligible"] == pytest.approx(0.05 * sd)


def test_a_drifting_control_cannot_create_or_hide_the_dip():
    """Own-level and control-contrast readings are separate components."""
    drift = 1 + 0.4 * _bump(31, 3, 1.0)
    no_dip = np.where(TAIL, 1.0, TRUTH)
    found = _outcomes(AFTEREFFECT, _reference(), _submit(no_dip, drift))
    assert found["size"] == "miss" and found["contrast"] == "match"
    hidden = 1 - 0.4 * _bump(31, 3, 1.0)
    found = _outcomes(AFTEREFFECT, _reference(), _submit(TRUTH, hidden))
    assert found["size"] == "match" and found["contrast"] == "miss"


def test_absolute_and_own_baselines_differ_for_an_offset_output():
    """Crossing zero is judged on the output itself, not on a shifted level."""
    zero = _claim(Component("size", "aftereffect_size", options={"baseline": "zero"}))
    truth = TRUTH - 1
    offset = truth + 1.0
    control = np.zeros(KNOTS)
    reference = _reference(truth, control)
    found = _outcomes(zero, reference, _submit(offset, control + 1.0))
    assert found["size"] == "miss"
    own = _claim(Component("size", "aftereffect_size", options=OWN))
    assert _outcomes(own, reference, _submit(offset, control))["size"] == "match"


def test_sign_component_accepts_a_censored_reference_but_not_a_missing_sign():
    claim = _claim(
        Component("sign", "aftereffect_size", "sign", options=OWN | {"segment": 0})
    )
    falling = np.where(TAIL, 1 - 0.4 * (T - 24) / 7, TRUTH)
    reference = Trace(T, falling, np.ones(KNOTS), ((80, 120), (150, 200)), 1.0)
    row = score(claim, reference, _submit(falling), TRUTH, 2.0)[0]
    assert "end of the window" in row["reference_detail"]
    assert (row["reference_status"], row["outcome"]) == ("informative", "match")
    above = np.where(TAIL, 1 + 0.4 * (T - 24) / 7, TRUTH)
    assert score(claim, reference, _submit(above), TRUTH, 2.0)[0]["outcome"] == "miss"


# --------------------------------------------------------------------------- peaks
PEAKS = _claim(
    Component("delay", "peak_delay", "factor", "time", 2.0),
    Component("rise", "rise_after_release"),
)


def _peak(center, size=1.0, width=8):
    return _bump(center, width, size)


def _peaked(delay=30, size=1.0):
    return _reference(_peak(50 + delay, size), _peak(50))


def test_delay_and_rise_are_scored_separately():
    reference = _peaked()
    assert _outcomes(PEAKS, reference, _submit(_peak(80), _peak(50))) == {
        "delay": "match",
        "rise": "match",
        scoring.RESPONSE: "match",
    }
    flat = _peak(80, 0.03)  # right delay, no meaningful rise
    found = _outcomes(PEAKS, reference, _submit(flat, _peak(50)))
    assert found["delay"] == "match" and found["rise"] == "miss"


@pytest.mark.parametrize(
    ("event", "control", "detail"),
    [
        (np.exp(-T), _peak(50), "no event peak"),
        (np.zeros(KNOTS), _peak(50), "no event peak"),
        (_peak(80), np.exp(-T), "no control peak"),
        (_peak(80), np.linspace(0, 1, KNOTS), "control peak at the end"),
        (_peak(60) + _peak(100), _peak(50), "tied"),
        (_peak(80), _peak(30) + _peak(70), "tied"),
    ],
)
def test_missing_flat_tied_and_boundary_peaks_have_no_delay(event, control, detail):
    rows = score(PEAKS, _peaked(), _submit(event, control), _peak(70), 2.0)
    assert (
        rows[0]["forecast_status"] == "absent" and detail in rows[0]["forecast_detail"]
    )
    assert rows[0]["outcome"] == "miss"
    reference = _reference(event, control)
    status = score(PEAKS, reference, _submit(event, control), _peak(70), 2.0)[0]
    assert status["reference_status"] == "absent" and status["outcome"] == "not_scored"


def test_a_peak_pushed_beyond_the_horizon_is_sign_only():
    rising = np.linspace(0, 1, KNOTS) ** 3
    rows = score(PEAKS, _peaked(), _submit(rising, _peak(50)), _peak(70), 2.0)
    assert rows[0]["forecast_status"] == "censored"
    assert rows[0]["outcome"] == "sign_only"


# ------------------------------------------------------------------------- settling
def test_an_unsettled_level_with_the_right_mean_fails_the_settling_test():
    options = {"window_knots": (350, 450)}
    claim = _claim(
        Component("level", "window_mean", options=options),
        Component(
            "settled",
            "unsteadiness",
            "holds",
            "fraction",
            1.0,
            options | consequences.RAMP_LIMITS,
            "level",
        ),
    )
    truth = np.where(np.arange(KNOTS) >= 80, 0.3, 1.0)
    reference = Trace(T, truth, np.ones(KNOTS), ((80, KNOTS),), 1.0)
    wave = truth + 0.4 * np.sin(2 * np.pi * np.arange(KNOTS) / 50) * (T > 60)
    slope = truth + np.where(T > 60, (T - 79.9) * 0.02, 0)
    for forecast in (wave, slope):
        found = _outcomes(claim, reference, _submit(forecast), truth + 0.1)
        assert found["level"] == "match" and found["settled"] == "miss"
    assert _outcomes(claim, reference, _submit(truth), truth)["settled"] == "match"


# ------------------------------------------------------------ denominators and designs
def test_tally_keeps_the_design_denominator():
    empty = submission.check(_contract(), {})
    good = score(AFTEREFFECT, _reference(), _submit(TRUTH), TRUTH + 0.2 * TAIL, 2.0)
    bad = score(AFTEREFFECT, _reference(), empty, TRUTH + 0.2 * TAIL, 2.0)
    weak = score(AFTEREFFECT, _reference(np.ones(KNOTS)), empty, np.ones(KNOTS), 2.0)
    counts = tally([*good, *bad, *weak])
    assert counts["planned"] == 15 and counts["informative"] == 10
    assert counts["match"] == 5 and counts["failure"] == 5
    assert counts["invalid_forecasts"] == 10  # visible even where nothing is scored
    broken = [dict(good[0], outcome="not_scored")]
    with pytest.raises(ValueError, match="do not add up"):
        tally(broken)


def _score_design(key, law, submitted):
    system, rows = SYSTEMS[key], development(SYSTEMS[key])
    lookup = {e.event_id: e for e in rows}
    records = []
    for claim in consequences.claims(system):
        sd = float(trained(key, law).outputs[claim.output].std())
        ref = consequences.reference(system, claim, held(key, law), rows, sd)
        control = simple_controls.forecast(
            system, claim, lookup[claim.event], trained(key, law), training(system)
        )
        simple = control[claim.event]["targets"][claim.output]
        needed = consequences.contract(
            system, held(key, law), (claim.event, claim.control), [claim.output]
        )
        checked = submission.check(needed, submitted(claim, control))
        records += score(claim, ref, checked, simple, system.scale)
    return records


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("key", SYSTEMS)
def test_the_true_system_passes_and_no_reference_is_cut_off(key, law):
    run = held(key, law)

    def truth(claim, _):
        return {
            i: {
                "time": run.time,
                "targets": {claim.output: run.output(claim.output, i)},
            }
            for i in (claim.event, claim.control)
        }

    counts = tally(_score_design(key, law, truth))
    assert counts["match"] == counts["informative"]
    assert counts["censored"] == counts["absent"] == 0


def test_a_control_without_any_model_never_beats_itself():
    """Scaling passes most feature checks, so features alone show no discovery."""
    features = passed = 0
    for key in ("A1", "A5", "A7"):
        rows = _score_design(key, "canonical", lambda claim, control: control)
        response = [r for r in rows if r["component"] == scoring.RESPONSE]
        assert all(r["outcome"] in ("miss", "not_scored") for r in response)
        rest = [r for r in rows if r["component"] != scoring.RESPONSE]
        features += sum(r["reference_status"] == "informative" for r in rest)
        passed += sum(r["outcome"] == "match" for r in rest)
    assert passed / features > 0.8


def test_the_response_needs_a_clear_improvement_over_the_simple_control():
    simple = TRUTH + 0.2 * TAIL
    for factor, expected in (
        (0.0, "match"),
        (0.49, "match"),
        (0.8, "sign_only"),
        (1, "miss"),
    ):
        found = _outcomes(
            AFTEREFFECT, _reference(), _submit(TRUTH + factor * 0.2 * TAIL), simple
        )
        assert found[scoring.RESPONSE] == expected
    exact = TRUTH + 0.04 * TAIL  # the control is already as good as a measurement
    rows = score(AFTEREFFECT, _reference(), _submit(TRUTH), exact, 2.0)
    assert (rows[-1]["reference_status"], rows[-1]["outcome"]) == ("weak", "not_scored")


def test_the_review_scaling_example_is_reproduced():
    """Doubling the half pulse gives the full-pulse dip within 0.002 training SD."""
    run = trained("A1")
    y = {n: run.output("ADP", f"train_{n}") for n in ("pulse_p0p5", "pulse_p1", "zero")}
    sd = run.outputs["ADP"].std()
    full, half = y["pulse_p1"] - y["zero"], 2 * (y["pulse_p0p5"] - y["zero"])
    assert abs(full[120:].min() - half[120:].min()) / sd < 0.002
    assert np.linalg.norm(half - full) / np.linalg.norm(full) == pytest.approx(
        0.219, abs=1e-3
    )


def test_interrupted_rivalry_event_supports_the_sign_only():
    system = SYSTEMS["A7"]
    rows = {e.event_id: e for e in development(system)}
    e = rows["test_delayed_multi_pulse"]
    assert segments(system, e, rows["control_rest"]) == [(350, 450), (480, 580)]
    claims = {c.key: c for c in consequences.claims(system)}
    parts = claims["interrupted_aftereffect"].components
    assert [c.rule for c in parts] == ["sign"]
    full = claims["aftereffect"]
    isolated = segments(system, rows[full.event], rows[full.control])
    assert len(isolated) == 1 and KNOTS - isolated[0][1] > 300
    assert {c.key for c in full.components} >= {"aftereffect_size", "recovery_time"}


def test_every_component_names_a_shared_measure_and_sentences_stay_private():
    from autoformalism.benchmarks.expansion.text import prompt

    for system in SYSTEMS.values():
        rows = {e.event_id for e in development(system)}
        for claim in consequences.claims(system):
            assert {claim.event, claim.control} <= rows
            assert all(c.measure in scoring.MEASURES for c in claim.components)
            for naming in ("named", "anonymous", "renamed"):
                assert claim.sentence not in prompt(system, naming, "hard")


def _line(*points):
    """Piecewise-linear curve through (knot, value) corners."""
    return np.interp(np.arange(KNOTS), *zip(*points, strict=True))


def test_an_output_that_only_falls_has_no_peak():
    """Its highest value lies at the start of the window and used to count."""
    pulses = ((60, 100), (200, 240))
    down = _line((0, 0), (60, 0), (100, -2), (200, 0.6), (240, -2), (300, 0))
    trace = Trace(T, down, 0 * T, pulses, 1.0)
    assert scoring.second_peak_change(trace, {}).status == "absent"
    up = _line((0, 0), (60, 0), (100, 2), (200, 0), (240, 1.4), (300, 0))
    trace = Trace(T, up, 0 * T, pulses, 1.0)
    assert scoring.second_peak_change(trace, {}).value == pytest.approx(-0.6)
    hold = {"knots": 100, "tail_knots": 50}
    fall = _line((0, 0), (80, 0), (200, -1), (600, -1))
    trace = Trace(T, fall, 0 * T, ((80, KNOTS),), 1.0)
    assert scoring.decline_under_hold(trace, hold).status == "absent"


def test_a_sign_claim_accepts_an_output_that_is_already_below():
    claim = _claim(
        Component("sign", "aftereffect_size", "sign", options=OWN | {"segment": 0})
    )
    dip = np.where(TAIL, 1 - 0.8 * np.exp(-((T - 27) ** 2) / 8), TRUTH)
    reference = Trace(T, dip, np.ones(KNOTS), ((80, 120), (180, 220)), 1.0)
    below = np.where(TAIL, 1 - np.exp(-(T - 24) / 8), TRUTH)
    row = score(claim, reference, _submit(below), TRUTH, 2.0)[0]
    assert (row["forecast_status"], row["outcome"]) == ("absent", "match")
    above = np.where(TAIL, 1 + np.exp(-(T - 24) / 8), TRUTH)
    assert score(claim, reference, _submit(above), TRUTH, 2.0)[0]["outcome"] == "miss"


def test_a_share_must_lie_near_the_true_share():
    """A factor of two alone would accept a return that overshoots to 190%."""
    options = {"knots": None, "tail_knots": 50}
    claim = _claim(
        Component("back", "returned_fraction", "share", "fraction", 0.1, options)
    )
    drop = np.where(np.arange(KNOTS) >= 80, -np.exp(-np.maximum(T - 16, 0) / 5), 0.0)
    reference = Trace(T, 1 + drop, np.ones(KNOTS), ((80, KNOTS),), 1.0, held=True)
    rise = np.clip((T - 16) / 60, 0, 1)
    cases = ((0.0, "match"), (0.4, "match"), (0.7, "sign_only"), (0.95, "miss"))
    for extra, expected in cases:
        forecast = _submit(1 + drop + extra * rise)
        row = score(claim, reference, forecast, TRUTH, 2.0)[0]
        assert row["reference"] == pytest.approx(1.0, abs=1e-3)
        assert row["forecast"] == pytest.approx(1 + extra, abs=1e-3)
        assert row["outcome"] == expected


def test_an_output_that_keeps_swinging_has_neither_returned_nor_declined():
    """Its mean over the last readings is the old level, and used to count."""
    options, after = {"knots": None, "tail_knots": 50}, np.arange(KNOTS) - 80
    after = np.maximum(after, 0)
    pulse = np.minimum(after / 10, 1) * np.exp(-after / 25)  # up at once, then back
    wave = 0.9 * pulse.max() * np.sin(2 * np.pi * after / 25) * (after > 60)

    def read(measure, y):
        trace = Trace(T, y, np.ones(KNOTS), ((80, KNOTS),), 1.0)
        return measure(trace, options).value

    assert read(scoring.returned_fraction, 1 - pulse) == pytest.approx(1, abs=0.01)
    assert not 0.5 < read(scoring.returned_fraction, 1 - pulse + wave) < 1.5
    whole = read(scoring.decline_under_hold, 1 + pulse)
    assert whole == pytest.approx(pulse.max(), abs=0.01)
    assert read(scoring.decline_under_hold, 1 + pulse + wave) < 0.2 * whole


def test_a_nearly_exact_size_matches_also_beside_the_limit():
    """A reference just above 0.05 SD used to fail a forecast just below it."""
    limit = scoring.NEGLIGIBLE_SD
    assert scoring.size_outcome(0.0498, 0.0511, limit, False) == "match"
    assert scoring.size_outcome(0.040, 0.0511, limit, False) == "miss"
    assert scoring.size_outcome(-0.0498, 0.0511, limit, False) == "miss"
    assert scoring.size_outcome(0.04, 0.08, limit, False) == "miss"


# -------------------------------------------------------- windows that do not fit a run
STEP = ((10, 41),)


def _windowed(measure, segments=((10, 20),), size=41, held=None, **options):
    """A component on a run of ``size`` knots with a visible response."""
    t = np.arange(float(size))
    y = np.where((t >= 10) & (t < 20), 1.0, 0.0)
    held = segments == STEP if held is None else held
    trace = Trace(t, y, np.zeros(size), segments, 1.0, held)
    return Component("c", measure, options=options), trace


LIMITS = {"drift_sd": 0.1, "scatter_sd": 0.1}


def test_a_settled_level_has_the_same_text_on_every_computer():
    """The sign of a drift of 3e-17 depends on the matrix library."""
    for size in (31, 61, 101, 151):
        for level in (0.3, -0.12345, 2.2):
            time, event = np.linspace(0, 1, size + 1), np.full(size + 1, level)
            event[0] = 0.0
            trace = scoring.Trace(time, event, event, ((1, 2),), 0.1)
            options = {"window_knots": (1, size + 1), **LIMITS}
            found = scoring.unsteadiness(trace, options)
            assert found.detail == "drift +0.0000 SD, scatter 0.0000 SD"
            assert found.value < 1e-12


@pytest.mark.parametrize(
    ("part", "words"),
    [
        (_windowed("window_mean", window_knots=(24, 55)), "ends at knot 55 of a run"),
        (_windowed("window_mean", window_knots=(45, 52)), "ends at knot 52 of a run"),
        (_windowed("window_mean", window_knots=(40, 42)), "ends at knot 42 of a run"),
        (_windowed("window_mean", window_knots=(9, 15)), "before the input changes"),
        (_windowed("unsteadiness", window_knots=(12, 14), **LIMITS), "2 knots is too"),
        (_windowed("initial_drop", knots=32), "search ends at knot 42 of a run"),
        (_windowed("initial_drop", knots=1), "its search is too short"),
        (
            _windowed("returned_fraction", STEP, knots=None, tail_knots=31),
            "last 31 knots start before knot 11",
        ),
        (
            _windowed("returned_fraction", STEP, knots=None, tail_knots=50),
            "last 50 knots start before knot 11",
        ),
        (
            _windowed("returned_fraction", knots=None, tail_knots=5),
            "is not held at one level to the end",
        ),
        (  # a chirp or a ramp stays changed to the end and is still not held
            _windowed("decline_under_hold", STEP, held=False, knots=9, tail_knots=5),
            "is not held at one level to the end",
        ),
        (
            _windowed("decline_under_hold", STEP, knots=20, tail_knots=12),
            "last 12 knots start before knot 30",
        ),
        (
            _windowed("decline_under_hold", STEP, knots=None, tail_knots=5),
            "last 5 knots start before knot 41",
        ),
        (_windowed("aftereffect_size", segment=1), "no input change number 1"),
        (_windowed("rise_after_release", STEP), "the input does not return"),
        (_windowed("aftereffect_time", STEP), "the input does not return"),
        (_windowed("recovery_time", ((10, 39),)), "or not for long enough"),
        (_windowed("aftereffect_size", ((5, 9), (11, 20)), segment=0), "long enough"),
        (_windowed("window_mean", (), window_knots=(24, 30)), "have the same inputs"),
    ],
)
def test_a_window_that_leaves_its_run_is_refused_before_anything_is_read(part, words):
    """Python would shorten the slice. The reference would still look informative."""
    component, trace = part
    assert words in scoring.misfit(component, trace)
    claim = Claim("k", "It moves.", "test_a", "y", (component,))
    with pytest.raises(ValueError, match=f"component c: .*{words}"):
        scoring.describe(claim, trace, np.zeros(len(trace.time)), 1.0)


@pytest.mark.parametrize(
    "part",
    [
        _windowed("window_mean", window_knots=(24, 41)),  # the end itself is allowed
        _windowed("window_mean", window_knots=[10, 11]),
        _windowed("unsteadiness", window_knots=(12, 15), **LIMITS),
        _windowed("initial_drop", knots=31),
        _windowed("initial_drop", knots=None),  # says itself: to the end
        _windowed("returned_fraction", STEP, knots=None, tail_knots=30),
        _windowed("decline_under_hold", STEP, knots=20, tail_knots=11),
        _windowed("aftereffect_size", segment=0),
        _windowed("aftereffect_size", segment=-1),
        _windowed("rise_after_release"),
        _windowed("aftereffect_size", ((10, 38),)),  # three quiet knots
        _windowed("peak_delay"),
    ],
)
def test_a_window_that_just_fits_is_read_in_full(part):
    component, trace = part
    assert scoring.misfit(component, trace) == ""
    claim = Claim("k", "It moves.", "test_a", "y", (component,))
    assert scoring.describe(claim, trace, np.zeros(len(trace.time)), 1.0)


@pytest.mark.parametrize("key", SYSTEMS)
def test_every_component_fits_its_schedule(key):
    """The public schedule and private ones, drawn with throwaway keys."""
    system, t = SYSTEMS[key], clock(SYSTEMS[key])
    schedules = [holdout.development(system)]
    schedules += [holdout.draw(system, f"{i:032d}") for i in range(40)]
    for rows in schedules:
        lookup = {e.event_id: e for e in rows}
        for claim in consequences.claims(system):
            event = lookup[claim.event]
            changed = tuple(segments(system, event, lookup[claim.control]))
            held = scoring.is_held(event_knots(system, event), changed[0][0])
            trace = Trace(t, 0 * t, 0 * t, changed, 1.0, held)
            assert held or not any(c.measure in scoring.HELD for c in claim.components)
            assert [scoring.misfit(c, trace) for c in claim.components] == [""] * len(
                claim.components
            )


def test_a_component_without_its_window_is_an_error():
    for measure, words in (
        ("window_mean", "window_knots is not given"),
        ("initial_drop", "knots is not given"),
        ("returned_fraction", "knots is not given"),
        ("unsteadiness", "drift_sd is not given"),
    ):
        with pytest.raises(ValueError, match=words):
            Component("c", measure)


@pytest.mark.parametrize(
    ("measure", "options", "words"),
    [
        ("unsteadiness", {"drift_sd": 1e300, "scatter_sd": 0.1}, "drift_sd cannot be"),
        ("unsteadiness", {"drift_sd": 0.1, "scatter_sd": 1.5}, "scatter_sd cannot be"),
        ("recovery_time", {"band_sd": 10**400}, "band_sd cannot be"),
        ("recovery_time", {"band_sd": True}, "band_sd cannot be"),
    ],
)
def test_a_limit_that_every_output_respects_is_refused(measure, options, words):
    window = {"window_knots": (12, 20)} if measure == "unsteadiness" else {}
    with pytest.raises(ValueError, match=words):
        Component("c", measure, options=window | options)


def test_a_negligible_size_above_one_sd_is_refused_except_for_a_time():
    assert Component("c", "peak_delay", unit="time", negligible=5.0)
    for unit in ("output", "fraction"):
        with pytest.raises(ValueError, match="negligible size is not usable"):
            Component("c", "peak_delay", unit=unit, negligible=1.5)
    for wrong in (10**400, float("inf"), float("nan"), 0, True, "1"):
        with pytest.raises(ValueError, match="negligible size is not usable"):
            Component("c", "peak_delay", unit="time", negligible=wrong)


@pytest.mark.parametrize("wrong", [None, 3, ["a"]])
def test_the_names_of_a_component_are_texts(wrong):
    with pytest.raises(ValueError, match="a name has to be a text"):
        Component("c", "peak_delay", requires=wrong)
    with pytest.raises(ValueError, match="a name has to be a text"):
        Component(wrong, "peak_delay")


def test_an_input_is_held_only_if_no_input_moves_after_the_onset():
    """A step holds. A pulse, a ramp, a chirp or a second input that moves does not."""
    step, still = np.r_[np.zeros(5), np.ones(10)], np.zeros(15)
    assert scoring.is_held(np.array([step, still]), 5)
    assert not scoring.is_held(np.array([step, step]), 4)
    ramp = np.r_[np.zeros(5), np.linspace(0.1, 1, 10)]
    pulse = np.r_[np.zeros(5), np.ones(5), np.zeros(5)]
    for other in (ramp, pulse):
        assert not scoring.is_held(np.array([other]), 5)
        assert not scoring.is_held(np.array([step, other]), 5)


def test_unknown_words_in_a_claim_are_errors():
    with pytest.raises(ValueError, match="unknown option 'dwell'"):
        Component("r", "recovery_time", options={"dwell": 5})
    with pytest.raises(ValueError, match="unknown rule"):
        Component("r", "recovery_time", rule="ratio")
    with pytest.raises(ValueError, match="distinct names"):
        _claim(Component("a", "peak_delay"), Component("a", "peak_delay"))
    assert set(scoring.OPTIONS) == set(scoring.MEASURES)


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("key", SYSTEMS)
def test_a_constant_output_never_earns_credit(key, law):
    """Where scaling is worse than staying still, staying still is the yardstick."""

    def still(claim, _):
        run = held(key, law)
        return {
            i: {
                "time": run.time,
                "targets": {
                    claim.output: np.full(KNOTS, run.output(claim.output, i)[0])
                },
            }
            for i in (claim.event, claim.control)
        }

    rows = _score_design(key, law, still)
    assert {r["outcome"] for r in rows} <= {"miss", "not_scored"}


def test_a_copy_of_the_simple_control_is_no_improvement():
    simple = TRUTH + 0.2 * TAIL
    for factor in (1 - 1e-12, 0.95):
        copied = _submit(TRUTH + factor * 0.2 * TAIL)
        found = _outcomes(AFTEREFFECT, _reference(), copied, simple)
        assert found[scoring.RESPONSE] == "miss"


def test_the_error_of_the_resting_level_is_reported_beside_the_features():
    """Features use the run's own level, so an offset must be visible elsewhere."""
    offset = np.where(T > 0, TRUTH + 50, TRUTH)
    rows = score(AFTEREFFECT, _reference(), _submit(offset), TRUTH + 0.2 * TAIL, 2.0)
    assert rows[0]["outcome"] == "match"
    assert rows[0]["forecast_level_error_sd"] == pytest.approx(50)


# --------------------------------------------------------------- ties and recovery
def test_the_time_of_a_flat_extreme_does_not_depend_on_rounding():
    def dip(change):
        corners = [(0, 1), (80, 1), (81, 2), (119, 2), (120, 1), (140, 0.6)]
        y = _line(*corners, (260, 0.6), (280, 1))
        y[260] -= change
        return scoring.aftereffect_time(_reference(y), OWN).value

    assert dip(0.0) == dip(1e-15) == pytest.approx(16, abs=0.2)  # the middle


def _twice(change=0.0):
    """Two separated excursions; the second is shallower by ``change``."""
    dips = _bump(31, 3, -0.4) + _bump(70, 3, -0.4 + change)
    return 1 + PULSE + dips * TAIL


def test_separated_tied_extremes_have_a_size_but_no_time_and_postpone_recovery():
    """Which of two equal excursions is found first must not matter."""
    rows = score(AFTEREFFECT, _reference(), _submit(_twice()), TRUTH + 0.2 * TAIL, 2.0)
    found = {r["component"]: r for r in rows}
    assert found["size"]["outcome"] == "match"
    assert found["time"]["forecast_detail"] == "tied at separate times"
    assert found["time"]["outcome"] == "miss"
    first, last = found["recovery"]["reference"], found["recovery"]["forecast"]
    assert last - first == pytest.approx(70 - 31, abs=0.2)
    assert found["recovery"]["outcome"] == "sign_only"


@pytest.mark.parametrize("change", [-1e-9, 1e-9, 0.005, 0.02, 0.1])
def test_recovery_does_not_jump_when_a_tie_is_broken(change):
    """In the reviewed version a change of 1e-9 moved recovery between excursions."""
    tied = scoring.recovery_time(_reference(_twice()), OWN)
    broken = scoring.recovery_time(_reference(_twice(change)), OWN)
    assert tied.status == broken.status == "complete"
    assert broken.value == pytest.approx(tied.value, abs=0.5)


@pytest.mark.parametrize("change", [-1e-9, 0.0, 1e-9])
def test_an_extreme_reached_again_at_the_end_is_cut_off(change):
    again = np.where(T > 100, 0.6 + change + (T[-1] - T) * 0.02, TRUTH)
    assert scoring.aftereffect_size(_reference(again), OWN).status == "censored"


def test_the_scorer_takes_checked_submissions_only():
    with pytest.raises(TypeError, match="check the submission"):
        score(AFTEREFFECT, _reference(), _raw(TRUTH), TRUTH, 2.0)
    late = submission.check(_contract(time=T + 1), _raw(TRUTH, time=T + 1))
    with pytest.raises(ValueError, match="another clock"):
        score(AFTEREFFECT, _reference(), late, TRUTH, 2.0)


def test_a_fallback_fails_its_claims_even_with_the_true_curve():
    raw = _raw(TRUTH)
    raw["control"]["fallback"] = True
    simple, replaced = TRUTH + 0.2 * TAIL, submission.check(_contract(), raw)
    for checked, count, outcome in (
        (replaced, 5, "failure"),
        (_submit(TRUTH), 0, "match"),
    ):
        rows = score(AFTEREFFECT, _reference(), checked, simple, 2.0)
        counts = tally(rows)
        assert counts["from_fallback"] == count and counts[outcome] == 5
    assert "not the method's own model" in replaced.events["control"].reason


def test_the_simple_control_is_judged_by_the_same_rules():
    """It predicts a negative nutrient level once; v2.1 still gave it two passes."""
    rows = _score_design("A4", "canonical", lambda claim, control: control)
    broken = {r["component"]: r for r in rows if r["claim"] == "longer_reduction"}
    assert {r["outcome"] for r in broken.values()} == {"failure"}
    detail = broken["aftereffect_size"]["forecast_detail"]
    assert detail.startswith("event: nutrient is not positive at 14 samples")
    yardstick = broken[scoring.RESPONSE]  # staying still comes closer than scaling
    assert yardstick["reference_detail"] == "RMS error of a constant output"
    sd = trained("A4").outputs["nutrient"].std()
    assert yardstick["reference"] / sd == pytest.approx(0.929, abs=1e-3)


def test_recovery_reports_a_horizon_that_ends_too_early():
    late = 1 + PULSE + _bump(100, 3, -0.4) * TAIL
    reading = scoring.recovery_time(_reference(late), OWN)
    assert reading.status == "censored" and reading.value is not None
    assert Reading(1.0).status == "complete"
