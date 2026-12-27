"""The submission check: public, complete, literal, and before any score."""

import json
import os

import numpy as np
import pytest

from autoformalism.benchmarks.expansion import consequences, scoring, submission
from autoformalism.benchmarks.expansion.submission import (
    FORMAT,
    Contract,
    check,
    check_file,
)
from autoformalism.benchmarks.expansion.systems import LAWS, SYSTEMS
from tests.expansion_runs import held

# ------------------------------------------------ the invented cases of the review
CLOCK = [float(i) for i in range(20)]
DIP = [0.99, 0.94, 0.9, 0.92, 0.98]
CORRECT = [1.0] * 3 + [2.0] * 3 + DIP + [1.0] * 9
REST = [1.0] * 20
CASES = {
    "correct": CORRECT,
    "shift_all_negative": [v - 5 for v in CORRECT],
    "wrong_initial": [21.0, *CORRECT[1:]],
    "mixed_bool": [True, *CORRECT[1:]],
    "separated_ties": [*CORRECT[:15], 0.9, *CORRECT[16:]],
}
OWN = {"dwell_knots": 3}
CLAIM = scoring.Claim(
    "transient",
    "Artificial transient",
    "e",
    "signal",
    (
        scoring.Component("size", "aftereffect_size"),
        scoring.Component("time", "aftereffect_time", unit="time", requires="size"),
        scoring.Component(
            "recovery", "recovery_time", unit="time", options=OWN, requires="size"
        ),
    ),
    control="other",
)


def _contract(domain="positive", channels=("signal",)):
    return Contract(
        dict.fromkeys(("e", "other"), np.array(CLOCK)),
        {k: dict.fromkeys(channels, 1.0) for k in ("e", "other")},
        dict.fromkeys(channels, domain),
    )


def _pair(curve, control=REST):
    return {
        "e": {"time": CLOCK, "targets": {"signal": curve}},
        "other": {"time": CLOCK, "targets": {"signal": control}},
    }


def _codes(found, event="e"):
    return [i.code for i in found.events[event].issues]


@pytest.mark.parametrize(
    ("name", "codes", "outcomes"),
    [
        ("correct", [], ("match", "match", "match", "match")),
        ("shift_all_negative", ["start", "domain"], ("failure",) * 4),
        ("wrong_initial", ["start"], ("failure",) * 4),
        ("mixed_bool", ["values"], ("failure",) * 4),
        # Same size, no unique time, and recovery only after the second excursion.
        ("separated_ties", [], ("match", "miss", "sign_only", "match")),
    ],
)
def test_the_five_invented_cases_of_the_review(name, codes, outcomes):
    """The reviewed version gave the three invalid curves four matches each."""
    found = check(_contract(), _pair(CASES[name]))
    assert _codes(found) == codes and _codes(found, "other") == []
    base = np.ones(20)
    truth = scoring.Trace(np.array(CLOCK), np.array(CORRECT), base, ((3, 6),), 1.0)
    rows = scoring.score(CLAIM, truth, found, base, 1.0)
    assert tuple(r["outcome"] for r in rows) == outcomes


# ------------------------------------------------------------------- single faults
@pytest.mark.parametrize(
    ("record", "status", "code", "words"),
    [
        (None, "invalid", "malformed", "not an object"),
        ({}, "invalid", "malformed", "time, targets"),
        ({"failed": "solver"}, "failed", "failed", "solver"),
        ({"failed": True}, "invalid", "malformed", "one reason"),
        ({"failed": " "}, "invalid", "malformed", "one reason"),
        ({"failed": "x", "targets": {}}, "invalid", "malformed", "one reason"),
        ({"time": CLOCK}, "invalid", "malformed", "time, targets"),
        ({"time": CLOCK, "targets": [REST]}, "invalid", "malformed", "object"),
        ({"time": CLOCK, "targets": {}}, "invalid", "channels", "is missing"),
        (
            {"time": CLOCK, "targets": {"signal": REST, "h1": REST}},
            "invalid",
            "channels",
            "h1 was not requested",
        ),
        (
            {"time": CLOCK[:-1], "targets": {"signal": REST}},
            "invalid",
            "clock",
            "19 values for 20 times",
        ),
        (
            {"time": [t + 1e-12 for t in CLOCK], "targets": {"signal": REST}},
            "invalid",
            "clock",
            "differs",
        ),
        (
            {"time": [False, *CLOCK[1:]], "targets": {"signal": REST}},
            "invalid",
            "clock",
            "bool",
        ),
        (
            {"time": CLOCK, "targets": {"signal": REST}, "model": "m1"},
            "invalid",
            "malformed",
            "optionally fallback",
        ),
        (
            {"time": CLOCK, "targets": {"signal": REST}, "fallback": 1},
            "invalid",
            "malformed",
            "Boolean",
        ),
    ],
)
def test_faults_of_the_record(record, status, code, words):
    found = check(_contract(), _pair(REST) | {"e": record})
    event = found.events["e"]
    assert (event.status, _codes(found)[0]) == (status, code)
    assert words in event.reason and not event.targets
    assert found.events["other"].valid


@pytest.mark.parametrize(
    ("values", "words"),
    [
        (REST[:-1], "19 values for 20 times"),
        (["1.0", *REST[1:]], "holds a str at sample 0"),
        ([*REST[:7], None, *REST[8:]], "holds a NoneType at sample 7"),
        ([*REST[:7], True, *REST[8:]], "holds a bool at sample 7"),
        ([*REST[:7], np.True_, *REST[8:]], "holds a bool"),
        ([REST], "holds a list"),
        ("signal", "not a list"),
        (np.ones(20, dtype=bool), "holds a bool"),
        ([*REST[:7], float("nan"), *REST[8:]], "not finite at 1 samples, first at 7"),
        ([*REST[:7], float("-inf"), *REST[8:]], "not finite"),
        ([*REST[:7], 10**400, *REST[8:]], "floating-point range"),
        ([np.timedelta64(1, "s")] * 20, "holds a timedelta64"),
        (np.zeros(20, dtype="datetime64[ns]"), "not a list"),
    ],
)
def test_values_are_plain_finite_numbers(values, words):
    found = check(_contract(), _pair(values))
    assert _codes(found) == ["values"] and words in found.events["e"].reason


def test_integers_and_numpy_numbers_are_numbers():
    for values in ([1] * 20, np.ones(20), np.ones(20, dtype=int), [np.float32(1)] * 20):
        assert check(_contract(), _pair(values)).events["e"].valid


# ----------------------------------------------------------------- physical faults
def test_the_constraint_is_literal_and_the_start_allows_rounding_only():
    low = [*REST[:9], 0.0, *REST[10:]]
    assert _codes(check(_contract("positive"), _pair(low))) == ["domain"]
    assert check(_contract("nonnegative"), _pair(low)).events["e"].valid
    below = [*REST[:9], -1e-15, *REST[10:]]
    assert _codes(check(_contract("nonnegative"), _pair(below))) == ["domain"]
    assert check(_contract("unspecified"), _pair(below)).events["e"].valid
    assert check(_contract(), _pair([1 + 1e-12, *REST[1:]])).events["e"].valid
    assert _codes(check(_contract(), _pair([1 + 1e-6, *REST[1:]]))) == ["start"]


def test_a_complete_but_impossible_curve_keeps_its_numbers_for_a_raw_error():
    found = check(_contract(), _pair(CASES["shift_all_negative"])).events["e"]
    assert found.status == "invalid"
    assert np.array_equal(found.targets["signal"], CASES["shift_all_negative"])
    assert "not positive at 20 samples, lowest -4.1" in found.reason
    broken = check(_contract(), _pair(CASES["mixed_bool"])).events["e"]
    assert not broken.targets


def test_one_bad_channel_or_control_spoils_the_whole_claim():
    channels = ("signal", "second")
    good = {"time": CLOCK, "targets": dict.fromkeys(channels, REST)}
    bad = {"time": CLOCK, "targets": {"signal": REST, "second": [-1.0] * 20}}
    found = check(_contract(channels=channels), {"e": good, "other": bad})
    assert found.events["e"].valid and not found.events["other"].valid
    base = np.ones(20)
    truth = scoring.Trace(np.array(CLOCK), np.array(CORRECT), base, ((3, 6),), 1.0)
    rows = scoring.score(CLAIM, truth, found, base + 0.5, 1.0)
    assert {r["outcome"] for r in rows} == {"failure"}
    assert rows[0]["forecast_detail"].startswith("control: second starts at -1")


# ------------------------------------------------------------ the whole submission
def test_missing_events_fail_alone_and_unknown_events_refuse_everything():
    lone = check(_contract(), {"e": _pair(REST)["e"]})
    assert lone.coverage() == {
        "requested": 2,
        "valid": 1,
        "invalid": 0,
        "failed": 0,
        "missing": 1,
        "fallback": 0,
    }
    for submitted in (_pair(REST) | {"f": _pair(REST)["e"]}, None, [1], "text"):
        found = check(_contract(), submitted)
        assert found.problems and found.coverage()["invalid"] == 2
        assert _codes(found) == ["submission"]


def test_a_file_names_its_format_and_packet_once(tmp_path):
    path = tmp_path / "s.json"
    document = {"format": FORMAT, "packet": "packet_a", "events": _pair(REST)}

    def judged(text):
        path.write_text(text)
        return check_file(_contract(), path, "packet_a")

    assert judged(json.dumps(document)).coverage()["valid"] == 2
    for change in ({"packet": "packet_b"}, {"format": "other"}, {"notes": "x"}):
        found = judged(json.dumps(document | change))
        assert found.coverage()["valid"] == 0 and found.problems
    twice = json.dumps(document)[:-1] + ', "events": {}}'
    assert "occurs twice" in judged(twice).problems[0]
    assert "unreadable" in judged("{").problems[0]
    assert "unreadable" in judged("[" * 100_000).problems[0]
    lost = _pair([*REST[:7], float("nan"), *REST[8:]])
    one = judged(json.dumps(document | {"events": lost}))
    assert [f.status for f in one.events.values()] == ["invalid", "valid"]
    assert check_file(_contract(), tmp_path / "none.json", "packet_a").problems
    # Python cannot read an integer this long; only its own event may suffer.
    text = json.dumps(document).replace("1.0, 1.0", "9" * 5000 + ", 1.0", 1)
    one = judged(text)
    assert [f.status for f in one.events.values()] == ["invalid", "valid"]
    assert "not finite" in one.events["e"].reason


def test_what_is_no_readable_file_is_a_refused_submission(tmp_path):
    folder, closed = tmp_path / "folder.json", tmp_path / "closed.json"
    folder.mkdir()
    closed.write_text("{}")
    closed.chmod(0)
    pipe = tmp_path / "pipe.json"
    os.mkfifo(pipe)  # reading it would wait for ever
    for path in (folder, closed, pipe, tmp_path / "none.json"):
        found = check_file(_contract(), path, "packet_a")
        assert found.problems and found.coverage()["invalid"] == 2
    closed.chmod(0o600)


def test_a_start_that_differs_late_is_shown_with_enough_digits():
    reason = check(_contract(), _pair([1 + 1e-8, *REST[1:]])).events["e"].reason
    assert reason == "signal starts at 1.00000001 instead of 1"


@pytest.mark.parametrize(
    ("clock", "start", "domain", "words"),
    [
        ([0.0, 0.0], {"signal": 1.0}, "positive", "must increase"),
        ([0.0, np.inf], {"signal": 1.0}, "positive", "must be finite"),
        ([[0.0], [1.0]], {"signal": 1.0}, "positive", "must be finite"),
        ([0.0, 1.0], {"other": 1.0}, "positive", "differ from the channels"),
        ([0.0, 1.0], {"signal": -1.0}, "positive", "is not valid"),
        ([0.0, 1.0], {"signal": 1.0}, "signed", "known value constraints"),
    ],
)
def test_a_faulty_request_stops_at_once(clock, start, domain, words):
    """Our own mistake must never be booked as a method's failure."""
    with pytest.raises(ValueError, match=words):
        Contract({"e": np.array(clock)}, {"e": start}, {"signal": domain})


def test_renaming_keeps_every_verdict():
    found = check(_contract(), _pair(CASES["wrong_initial"]))
    named = found.renamed({"e": "x", "other": "y"}, {"signal": "ADP"})
    assert named.events["x"].reason == "ADP starts at 21 instead of 1"
    assert set(named.events["y"].targets) == {"ADP"}
    with pytest.raises(ValueError, match="one to one"):
        found.renamed({"e": "x", "other": "x"}, {"signal": "ADP"})


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("key", SYSTEMS)
def test_every_true_curve_is_valid(key, law):
    """A constraint that the reference itself broke would fail every method."""
    system, run = SYSTEMS[key], held(key, law)
    outputs = system.measurable
    truth = {
        e: {"time": run.time, "targets": {k: run.output(k, e) for k in outputs}}
        for e in run.event_ids
    }
    needed = consequences.contract(system, run, run.event_ids, outputs)
    assert check(needed, truth).coverage()["valid"] == len(run.event_ids)


def test_the_check_uses_public_information_only():
    """Its module knows neither the reference runs nor the scoring definitions."""
    source = submission.__loader__.get_source(submission.__name__)
    for private in ("simulate", "holdout", "consequences", "scoring", "systems"):
        assert f"expansion.{private}" not in source
