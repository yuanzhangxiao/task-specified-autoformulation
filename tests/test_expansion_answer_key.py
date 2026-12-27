"""The answer key is checked as strictly as a submission, before anything is scored.

The faults are put into an invented study and then bound again with an honest digest, as
if the generator itself had written them. The digests alone would not notice them.
"""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.benchmarks.expansion import (
    accuracy,
    answer_key,
    grid,
    holdout,
    release,
)
from autoformalism.benchmarks.expansion.answer_key import KeyFault, clean_rows
from autoformalism.benchmarks.expansion.systems import SYSTEMS
from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.staged_topology import content_hash
from scripts.benchmark_expansion import evaluate, invented_example, package, study
from tests.expansion_runs import held, trained

CONDITIONS = {c.name: c for c in grid.load()}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("invented")
    invented_example.build(root)
    return root


@pytest.fixture
def tank(built):
    """Request, task, answers and roster of the invented tank, free to change."""
    design = json.loads((built / "design.json").read_text())
    name = next(k for k, v in design.items() if v["system"] == "tank")
    task = release.read_learner(built / "packets" / name).task
    values = (read_seal(built / k / f"{name}.json") for k in ("requests", "answers"))
    return {
        "request": next(values),
        "key": next(values),
        "task": task,
        "packet": name,
        "phase": "test",
        "roles": design[name]["roles"],
    }


def _verify(parts):
    named = {k: parts[k] for k in ("packet", "phase", "roles")}
    return answer_key.verify(parts["request"], parts["task"], parts["key"], **named)


def _answer(parts, event="test_low"):
    return next(a for a in parts["key"]["answers"] if a["event"] == event)


def test_a_good_key_keeps_the_order_of_the_request(tank):
    found = _verify(tank)
    assert list(found.answers) == [r["slot"] for r in tank["request"]["batch"]]
    assert set(found.names.values()) == set(tank["roles"])
    assert found.answers[_answer(tank)["slot"]].role == "forecast"
    assert np.array_equal(
        found.answers[_answer(tank)["slot"]].targets["level"],
        _answer(tank)["targets"]["level"],
    )


# ------------------------------------------------------------- faults in the answers
def _cut(parts):
    _answer(parts)["targets"]["level"] = _answer(parts)["targets"]["level"][:2]


def _repeat(parts):
    a = _answer(parts)
    flat = {k: [v[0]] * len(v) for k, v in a["targets"].items()}
    parts["key"]["answers"].append({**a, "targets": flat})


def _drop(parts):
    parts["key"]["answers"].remove(_answer(parts))


def _stranger(parts):
    parts["key"]["answers"].append(_answer(parts) | {"slot": "s", "event": "test_x"})


def _same_event(parts):
    _answer(parts, "test_inside")["event"] = "test_low"


def _swap_names(parts):
    a, b = _answer(parts, "test_inside"), _answer(parts, "control_rest")
    a["event"], b["event"] = "test_other", "control_other"


def _set(place, value):
    def change(parts):
        _answer(parts)["targets"]["level"][place] = value

    return change


def _channels(**targets):
    def change(parts):
        a = _answer(parts)
        a["targets"] = {
            k: a["targets"]["level"] if v is ... else v for k, v in targets.items()
        }

    return change


def _field(**values):
    return lambda parts: parts["key"].update(values)


def _lower(parts):
    a = _answer(parts)["targets"]
    a["level"] = [a["level"][0], *(v - 2.5 for v in a["level"][1:])]


FAULTS = {
    "short curve": (_cut, "level has 2 values for 41 times"),
    "slot twice": (_repeat, "answers slot [0-9a-f]+ 2 times"),
    "answer missing": (_drop, "no answer for slot .* no answer for event test_low"),
    "unknown slot": (_stranger, "unknown slot s; answers the unknown event test_x"),
    "event twice": (_same_event, "event test_low 2 times; has no answer for event"),
    "other names": (_swap_names, "unknown event test_other"),
    "text": (_set(7, "1.0"), "holds a str at sample 7"),
    "truth value": (_set(7, True), "holds a bool at sample 7"),
    "not a number": (_set(7, float("nan")), "not finite at 1 samples"),
    "null": (_set(7, None), "holds a NoneType"),
    "other start": (_set(0, 2.5), "starts at 2.5 instead of 2"),
    "start beside the request": (_set(0, 2 + 1e-12), "level starts beside the request"),
    "impossible value": (_lower, "is not positive"),
    "further channel": (_channels(level=..., other=...), "other was not requested"),
    "other channel": (_channels(depth=...), "depth was not requested; level is miss"),
    "no curve": (_channels(level=2.0), "is not a list of numbers"),
    "other packet": (_field(packet="packet_0"), "names packet packet_0"),
    "other phase": (
        _field(phase="validation"),
        "is for phase validation, not for test",
    ),
    "further field": (_field(note="x"), "holds exactly a packet, a phase and answers"),
    "not a list": (_field(answers={}), "needs a slot, an event name and targets"),
    "bare list": (_field(answers=[1]), "needs a slot, an event name and targets"),
    "blank name": (
        lambda parts: _answer(parts).update(event=" "),
        "needs a slot, an event name and targets",
    ),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_a_faulty_key_is_refused_with_a_diagnostic(tank, fault):
    change, words = FAULTS[fault]
    change(tank)
    with pytest.raises(KeyFault, match=words) as stop:
        _verify(tank)
    assert str(stop.value).startswith(tank["packet"])


@pytest.mark.parametrize("fault", ["short curve", "slot twice", "other phase"])
def test_a_fault_with_an_honest_digest_stops_the_whole_score(built, tmp_path, fault):
    """The reviewed version scored the first two, 0.120 and 0.149 instead of 0.070."""
    root = _copied(built, tmp_path)
    name = _bind(root, "tank", "answers", lambda key: FAULTS[fault][0]({"key": key}))
    with pytest.raises(KeyFault, match=name):
        evaluate.study_records(root)
    with pytest.raises(KeyFault):
        evaluate.score(root, tmp_path / "out")
    assert not (tmp_path / "out").exists()  # no partial result


def _copied(built, tmp_path):
    root = tmp_path / "study"
    for path in built.rglob("*"):
        if path.is_file():
            target = root / path.relative_to(built)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    return root


def _bind(root, system, kind, change):
    """Change one custodian file and write its new digest into the design file."""
    design = json.loads((root / "design.json").read_text())
    name = next(k for k, v in design.items() if v["system"] == system)
    path = root / kind / f"{name}.json"
    value = read_seal(path)
    change(value)
    path.unlink()
    seal(path, value)
    design[name]["sha256"][kind] = content_sha256(value)
    (root / "design.json").write_text(json.dumps(design))
    return name


def test_a_change_without_a_new_digest_is_noticed_as_such(built, tmp_path):
    root = _copied(built, tmp_path)
    before = (root / "design.json").read_text()
    _bind(root, "tank", "answers", lambda key: _set(25, 1.23)({"key": key}))
    assert evaluate.study_records(root)  # a well-formed key with an honest digest
    (root / "design.json").write_text(before)
    with pytest.raises(KeyFault, match="answers file is not the one in the design"):
        evaluate.study_records(root)


# ------------------------------------------------------ faults in request and roster
def _slots(parts):
    """Give an edited request valid slots again, as a faulty generator would."""
    for i, r in enumerate(parts["request"]["batch"]):
        slot = content_hash([parts["packet"], i, r["schedule"]])
        for a in parts["key"]["answers"]:
            a["slot"] = slot if a["slot"] == r["slot"] else a["slot"]
        r["slot"] = slot


def test_a_request_is_bound_to_its_schedules(tank):
    edited = copy.deepcopy(tank)
    edited["request"]["batch"][1]["schedule"]["inputs"]["inflow"][5] += 1e-9
    with pytest.raises(KeyFault, match="slot 1 does not belong to its schedule"):
        _verify(edited)
    _slots(edited)
    assert _verify(edited)
    moved = copy.deepcopy(tank)
    moved["request"]["batch"].reverse()
    with pytest.raises(KeyFault, match="slot 0 does not belong"):
        _verify(moved)
    twice = copy.deepcopy(tank)
    twice["request"]["batch"].append(twice["request"]["batch"][0])
    with pytest.raises(KeyFault, match="requested twice"):
        _verify(twice)


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (lambda s: s["inputs"].update(other=s["inputs"]["inflow"]), "other inputs"),
        (lambda s: s["inputs"].pop("inflow"), "other inputs"),
        (lambda s: s["inputs"]["inflow"].pop(), "inflow has 40 values for 41 times"),
        (lambda s: s["inputs"]["inflow"].__setitem__(3, "1"), "holds a str"),
        (lambda s: s["auxiliaries"].update(x=[1.0] * 41), "other auxiliaries"),
        (lambda s: s["covariates"].update(weight=1.0), "other covariates"),
        (lambda s: s["initial"].update(level=-1.0), "start of level is not valid"),
        (lambda s: s["time"].__setitem__(3, 0.0), "must increase"),
        (lambda s: s.pop("inputs"), "holds other fields than a schedule"),
        (lambda s: s.update(event="test_low"), "holds other fields than a schedule"),
        (lambda s: s.update(time=[str(t) for t in s["time"]]), "clock holds a str"),
        (lambda s: s["time"].__setitem__(0, False), "the clock holds a bool"),
        (lambda s: s["initial"].update(level=True), "a start holds a bool"),
        (lambda s: s["initial"].update(level="2.0"), "a start holds a str"),
        (lambda s: s.update(time=[10 * t for t in s["time"]]), None),
    ],
)
def test_a_faulty_request_is_the_custodians_mistake(tank, change, words):
    change(tank["request"]["batch"][0]["schedule"])
    _slots(tank)
    if words is None:  # well formed on its own; the packet has another clock
        assert _verify(tank)
        return
    with pytest.raises(KeyFault, match=words):
        _verify(tank)


@pytest.mark.parametrize(
    "extra", [{"phase": "test"}, {"roles": {}}, {"answers": []}, {"note": ""}]
)
def test_a_request_holds_nothing_private(tank, extra):
    tank["request"].update(extra)
    with pytest.raises(KeyFault, match="holds exactly a packet and a batch"):
        _verify(tank)
    tank["request"] = {k: tank["request"][k] for k in ("packet", "batch")}
    tank["request"]["batch"][0]["event"] = "test_low"
    with pytest.raises(KeyFault, match="other fields than a schedule"):
        _verify(tank)


def test_a_request_for_another_packet_is_refused(tank):
    tank["packet"] = "packet_0"
    with pytest.raises(KeyFault, match="the request names packet"):
        _verify(tank)


@pytest.mark.parametrize(
    ("roles", "words"),
    [
        ({"test_low": "scored"}, "needs one of the roles"),
        ({"control_rest": None}, "needs one of the roles"),
        ({"test_later": "forecast"}, "no answer for event test_later"),
    ],
)
def test_every_event_has_one_declared_role(tank, roles, words):
    tank["roles"] = tank["roles"] | roles
    with pytest.raises(KeyFault, match=words):
        _verify(tank)


def test_a_roster_without_a_forecast_event_is_refused(tank):
    tank["roles"] = dict.fromkeys(tank["roles"], "control")
    with pytest.raises(KeyFault, match="no event to score"):
        _verify(tank)
    tank["roles"] = list(tank["roles"])
    with pytest.raises(KeyFault, match="needs one of the roles"):
        _verify(tank)


# ------------------------------------------------------------- the clean scale source
def _packet(name, key="A1", law="canonical"):
    return package.learner_packet(CONDITIONS[name], trained(key, law), 3)


CLEAN = "A1_canonical_named_hard"


@pytest.mark.parametrize("name", [CLEAN, f"{CLEAN}_p05_r0", f"{CLEAN}_s2"])
def test_the_clean_source_of_every_presentation_is_accepted(name):
    clean = _packet(CLEAN)
    assert clean_rows(_packet(name), clean) == clean.train["rows"]


@pytest.mark.parametrize(
    ("name", "source", "words"),
    [
        (CLEAN, f"{CLEAN}_p05_r0", "noisy or thinned"),
        (f"{CLEAN}_p05_r0", f"{CLEAN}_p05_r0", "noisy or thinned"),
        (f"{CLEAN}_s2", f"{CLEAN}_s2", "noisy or thinned"),
        (CLEAN, "A1_canonical_anonymous_hard", "another task"),
        (CLEAN, "A1_canonical_named_easy", "another task"),
    ],
)
def test_another_presentation_is_no_clean_source(name, source, words):
    with pytest.raises(KeyFault, match=words):
        clean_rows(_packet(name), _packet(source))


def test_the_other_law_of_the_same_system_is_no_clean_source():
    """Same prompt, task, events, inputs and starts; only the readings tell."""
    other = _packet("A1_changed_anonymous_hard", law="changed")
    mine = _packet("A1_canonical_anonymous_hard")
    with pytest.raises(KeyFault, match="other readings of v01"):
        clean_rows(mine, other)
    noisy = CONDITIONS["A1_canonical_anonymous_hard"]
    noisy = package.learner_packet(replace(noisy, percent=5), trained("A1"), 3)
    assert clean_rows(noisy, mine)
    with pytest.raises(KeyFault, match="declared noise scale of v01"):
        clean_rows(noisy, other)


def test_other_fitting_events_or_starts_are_no_clean_source():
    clean = _packet(CLEAN)

    def edited(change):
        train = copy.deepcopy(clean.train)
        change(train["rows"])
        return replace(clean, train=train)

    for change, words in (
        (lambda rows: rows.pop(), "other fitting events"),
        (lambda rows: rows[0].update(trajectory_id="train_99"), "other fitting events"),
        (lambda rows: rows[0]["time"].__setitem__(1, 0.1), "other fitting events"),
        (
            lambda rows: rows[0]["external_inputs"]["F6P_supply"].__setitem__(4, 0.0),
            "other fitting events",
        ),
        (lambda rows: rows[0]["targets"]["ADP"].__setitem__(0, 0.9), "other starts"),
        (lambda rows: rows[0]["targets"]["ADP"].__setitem__(4, 0.9), "other readings"),
    ):
        with pytest.raises(KeyFault, match=words):
            clean_rows(clean, edited(change))


# ------------------------------------------------------- the packet that sets the scale
def _packet_with(monkeypatch, tmp_path, change):
    """An invented study whose generator wrote a faulty but honestly sealed packet."""
    real = invented_example.packet

    def faulty(system):
        packet = real(system)
        if "level" in system["outputs"]:
            change(packet.train["rows"])
            packet.train["fingerprint"] = content_sha256(packet.train["rows"])
        return packet

    monkeypatch.setattr(invented_example, "packet", faulty)
    invented_example.build(tmp_path)
    return tmp_path


def _reading(value):
    return lambda rows: rows[1]["targets"]["level"].__setitem__(20, value)


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (lambda rows: rows[1]["targets"].update(level=[2.0, 3.0]), "unusable packet"),
        (lambda rows: rows.append(copy.deepcopy(rows[1])), "unusable packet"),
        (_reading(-50.0), "clean training event train_02: level is not positive"),
        (_reading(1e200), "no finite scale"),
    ],
)
def test_faulty_training_rows_stop_the_score(monkeypatch, tmp_path, change, words):
    """Every primary packet is its own clean source, so nothing else would notice."""
    if words == "no finite scale":  # the builder itself refuses it already
        with pytest.raises(ValueError, match=words):
            _packet_with(monkeypatch, tmp_path, change)
        return
    root = _packet_with(monkeypatch, tmp_path, change)
    with pytest.raises(KeyFault, match=words):
        study.load(root)


# --------------------------------------------------------- answers of one system only
def _swapped(a, b):
    def change(key):
        x, y = (next(r for r in key["answers"] if r["event"] == e) for e in (a, b))
        x["targets"], y["targets"] = y["targets"], x["targets"]

    return change


@pytest.mark.parametrize(
    "pair", [("test_low", "test_new_command"), ("test_new_command", "control_rest")]
)
def test_exchanged_curves_are_noticed_although_both_are_plausible(
    built, tmp_path, pair
):
    root = _copied(built, tmp_path)
    _bind(root, "tank", "answers", _swapped(*pair))
    with pytest.raises(KeyFault, match="have the same history up to knot"):
        study.load(root)


def _own_study(tmp_path, answers_of):
    """A8 with the packet of the canonical law and the answers of any law."""
    system, rows = SYSTEMS["A8"], holdout.development(SYSTEMS["A8"])
    packet = _packet("A8_canonical_named_hard", "A8")
    folder = release.write_learner(tmp_path / "packets", packet)
    ask, key = package.future_requests(
        system, held("A8", answers_of), rows, "test", "hard", "named", folder.name
    )
    entry = study.enter(
        tmp_path,
        system="A8",
        family=system.family,
        primary=system.hard,
        clean_packet=folder.name,
        roles=package.roles(rows, "test"),
        request=ask,
        answers=key,
    )
    study.register(tmp_path, {folder.name: entry}, ["model"])
    return tmp_path


def test_answers_of_the_other_law_do_not_fit_the_packet(tmp_path):
    """The exact canonical law would have scored 0.40 against them."""
    assert study.load(_own_study(tmp_path / "a", "canonical"))
    with pytest.raises(KeyFault, match=r"training event .* have the same history"):
        study.load(_own_study(tmp_path / "b", "changed"))


def test_one_schedule_cannot_have_two_truths_and_the_clock_is_the_packets(tank):
    found, rows = _verify(tank), _packet_rows("tank")
    scales = {"level": 1.0}
    answer_key.one_system(found, rows, scales)
    slot = _answer(tank, "test_inside")["slot"]
    again = replace(
        found.answers[slot],
        event="test_again",
        targets={"level": found.answers[slot].targets["level"] * 1.01},
    )
    shifted = again.targets["level"]
    shifted[0] = found.answers[slot].targets["level"][0]
    twice = replace(found, answers=dict(found.answers) | {"another": again})
    with pytest.raises(KeyFault, match=r"test_again and .* have the same history"):
        answer_key.one_system(twice, rows, scales)
    late = [r | {"time": [10 * t for t in r["time"]]} for r in rows]
    with pytest.raises(KeyFault, match="another clock than its packet"):
        answer_key.one_system(found, late, scales)


@pytest.mark.parametrize("change", [lambda y: 1000 * y, lambda y: y + 1e200])
def test_an_answer_in_other_units_is_noticed(tank, change):
    """After the shared history ends, nothing else compares it with the packet."""
    found, rows = _verify(tank), _packet_rows("tank")
    slot = _answer(tank, "test_low")["slot"]
    y = found.answers[slot].targets["level"]
    late = np.arange(len(y)) > 20
    broken = replace(
        found.answers[slot], targets={"level": np.where(late, change(y), y)}
    )
    with pytest.raises(KeyFault, match="test_low is implausible in level"):
        answer_key.one_system(
            replace(found, answers=dict(found.answers) | {slot: broken}),
            rows,
            accuracy.Fitting.from_rows(rows).scales,
        )


def _packet_rows(name):
    return invented_example.packet(invented_example.SYSTEMS[name]).train["rows"]


# --------------------------------------------------------------- names that occur twice
def test_a_name_that_occurs_twice_is_refused_in_every_custodian_file(built, tmp_path):
    root = _copied(built, tmp_path)
    design = json.loads((root / "design.json").read_text())
    name = next(k for k, v in design.items() if v["system"] == "tank")
    for path, words in (
        (root / "design.json", "unreadable design file"),
        (root / "protocol.json", "the protocol file is unreadable"),
        (root / "answers" / f"{name}.json", "the answers file is unreadable"),
        (root / "requests" / f"{name}.json", "the requests file is unreadable"),
        (root / "claims" / f"{name}.json", "the claims file is unreadable"),
        (root / "packets" / name / "task.json", "unusable packet"),
    ):
        before = path.read_text()
        first = next(iter(json.loads(before)))
        path.write_text(before.rstrip()[:-1] + f', "{first}": 1, "{first}": 2}}')
        with pytest.raises(KeyFault, match=f"{words}: a name occurs twice"):
            study.load(root)
        path.write_text(before)
    assert study.load(root)


# --------------------------------------------------------------- the scorer's own door
def test_the_error_scorer_takes_a_checked_key_only(tank):
    key = _verify(tank)
    nothing = evaluate.check(key.contract, {})
    scales = accuracy.Fitting({"level": 1.0}, accuracy.Reach({"level": (0, 9)}, {}))
    with pytest.raises(TypeError, match="check the answer key"):
        accuracy.system_records("s", tank["key"], nothing, scales, ["level"])
    for primary in ([], ["depth"], ["level", "level"]):
        with pytest.raises(KeyFault, match="shared outputs"):
            accuracy.system_records("s", key, nothing, scales, primary)
    other = replace(scales, scales={"depth": 1.0})
    with pytest.raises(KeyFault, match="other outputs"):
        accuracy.system_records("s", key, nothing, other, ["level"])


def test_the_study_module_never_books_its_own_fault_as_a_failure(built, tmp_path):
    """A key without its file, or with a broken seal, stops the score as well."""
    root = _copied(built, tmp_path)
    name = _bind(root, "tank", "answers", lambda key: None)
    path = root / "answers" / f"{name}.json"
    broken = json.loads(path.read_text())
    broken["value"]["answers"][0]["targets"]["level"][3] = 9.0
    path.write_text(json.dumps(broken))
    with pytest.raises(KeyFault, match="the answers file is unreadable"):
        study.load(root)
    path.unlink()
    with pytest.raises(KeyFault, match="does not hold exactly the listed packets"):
        study.load(root)
