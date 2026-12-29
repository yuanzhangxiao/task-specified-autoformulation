"""A whole study: files that belong together, both kinds of score, and a safe repeat."""

import csv
import json
import os
import shutil
from contextlib import suppress
from hashlib import sha256

import numpy as np
import pytest

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.benchmarks.expansion import consequences, holdout, scoring
from autoformalism.benchmarks.expansion.answer_key import KeyFault
from autoformalism.benchmarks.expansion.submission import FORMAT
from autoformalism.benchmarks.expansion.systems import SYSTEMS
from autoformalism.fitting.public_fitting import content_sha256
from scripts.benchmark_expansion import (
    custodian,
    evaluate,
    invented_example,
    lock_schedules,
    provenance,
    study,
)

FINAL_TEST = {
    "purpose": study.FINAL,
    "announcement_sha256": "a" * 64,
    "commitment_sha256": "c" * 64,
    "drawn_from": {"round": 14_000_000, "time": "2024-12-21T17:49:24Z"},
}


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    root = tmp_path_factory.mktemp("example")
    digest = invented_example.build(root)
    evaluate.score(root, root / "results", digest)
    return root


@pytest.fixture
def root(example, tmp_path):
    shutil.copytree(example, tmp_path / "study")
    shutil.rmtree(tmp_path / "study" / "results")
    (tmp_path / "study" / evaluate.SCORED).unlink()
    return tmp_path / "study"


def _design(root):
    return json.loads((root / "design.json").read_text())


def _named(root, system):
    return next(k for k, v in _design(root).items() if v["system"] == system)


def _redesign(root, change):
    design = _design(root)
    change(design)
    (root / "design.json").write_text(json.dumps(design))


def _restudy(root, change):
    """Change the protocol file and bind it with an honest digest."""
    value = study.protocol(root)
    change(value)
    (root / "protocol.json").unlink()
    seal(root / "protocol.json", value)
    digest = content_sha256(value)

    def bind(design):
        for entry in design.values():
            entry["sha256"]["protocol"] = digest

    _redesign(root, bind)


def _enroll(root, *names):
    """Register further methods, as if they had been on the roster from the start."""
    _restudy(root, lambda v: v.update(methods=sorted([*v["methods"], *names])))


def _rows(folder, name):
    with (folder / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


# ------------------------------------------------------------------- the design file
def _entry(**values):
    return lambda design: next(iter(design.values())).update(values)


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (lambda d: d.clear(), "lists no packet"),
        (_entry(note="x"), "a design entry holds exactly"),
        (lambda d: next(iter(d.values())).pop("roles"), "a design entry holds exactly"),
        (_entry(system="rod"), "one packet per system"),
        (_entry(phase="validation"), "one phase"),
        (_entry(clean_packet="packet_0"), "packets/ does not hold exactly"),
        (_entry(primary=[]), "shared outputs are not its targets"),
        (_entry(primary=["depth"]), "shared outputs are not its targets"),
        (_entry(sha256={}), "needs a digest of"),
        (_entry(upper_bounds={"depth": 1.0}), "an upper bound belongs to no target"),
        (_entry(upper_bounds={"level": True}), "an upper bound is a finite number"),
        (_entry(upper_bounds={"level": "1"}), "an upper bound is a finite number"),
        (_entry(upper_bounds={"level": 10**400}), "malformed custodian file"),
        (lambda d: d.popitem(), "does not hold exactly the listed packets"),
    ],
)
def test_a_roster_that_does_not_fit_its_files_is_refused(root, change, words):
    _redesign(root, change)
    with pytest.raises(KeyFault, match=words):
        study.load(root)


def test_the_published_digest_covers_roles_sources_and_answers(root):
    _, digest = study.load(root)
    assert study.load(root, digest)
    for change in (
        lambda d: d[_named(root, "tank")]["roles"].update(test_low="challenge"),
        lambda d: d[_named(root, "rod")].update(primary=["front"]),
    ):
        before = (root / "design.json").read_text()
        _redesign(root, change)
        assert study.load(root)  # consistent in itself, but not what was published
        with pytest.raises(KeyFault, match="differs from its published digest"):
            study.load(root, digest)
        (root / "design.json").write_text(before)


@pytest.mark.parametrize("wrong", [None, [], {}, "", 0, 1.5, True, [None], {"a": 1}])
@pytest.mark.parametrize("field", sorted(study.ENTRY))
def test_no_type_in_the_design_file_escapes_the_check(root, field, wrong):
    """Nothing but a fault of ours may come out, whatever the file holds."""
    _redesign(root, _entry(**{field: wrong}))
    if (field, wrong) == ("upper_bounds", {}):  # most outputs have none
        assert study.load(root)
        return
    with pytest.raises(KeyFault):
        study.load(root)


@pytest.mark.parametrize("name", ["design.json", "protocol.json", "received.json"])
def test_a_file_with_endless_brackets_is_a_fault_and_no_crash(root, tmp_path, name):
    (root / name).write_text("[" * 50_000 + "]" * 50_000)
    with pytest.raises(KeyFault, match="unreadable"):
        evaluate.score(root, tmp_path / "out")


def test_malformed_custodian_files_never_raise_anything_else(root):
    """A small fuzz: every field of the sealed files replaced by odd values."""
    name = _named(root, "rod")

    def places(value, path=()):
        yield path
        items = value.items() if isinstance(value, dict) else ()
        if isinstance(value, list):
            items = list(enumerate(value))[:2]
        for k, v in items:
            yield from places(v, (*path, k))

    odd, tried = (None, [], {}, "x", True, -1), 0
    for kind in study.SEALED:
        file = root / kind / f"{name}.json"
        before, design = file.read_text(), (root / "design.json").read_text()
        found = list(places(read_seal(file)))[1:]
        for i, path in enumerate(found):
            value = json.loads(before)["value"]
            at = value
            for k in path[:-1]:
                at = at[k]
            if at[path[-1]] == odd[i % len(odd)]:
                continue
            at[path[-1]] = odd[i % len(odd)]
            file.unlink()
            seal(file, value)
            _redesign(
                root,
                lambda d, k=kind, v=value: d[name]["sha256"].update(
                    {k: content_sha256(v)}
                ),
            )
            tried += 1
            with suppress(KeyFault):
                study.load(root)
        file.write_text(before)
        (root / "design.json").write_text(design)
    assert tried > 100 and study.load(root)


@pytest.mark.parametrize("kind", ["requests", "answers", "claims", "packets"])
def test_unlisted_files_are_refused_and_system_files_ignored(root, kind):
    (root / kind / ".DS_Store").write_text("x")
    assert study.load(root)
    (root / kind / "packet_0.json").write_text("{}")
    with pytest.raises(KeyFault, match=f"{kind}/ does not hold exactly.*packet_0"):
        study.load(root)


def test_a_missing_or_unreadable_design_or_packet_is_refused(root, tmp_path):
    with pytest.raises(KeyFault, match="unreadable design file"):
        study.load(tmp_path)
    path = root / "packets" / _named(root, "tank") / "proposer_prompt.txt"
    path.write_text(path.read_text() + "x")
    with pytest.raises(KeyFault, match="unusable packet"):
        study.load(root)


# ------------------------------------------------------------------------ the claims
def _claim(root, system, change):
    """Change the claims file of one system and bind it with an honest digest."""
    name = _named(root, system)
    path = root / "claims" / f"{name}.json"
    value = read_seal(path)
    change(value)
    path.unlink()
    seal(path, value)
    _redesign(root, lambda d: d[name]["sha256"].update(claims=content_sha256(value)))


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (lambda c: c.update(event="test_x"), "faulty: 'test_x'"),
        (lambda c: c.update(event="control_rest"), "compares a forecast or challenge"),
        (lambda c: c.update(control="test_inside"), "with a control"),
        (lambda c: c.update(output="depth"), "faulty: 'depth'"),
        (lambda c: c["yardstick"].pop(), "not a complete curve"),
        (
            lambda c: c.update(yardstick=[str(v) for v in c["yardstick"]]),
            "not a complete curve",
        ),
        (lambda c: c["yardstick"].__setitem__(3, True), "not a complete curve"),
        (
            lambda c: c["components"][0].update(requires=None),
            "a name has to be a text",
        ),
        (lambda c: c["components"][0].update(measure="best"), "unknown measure 'best'"),
        (lambda c: c["components"][0].update(rule="shares"), "unknown rule 'shares'"),
        (lambda c: c["components"][0].update(unit="sd"), "unknown unit 'sd'"),
        (
            lambda c: c["components"][1]["options"].update(base_line="control"),
            "unknown option 'base_line'",
        ),
        (
            lambda c: c["components"][0]["options"].update(window_knots=[None, 30]),
            "window_knots cannot be",
        ),
        (
            lambda c: c["components"][0]["options"].update(window_knots=[30, 24]),
            "window_knots cannot be",
        ),
        (
            lambda c: c["components"][0]["options"].update(window_knots=[24, 55]),
            "component fall: its window ends at knot 55 of a run with 41 knots",
        ),
        (
            lambda c: c["components"][0]["options"].update(window_knots=[45, 52]),
            "component fall: its window ends at knot 52 of a run with 41 knots",
        ),
        (
            lambda c: c["components"][1]["options"].update(window_knots=[3, 30]),
            "component contrast_with_control: its window starts at knot 3, before",
        ),
        (
            lambda c: c["components"][0]["options"].update(baseline="old"),
            "baseline cannot be 'old'",
        ),
        (lambda c: c.update(claim=None), "needs a name"),
        (lambda c: c["components"][0].update(negligible=-1.0), "negligible size"),
        (lambda c: c["components"][0].update(negligible=True), "negligible size"),
        (lambda c: c["components"][0].update(negligible=10**400), "negligible size"),
        (lambda c: c["components"][0].update(negligible=30.0), "negligible size"),
        (
            lambda c: c["components"][1].update(component="fall"),
            "its components need distinct names",
        ),
        (
            lambda c: c["components"][0].update(component=scoring.RESPONSE),
            "its components need distinct names",
        ),
        (
            lambda c: c["components"][0].update(requires="contrast_with_control"),
            "requires no earlier part",
        ),
        (lambda c: c.update(components=[]), "its components need distinct names"),
        (lambda c: c.update(withheld=None), "withheld is either true or false"),
        (lambda c: c.update(withheld="false"), "withheld is either true or false"),
        (lambda c: c.pop("components"), "faulty: 'components'"),
        (lambda c: c["reference_status"].update(fall="weak"), "changed their status"),
        (lambda c: c.update(event="test_new_start"), "differ in their clock or start"),
        (lambda c: c.update(yardstick=[0.0] * 41), None),
    ],
)
def test_a_faulty_claim_stops_the_score(root, change, words):
    _claim(root, "tank", lambda value: change(value["claims"][0]))
    if words is None:  # a poor yardstick is a choice, not a fault
        assert study.load(root)
        return
    with pytest.raises(KeyFault, match=words):
        study.load(root)


def test_a_claim_that_is_listed_twice_does_not_count_twice(root):
    _claim(root, "tank", lambda value: value["claims"].append(value["claims"][0]))
    with pytest.raises(KeyFault, match="a claim is listed twice"):
        study.load(root)


@pytest.mark.parametrize("claims", ["", {}, None])
def test_the_claims_are_a_list(root, claims):
    _claim(root, "tank", lambda value: value.update(claims=claims))
    with pytest.raises(KeyFault, match="needs a list of claims"):
        study.load(root)


def test_the_claims_file_names_its_packet_and_time_scale(root):
    for change in ({"packet": "packet_0"}, {"time_scale": 0.0}, {"time_scale": None}):
        _claim(root, "rod", lambda value, c=change: value.update(c))
        with pytest.raises(KeyFault, match="needs its packet and a time scale"):
            study.load(root)
        back = {"packet": _named(root, "rod"), "time_scale": 1.0}
        _claim(root, "rod", lambda value, b=back: value.update(b))
        assert study.load(root)


@pytest.mark.parametrize("key", SYSTEMS)
def test_every_claim_survives_its_private_file(key):
    for claim in consequences.claims(SYSTEMS[key]):
        record = json.loads(json.dumps(consequences.as_json(claim)))
        again = json.loads(
            json.dumps(consequences.as_json(consequences.from_json(record)))
        )
        assert again == record


# ------------------------------------------------------------- two scores, one lost run
def test_coverage_is_reported_by_role_and_a_lost_control_fails_its_claims(example):
    """The mean error may stay; every claim that needs the lost run has to fail."""
    folder = example / "results"
    counts = {
        (r["method"], r["system"], r["events"]): (int(r["requested"]), int(r["valid"]))
        for r in _rows(folder, "coverage")
    }
    assert counts["lost_control", "rod", "all requests"] == (6, 5)
    assert counts["lost_control", "rod", "forecast events"] == (4, 4)
    assert counts["lost_control", "rod", "challenges"] == (1, 1)
    assert counts["lost_control", "rod", "mandatory controls"] == (1, 0)
    assert counts["lost_control", "all systems", "mandatory controls"] == (2, 1)
    result = json.loads((folder / "scores.json").read_text())
    outcomes = {
        (r["system"], r["claim"]): set() for r in result["consequences"]["model"]
    }
    for r in result["consequences"]["lost_control"]:
        outcomes[r["system"], r["claim"]].add((r["outcome"], r["forecast_detail"]))
    lost = {("failure", "control: no forecast was submitted")}
    assert outcomes["rod", "stored_heat"] == outcomes["rod", "conduction"] == lost
    assert outcomes["tank", "lower_level"] == {("match", "")}
    whole = {
        (r["method"], r["kind"]): r
        for r in _rows(folder, "consequences")
        if r["system"] == "all systems"
    }
    for kind in evaluate.KINDS:
        assert whole["lost_control", kind]["planned"] == whole["model", kind]["planned"]
        assert int(whole["lost_control", kind]["failure"]) >= 1
        assert whole["constant", kind]["match"] == "0"


def test_huge_numbers_fail_and_do_not_stop_the_other_methods(root, tmp_path):
    """Finite, positive and with the right start, but every reading overflows."""
    for name, entry in _design(root).items():
        request = read_seal(root / "requests" / f"{name}.json")
        events = {}
        for r in request["batch"]:
            size, targets = len(r["schedule"]["time"]), {}
            for i, (k, start) in enumerate(r["schedule"]["initial"].items()):
                sign = -1 if i or entry["system"] == "rod" else 1
                wild = np.where(np.arange(size) % 3 > 0, sign * 1.7e308, 1.0)
                targets[k] = [start, *wild[1:].tolist()]
            events[r["slot"]] = {"time": r["schedule"]["time"], "targets": targets}
        path = root / "submissions" / "wild" / f"{name}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            json.dumps({"format": FORMAT, "packet": name, "events": events})
        )
    _enroll(root, "wild")
    rows = evaluate.score(root, tmp_path / "out")
    whole = {r["method"]: r for r in rows if r["system"] == "all systems"}
    assert whole["wild"]["all_valid"] == 11 and whole["wild"]["nmse"] == np.inf
    assert whole["model"]["nmse"] == pytest.approx(0.0413992381639)
    result = json.loads((tmp_path / "out" / "scores.json").read_text())
    assert {r["outcome"] for r in result["consequences"]["wild"]} == {"miss"}


def test_a_curve_that_never_moves_is_counted(example):
    """A program that holds the start after a failure may forget to say so."""
    counted = {
        (r["method"], r["system"], r["events"]): int(r["valid_but_constant"])
        for r in _rows(example / "results", "coverage")
    }
    assert counted["constant", "all systems", "all requests"] == 11
    assert counted["constant", "rod", "challenges"] == 1
    moving = {k: v for k, v in counted.items() if k[0] == "model" and v}
    assert all("controls" in k[2] or "all" in k[2] for k in moving)
    assert counted["model", "all systems", "forecast events"] == 0


def test_a_challenge_at_the_wrong_level_is_visible_in_the_tables(root, tmp_path):
    """Claims read the response from the run's own level, so they do not see it."""
    name = _named(root, "rod")
    folder = root / "submissions" / "model"
    document = json.loads((folder / f"{name}.json").read_text())
    slots = {
        a["event"]: a["slot"]
        for a in read_seal(root / "answers" / f"{name}.json")["answers"]
    }
    for event in ("challenge_two_pulses", "control_rest"):
        targets = document["events"][slots[event]]["targets"]
        for k, y in targets.items():
            targets[k] = [y[0], *(v + 5 for v in y[1:])]
    (folder / f"{name}.json").write_text(json.dumps(document))
    rows = evaluate.score(root, tmp_path / "out")
    row = next(r for r in rows if (r["method"], r["system"]) == ("model", "rod"))
    assert row["nmse"] == pytest.approx(0.0124529574606)  # unchanged
    found = {
        (r["method"], r["system"], r["events"]): r
        for r in _rows(tmp_path / "out", "coverage")
    }
    for group in ("challenges", "mandatory controls"):
        assert float(found["model", "rod", group]["nmse"]) > 50
        assert float(found["model_with_failure", "rod", group]["nmse"]) < 0.1
    assert found["model", "rod", "all requests"]["nmse"] == ""
    levels = {
        (r["method"], r["system"], r["kind"]): r["largest_level_error_sd"]
        for r in _rows(tmp_path / "out", "consequences")
    }
    assert float(levels["model", "rod", "withheld feature"]) > 5
    assert float(levels["model_with_failure", "rod", "withheld feature"]) < 0.1


def test_a_hand_in_that_is_no_file_fails_alone(root, tmp_path):
    name = _named(root, "tank")
    for method, make in (
        ("folder", lambda p: p.mkdir()),
        ("closed", lambda p: (p.write_text("{}"), p.chmod(0))),
        ("pipe", os.mkfifo),
        ("upper", lambda p: p.with_name(p.name.upper()).write_text("{}")),
    ):
        path = root / "submissions" / method / f"{name}.json"
        path.parent.mkdir()
        make(path)
    _enroll(root, "folder", "closed", "pipe", "upper")
    rows = evaluate.score(root, tmp_path / "out")
    row = {(r["method"], r["system"]): r for r in rows}
    assert row["model", "tank"]["all_valid"] == 5
    study_ = json.loads((tmp_path / "out" / "scores.json").read_text())["study"]
    for method, status in (
        ("folder", "invalid"),
        ("closed", "invalid"),
        ("pipe", "invalid"),
        ("upper", "missing"),
    ):
        assert row[method, "tank"]["all_valid"] == 0
        counts = {
            (r["method"], r["system"], r["events"]): r
            for r in _rows(tmp_path / "out", "coverage")
        }[method, "tank", "all requests"]
        assert counts[status] == "5"
        digest = study_["submissions"][method]["sha256"][name]
        assert digest == (evaluate.UNREADABLE if status == "invalid" else None)
    assert study_["submissions"]["upper"]["unrecognized"] == [f"{name}.json".upper()]


def test_an_error_that_is_no_number_is_no_improvement():
    assert scoring.response_outcome(float("nan"), 1.0) == "miss"
    assert scoring.response_outcome(float("inf"), 1.0) == "miss"


def test_files_for_unknown_packets_are_listed_and_never_scored(root, tmp_path):
    folder = root / "submissions" / "model"
    name = _named(root, "tank")
    (folder / f"{name}.json").rename(folder / "packet_0.json")
    rows = evaluate.score(root, tmp_path / "out")
    row = next(r for r in rows if (r["method"], r["system"]) == ("model", "tank"))
    assert (row["valid"], row["all_valid"], row["nmse"]) == (0, 0, None)
    handed = json.loads((tmp_path / "out" / "scores.json").read_text())["study"]
    assert handed["submissions"]["model"]["unrecognized"] == ["packet_0.json"]
    assert handed["submissions"]["model"]["sha256"][name] is None
    shutil.rmtree(root / "submissions")
    with pytest.raises(ValueError, match="holds no submission"):
        evaluate.score(root, tmp_path / "none")
    assert not (tmp_path / "none").exists()


# ------------------------------------------------------------ the roster of the methods
def test_a_method_whose_folder_is_gone_keeps_its_place(example, root, tmp_path):
    """Taking a folder away used to take the method out of every table."""
    shutil.move(root / "submissions" / "lost_control", root / "not_received")
    rows = evaluate.score(root, tmp_path / "out")
    assert {r["method"] for r in rows} == set(invented_example.METHODS)
    whole = next(
        r for r in rows if (r["method"], r["system"]) == ("lost_control", "all systems")
    )
    assert (whole["all_requests"], whole["all_valid"], whole["nmse"]) == (11, 0, None)
    result = json.loads((tmp_path / "out" / "scores.json").read_text())
    before = json.loads((example / "results" / "scores.json").read_text())
    assert result["study"]["methods"] == before["study"]["methods"]
    assert result["study"]["submissions"]["lost_control"]["folder"] is False
    assert result["study"]["submissions"]["model"]["folder"] is True
    found = result["consequences"]["lost_control"]
    assert {r["outcome"] for r in found} == {"failure"}
    assert len(found) == len(before["consequences"]["lost_control"])
    assert result["paired"].keys() == before["paired"].keys()
    assert result["events"]["model"] == before["events"]["model"]


def test_a_method_that_was_not_registered_is_refused(root, tmp_path):
    shutil.copytree(root / "submissions" / "model", root / "submissions" / "late")
    with pytest.raises(KeyFault, match="holds 'late', which was not registered"):
        evaluate.score(root, tmp_path / "out")
    shutil.rmtree(root / "submissions" / "late")
    (root / "submissions" / "notes.txt").write_text("a file in the wrong place")
    evaluate.score(root, tmp_path / "out")
    record = json.loads((tmp_path / "out" / "scores.json").read_text())["study"]
    assert record["unrecognized_in_submissions"] == ["notes.txt"]


def test_the_published_digest_covers_the_roster(root):
    _, digest = study.load(root)
    _enroll(root, "late")
    assert study.load(root)  # consistent in itself, but not what was published
    with pytest.raises(KeyFault, match="differs from its published digest"):
        study.load(root, digest)
    value = study.protocol(root)
    (root / "protocol.json").unlink()
    seal(root / "protocol.json", value | {"methods": ["model"]})
    with pytest.raises(KeyFault, match="protocol file is not the one in the design"):
        study.load(root)


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (lambda v: v.update(methods=[]), "no usable roster: register at least one"),
        (lambda v: v.update(methods=["model", "Model"]), "each of them once"),
        (lambda v: v.update(methods=["../model"]), "is no method name"),
        (lambda v: v.update(methods=[None]), "is no method name"),
        (lambda v: v.update(methods=None), "no usable roster"),
        (lambda v: v["methods"].reverse(), "not in their order"),
        (lambda v: v.pop("source"), "the protocol file holds exactly"),
        (lambda v: v.update(source={}), "does not say which code"),
        (lambda v: v.update(note=1), "the protocol file holds exactly"),
        (lambda v: v.update(purpose="test"), "the purpose of a study is one of"),
        (lambda v: v.update(purpose=None), "the purpose of a study is one of"),
        (lambda v: v.update(purpose=study.FINAL), "names their commitment"),
        (
            lambda v: v.update(purpose=study.FINAL, commitment_sha256="c" * 64),
            "a final test names its announcement",
        ),
        (
            lambda v: v.update(FINAL_TEST, correction="a typo"),
            "the correction of the code is not described",
        ),
        (lambda v: v.update(FINAL_TEST, drawn_from=None), "names the round from which"),
        (
            lambda v: v.update(FINAL_TEST, drawn_from={"round": 1, "time": "now"}),
            "does not belong to its time",
        ),
        (
            lambda v: v.update(FINAL_TEST, drawn_from={"round": "1", "time": "now"}),
            "'1' is no round",
        ),
        (lambda v: v.update(drawn_from={}), "only a final test is announced"),
        (lambda v: v["source"].update(commit="a" * 40), "does not say which code"),
        (lambda v: v.update(announcement_sha256="a" * 64), "only a final test is"),
        (lambda v: v.update(correction={"reason": "x"}), "only a final test is"),
        (lambda v: v.update(commitment_sha256="0" * 64), "no schedule was locked"),
        (lambda v: v.update(commitment_sha256=[]), "no schedule was locked"),
        (
            lambda v: v.update(purpose=study.REHEARSAL, commitment_sha256="x" * 64),
            "names their commitment",
        ),
    ],
)
def test_a_protocol_file_that_is_not_usable_is_refused(root, change, words):
    _restudy(root, change)
    with pytest.raises(KeyFault, match=words):
        study.load(root)


def test_two_packets_cannot_name_two_protocols(root):
    _redesign(root, lambda d: d[_named(root, "rod")]["sha256"].update(protocol="0"))
    with pytest.raises(KeyFault, match="have one protocol"):
        study.load(root)


@pytest.mark.parametrize(
    "name", ["", "a b", "one\ntwo", "a/b", ".x", 'a "b"', "x" * 65]
)
def test_a_method_needs_a_plain_folder_name(name, tmp_path):
    with pytest.raises(ValueError, match="is no method name"):
        study.register(tmp_path, {}, ["model", name])
    assert not list(tmp_path.iterdir())


# --------------------------------------------------------------- nothing changes later
def test_a_receipt_waits_until_every_hand_in_is_usable(root):
    """A file under a wrong name used to be sealed as missing, without a word."""
    name, other = _named(root, "tank"), _named(root, "rod")
    folder = root / "submissions"
    model, oracle = (folder / k / f"{name}.json" for k in ("model", "oracle"))
    text, notes = model.read_text(), folder / "notes.txt"

    def refused(*words):
        with pytest.raises(ValueError, match="hand-ins are not settled yet") as stop:
            evaluate.receive(root)
        assert all(w in str(stop.value) for w in words) and "--final" in str(stop.value)
        assert not (root / evaluate.RECEIVED).exists()

    notes.write_text("x")
    refused("submissions/notes.txt belongs to no method")
    notes.unlink()
    model.rename(model.with_name("tank.json"))
    refused(
        "submissions/model/tank.json is no packet of this study",
        f"submissions/model has no file for {name}",
    )
    model.with_name("tank.json").unlink()
    for content, words in (
        (oracle.read_text(), "says that it comes from 'oracle'"),
        (model.with_name(f"{other}.json").read_text(), "another format or packet"),
        (text[: len(text) // 2], "unreadable submission"),  # a broken download
        ("", "unreadable submission"),
        (text.replace('"method": "model"', '"method": null'), "is not a text"),
        (text.replace('"method": "model", ', ""), "names no method"),
    ):
        model.write_text(content)
        refused(f"submissions/model/{name}.json: ", words)
    empty = json.loads(text) | {"events": {}}  # a broken export used to be sealed
    model.write_text(json.dumps(empty))
    refused(f"submissions/model/{name}.json: holds no event")
    model.unlink()
    model.mkdir()
    refused(f"submissions/model/{name}.json: the submission is not a readable file")
    model.rmdir()
    shutil.move(folder / "constant", root / "aside")
    (folder / "constant").write_text("a zip file")
    refused("submissions/constant is a file and not a folder")
    (folder / "constant").unlink()
    shutil.move(root / "aside", folder / "constant")
    model.write_text(text)
    assert evaluate.receive(root)


def test_a_file_without_a_method_is_used_but_never_unnoticed(root, tmp_path):
    """Two exchanged folders used to be sealed without a word."""
    name = f"{_named(root, 'tank')}.json"
    path = root / "submissions" / "model" / name
    document = json.loads(path.read_text())
    del document["method"]
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="names no method, so nobody would see an"):
        evaluate.receive(root)
    receipt = evaluate.receive(root, final=True)
    rows = evaluate.score(root, tmp_path / "out", receipt=receipt)
    (row,) = (r for r in rows if (r["method"], r["system"]) == ("model", "tank"))
    assert row["valid"] == 4
    result = json.loads((tmp_path / "out" / "result.json").read_text())
    assert result["unsettled_hand_ins"] == [
        f"submissions/model/{name}: names no method, so nobody would see an exchange"
    ]


def test_the_custodian_sees_what_is_accepted_as_failed(
    root, tmp_path, monkeypatch, capsys
):
    """With --final the command used to print "2 of 2 files" for an unusable one."""
    name = f"{_named(root, 'tank')}.json"
    model = root / "submissions" / "model" / name
    model.write_text(model.read_text()[:300])
    _command(monkeypatch, "receive", "--study", f"{root}", "--final")
    said = capsys.readouterr().out
    assert "model: 2 of 2 files, 6 of 11 events valid" in said
    assert "accepted as it is:" in said
    assert f"- submissions/model/{name}: unreadable submission" in said
    evaluate.score(root, tmp_path / "out")
    result = json.loads((tmp_path / "out" / "result.json").read_text())
    assert len(result["unsettled_hand_ins"]) == 1


def test_published_digests_can_be_recomputed(root, monkeypatch, capsys):
    """shasum confirms the tables. The three JSON files are named by their content."""
    receipt = evaluate.receive(root)
    for file, digest in (
        ("design.json", study.load(root)[1]),
        (evaluate.RECEIVED, receipt),
    ):
        _command(monkeypatch, "digest", f"{root / file}")
        assert capsys.readouterr().out.strip() == digest
        value = json.loads((root / file).read_text())
        (root / "copy.json").write_text(json.dumps(value))  # other spaces
        _command(monkeypatch, "digest", f"{root / 'copy.json'}")
        assert capsys.readouterr().out.strip() == digest


def test_a_method_can_check_its_file_and_its_name(root, monkeypatch, capsys):
    """The custodian would stop at a name that is not registered."""
    name = _named(root, "tank")
    path = root / "submissions" / "model" / f"{name}.json"
    text = path.read_text()
    words = ["check", "--packet", f"{root}/packets/{name}", "--submission", f"{path}"]
    words += ["--request", f"{root}/requests/{name}.json"]

    def checked():
        with pytest.raises(SystemExit) as stop:
            _command(monkeypatch, *words)
        return stop.value.code, capsys.readouterr().out

    assert checked()[0] == 0  # no list of methods beside the packets
    (root / "study.json").write_text(json.dumps({"methods": ["linear", "model"]}))
    assert checked()[0] == 0
    path.write_text(text.replace('"method": "model"', '"method": "My Model"'))
    code, said = checked()
    assert code == 1 and "is not registered; use one of linear, model" in said
    path.write_text(text.replace('"method": "model", ', ""))
    code, said = checked()
    assert code == 1 and "the file names no method" in said
    (root / "packets" / name / ".DS_Store").write_text("Finder")
    path.write_text(text)
    assert checked()[0] == 0
    (root / "packets" / name / "notes.txt").write_text("x")
    code, _ = checked()
    assert f"{name}: a learner packet has exactly four files" in code


def test_a_link_is_no_hand_in(root):
    name = f"{_named(root, 'tank')}.json"
    folder = root / "submissions"
    (folder / "model" / name).unlink()
    (folder / "model" / name).symlink_to(folder / "oracle" / name)
    for final in (False, True):
        with pytest.raises(KeyFault, match="is a link and not a hand-in"):
            evaluate.receive(root, final=final)


def test_what_cannot_be_settled_is_sealed_as_it_is(root, tmp_path):
    """A method that names itself wrongly must not block the others for ever."""
    name, folder = _named(root, "tank"), root / "submissions"
    document = json.loads((folder / "model" / f"{name}.json").read_text())
    document["method"] = "My Model"
    (folder / "model" / f"{name}.json").write_text(json.dumps(document))
    (folder / "constant" / f"{name}.json").unlink()
    receipt = evaluate.receive(root, final=True)
    rows = evaluate.score(root, tmp_path / "out", receipt=receipt)
    valid = {r["method"]: r["valid"] for r in rows if r["system"] == "tank"}
    assert (valid["model"], valid["constant"], valid["oracle"]) == (0, 0, 4)
    sealed = json.loads((root / evaluate.RECEIVED).read_text())["files"]
    assert sealed["constant"][name] is None and len(sealed["model"][name]) == 64
    counts = {
        r["method"]: (r["invalid"], r["missing"])
        for r in _rows(tmp_path / "out", "coverage")
        if (r["system"], r["events"]) == ("tank", "all requests")
    }
    assert counts["model"] == ("5", "0") and counts["constant"] == ("0", "5")


def test_exchanged_folders_are_noticed(root):
    folder = root / "submissions"
    (folder / "model").rename(folder / "x")
    (folder / "oracle").rename(folder / "model")
    (folder / "x").rename(folder / "oracle")
    with pytest.raises(ValueError, match="says that it comes from 'oracle'"):
        evaluate.receive(root)


def test_the_first_score_fixes_what_was_handed_in(root, tmp_path):
    """Sealing after a look at the scores used to give a formal result."""
    evaluate.score(root, tmp_path / "early", development=True)
    with pytest.raises(KeyFault, match="was computed before the hand-ins were"):
        evaluate.receive(root)
    (root / evaluate.SCORED).unlink()  # a second study with an honest order
    receipt = evaluate.receive(root)
    evaluate.score(root, tmp_path / "first", receipt=receipt)
    path = root / "submissions" / "model" / f"{_named(root, 'tank')}.json"
    path.write_text(path.read_text() + " ")
    (root / evaluate.RECEIVED).unlink()
    with pytest.raises(KeyFault, match="other hand-ins were scored before"):
        evaluate.receive(root)


def test_a_score_can_be_tied_to_the_published_receipt(root, tmp_path):
    receipt = evaluate.receive(root)
    with pytest.raises(KeyFault, match="differ from their published digest"):
        evaluate.score(root, tmp_path / "out", receipt="0" * 64)
    assert not (tmp_path / "out").exists()
    assert not (root / evaluate.SCORED).exists()
    assert evaluate.score(root, tmp_path / "out", receipt=receipt)


def test_a_hand_in_cannot_be_exchanged_after_its_receipt(root, tmp_path):
    _, design = study.load(root)
    name = _named(root, "tank")
    (root / "submissions" / "constant" / f"{name}.json").unlink()  # it never came
    digest = evaluate.receive(root, design, final=True)
    assert evaluate.receive(root, design, True) == digest  # a repeat changes nothing
    evaluate.score(root, tmp_path / "out", design)
    record = json.loads((tmp_path / "out" / "scores.json").read_text())["study"]
    assert record["received_sha256"] == digest
    path = root / "submissions" / "model" / f"{name}.json"
    before = path.read_text()
    path.write_text(before + " ")
    for step in (
        lambda: evaluate.score(root, tmp_path / "again", design),
        lambda: evaluate.score(root, tmp_path / "again", design, development=True),
    ):
        with pytest.raises(KeyFault, match=rf"model/{name}.json changed after receipt"):
            step()
    with pytest.raises(KeyFault, match="other hand-ins were scored before"):
        evaluate.receive(root, design, final=True)
    path.write_text(before)
    late = root / "submissions" / "constant" / f"{name}.json"
    late.write_text(before)
    with pytest.raises(KeyFault, match=f"constant/{name}.json changed after receipt"):
        evaluate.score(root, tmp_path / "again", design)
    assert not (tmp_path / "again").exists()


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("[]", "unreadable"),
        ("{}", "unreadable"),
        ('{"design_sha256": "0", "files": {}}', "belongs to another study"),
        ('{"design_sha256": "0", "files": {"model": 3}}', "unreadable"),
        ("{", "unreadable"),
    ],
)
def test_a_receipt_of_another_study_is_refused(root, tmp_path, text, words):
    (root / evaluate.RECEIVED).write_text(text)
    with pytest.raises(KeyFault, match=words):
        evaluate.score(root, tmp_path / "out")


# --------------------------------------------------------- the code that made the study
def test_a_study_is_scored_by_the_code_that_built_it(root, tmp_path):
    """Another scorer, another file or another library version is named and refused."""
    source = study.protocol(root)["source"]
    assert provenance.differences(source) == []
    path = "scripts/benchmark_expansion/evaluate.py"
    for change, words in (
        (lambda s: s["files"].update({path: "0"}), f"{path} has changed"),
        (lambda s: s["files"].pop(path), f"{path} has changed"),
        (lambda s: s["environment"].update(numpy="1.0"), "numpy was 1.0 and is"),
        (lambda s: s["trees"].update(src="0"), "something in src has changed"),
        (lambda s: s.update(draw="0"), "the events that are drawn have changed"),
        (
            lambda s: s["environment"].update({"matrix library": "x"}),
            "matrix library was x and is",
        ),
    ):
        shutil.copytree(root, tmp_path / "copy")
        _restudy(tmp_path / "copy", lambda v, c=change: c(v["source"]))
        with pytest.raises(KeyFault, match=f"built by other code: {words}"):
            evaluate.score(tmp_path / "copy", tmp_path / "out")
        assert not (tmp_path / "out").exists()
        evaluate.score(tmp_path / "copy", tmp_path / "out", development=True)
        record = json.loads((tmp_path / "out" / "scores.json").read_text())["study"]
        assert record["formal"] is False
        assert words in record["changes_since_the_study_was_built"][0]
        assert "the code that built the study" in record["missing_conditions"]
        assert record["scored_by"] == provenance.identity()
        shutil.rmtree(tmp_path / "copy")
        shutil.rmtree(tmp_path / "out")


@pytest.fixture
def final(root, monkeypatch):
    """The invented study as if it were a final test, built from a clean checkout."""
    halves = {
        v["system"]: {"packet": k} for k, v in _design(root).items()
    }  # the invented packets stand in for the registered ones
    path = root.parent / "halves.json"
    path.write_text(json.dumps({"halves": halves}))
    monkeypatch.setattr(study, "REGISTERED", path)
    monkeypatch.setattr(study, "_as_registered", lambda *_: None)
    clean = provenance.record() | {"commit": "a" * 40, "clean": True}
    monkeypatch.setattr(provenance, "record", lambda: json.loads(json.dumps(clean)))
    _restudy(root, lambda v: v.update(FINAL_TEST, source=provenance.identity()))
    return root


def _command(monkeypatch, *words):
    monkeypatch.setattr("sys.argv", ["x", *words])
    evaluate.main()


def test_a_formal_score_needs_every_condition(final, tmp_path, monkeypatch, capsys):
    """The command names what is missing. It never claims to have checked a date."""
    _, digest = study.load(final)
    base = ["score", "--study", f"{final}", "--output", f"{tmp_path}/out"]
    with pytest.raises(SystemExit) as stop:
        _command(monkeypatch, *base)
    said = str(stop.value)
    for words in ("nothing was done", "--design-sha256", "--published", "receive"):
        assert words in said
    seal_it = ["receive", "--study", f"{final}", "--design-sha256", digest]
    _command(monkeypatch, *seal_it)
    printed = capsys.readouterr().out
    assert "model: 2 of 2 files, 11 of 11 events valid" in printed
    receipt = printed.split()[-1]
    assert len(receipt) == 64 and receipt == evaluate.receive(final, digest)
    given = {
        "--design-sha256": digest,
        "--received-sha256": receipt,
        "--published": "tag x, 1 January 2027",
    }
    for left_out in given:
        words = [w for k, v in given.items() if k != left_out for w in (k, v)]
        with pytest.raises(SystemExit, match=f"this score still needs.*{left_out}"):
            _command(monkeypatch, *base, *words)
    for option, wrong, words in (
        ("--design-sha256", "THE DIGEST FROM STEP 2", "needs the 64 characters"),
        ("--received-sha256", "0" * 64, "differ from their published digest"),
        ("--design-sha256", "0" * 64, "differs from its published digest"),
        ("--published", "WHERE, AND THE DATE", "the place and date"),
    ):
        whole = [w for k, v in (given | {option: wrong}).items() for w in (k, v)]
        with pytest.raises(SystemExit, match=words):
            _command(monkeypatch, *base, *whole)
    assert not (tmp_path / "out").exists()
    whole = [w for pair in given.items() for w in pair]
    _command(monkeypatch, *base, *whole)
    assert capsys.readouterr().out.splitlines()[-1] == "final test: formal result"
    record = json.loads((tmp_path / "out" / "scores.json").read_text())["study"]
    assert record["formal"] is True and record["missing_conditions"] == []
    assert record["publication_as_stated_by_the_custodian"] == "tag x, 1 January 2027"
    assert not any("before" in k for k in record)
    now = provenance.record() | {"clean": False}
    monkeypatch.setattr(provenance, "record", lambda: now)
    base[-1] = f"{tmp_path}/dirty"
    with pytest.raises(SystemExit, match="needs a clean checkout of the agreed commit"):
        _command(monkeypatch, *base, *whole)


def test_the_tables_travel_with_their_standing(final, tmp_path):
    """The digests and the purpose used to stay in the file that is not sent."""
    _, digest = study.load(final)
    receipt = evaluate.receive(final, digest)
    out = tmp_path / "out"
    evaluate.score(final, out, digest, "commit x, 27 December 2026", receipt)
    result = json.loads((out / "result.json").read_text())
    assert result["purpose"] == study.FINAL and result["formal"] is True
    assert result["design_sha256"] == digest and result["received_sha256"] == receipt
    assert result["commitment_sha256"] == "c" * 64
    assert result["announcement_sha256"] == "a" * 64
    assert result["correction_after_the_announcement"] is None
    tables = {p.name: p for p in out.glob("*.csv")}
    assert tables.keys() == {
        "scores.csv",
        "repetitions.csv",
        "coverage.csv",
        "consequences.csv",
        "consequences_over_repetitions.csv",
        "paired.csv",
    }
    assert result["tables_sha256"] == {
        k: sha256(p.read_bytes()).hexdigest() for k, p in tables.items()
    }
    private_names = {e for v in _design(final).values() for e in v["roles"]}
    for path in (*tables.values(), out / "result.json"):
        assert not any(e in path.read_text() for e in private_names)
    assert out.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("purpose", [study.REHEARSAL, study.DEVELOPMENT, study.EXAMPLE])
def test_only_a_final_test_can_be_formal(final, tmp_path, monkeypatch, purpose):
    """All other conditions hold. The word would still mean something else."""
    monkeypatch.setattr(study, "PHASES", {})  # the example has test events only
    named = {"commitment_sha256": "c" * 64 if purpose == study.REHEARSAL else None}
    named |= {"purpose": purpose, "announcement_sha256": None, "drawn_from": None}
    _restudy(final, lambda v: v.update(named))
    _, digest = study.load(final)
    receipt = evaluate.receive(final, digest)
    out = tmp_path / "out"
    evaluate.score(final, out, digest, "commit x, 27 December 2026", receipt)
    result = json.loads((out / "result.json").read_text())
    assert result["missing_conditions"] == []
    assert (result["purpose"], result["formal"]) == (purpose, False)


def test_a_development_score_is_never_formal(final, tmp_path, monkeypatch, capsys):
    """Everything else is given. The switch says that this score does not count."""
    _, digest = study.load(final)
    receipt = evaluate.receive(final, digest)
    words = ["--study", f"{final}", "--output", f"{tmp_path}/out", "--development"]
    words += ["--design-sha256", digest, "--received-sha256", receipt]
    _command(monkeypatch, "score", *words, "--published", "tag x, 1 January 2027")
    assert capsys.readouterr().out.splitlines()[-1] == "final test: no formal result"
    result = json.loads((tmp_path / "out" / "result.json").read_text())
    assert result["formal"] is False
    assert result["missing_conditions"] == ["a score without --development"]


def test_a_purpose_has_its_own_phase(final):
    named = dict.fromkeys(FINAL_TEST) | {"purpose": study.DEVELOPMENT}
    _restudy(final, lambda v: v.update(named))
    with pytest.raises(KeyFault, match="'development comparison' has no phase 'test'"):
        study.load(final)


def test_a_final_test_covers_every_registered_packet(final):
    _redesign(final, lambda d: d.pop(_named(final, "rod")))
    with pytest.raises(KeyFault, match="covers all registered packets"):
        study.load(final)


def test_the_error_table_holds_the_tail_and_the_pairs(example):
    """Mean, median and worst event of a system; median system and family mean."""
    result = json.loads((example / "results" / "scores.json").read_text())
    rows = {(r["method"], r["system"]): r for r in _rows(example / "results", "scores")}
    rod = [
        r["nmse"]
        for r in result["events"]["model"]
        if r["system"] == "rod" and r["role"] == "forecast"
    ]
    row = rows["model", "rod"]
    assert float(row["median_event_nmse"]) == pytest.approx(np.median(rod))
    assert float(row["worst_event_nmse"]) == pytest.approx(max(rod))
    whole, tank = rows["model", evaluate.EVERY], rows["model", "tank"]
    both = [float(row["nmse"]), float(tank["nmse"])]
    assert float(whole["median_system_nmse"]) == pytest.approx(np.median(both))
    assert float(whole["mean_over_families_nmse"]) == pytest.approx(np.mean(both))
    assert float(whole["worst_event_nmse"]) >= float(row["worst_event_nmse"])
    pairs = {(r["first"], r["second"]): r for r in _rows(example / "results", "paired")}
    assert len(pairs) == 15  # six methods
    one = pairs["model", "oracle"]
    assert (one["requested"], one["pairs"], one["first_better"]) == ("8", "8", "0")
    assert float(one["first_mean_by_system_nmse"]) == pytest.approx(np.mean(both))
    assert float(one["second_mean_by_system_nmse"]) == 0.0


def test_the_custodian_reads_sentences_and_no_tracebacks(root, tmp_path, monkeypatch):
    def run(*words):
        _command(monkeypatch, *words)

    place = ["--study", f"{root}", "--output", f"{tmp_path}/out", "--development"]
    run("score", *place)
    (tmp_path / "out" / "scores.csv").write_text("other")
    with pytest.raises(SystemExit, match=r"nothing was done: .*something else"):
        run("score", *place)
    (root / evaluate.SCORED).unlink()
    shutil.rmtree(root / "submissions")
    with pytest.raises(SystemExit, match="holds no submission"):
        run("receive", "--study", f"{root}")
    with pytest.raises(SystemExit, match=r"nothing was done.*unreadable design file"):
        run("receive", "--study", f"{root}/elsewhere")


# -------------------------------------------------------------- largest possible values
def test_a_value_beyond_its_range_is_counted_and_changes_no_score(root, tmp_path):
    """The model warms the rod to 1.72. The invented bound is 1.65, the truth 1.57."""
    name = _named(root, "rod")
    assert _design(root)[name]["upper_bounds"] == {"front": 1.65}
    evaluate.score(root, tmp_path / "with")
    _redesign(root, lambda d: d[name].update(upper_bounds={}))
    evaluate.score(root, tmp_path / "without")
    kept, plain = (
        json.loads((tmp_path / k / "scores.json").read_text())
        for k in ("with", "without")
    )
    (found,) = (
        r for r in kept["events"]["model"] if r["beyond_range"] and r["system"] == "rod"
    )
    assert (found["event"], found["status"]) == ("test_new_command", "valid")
    assert found["beyond_range"]["front"]["largest"] == pytest.approx(1.716, abs=1e-3)
    counted = {
        (r["method"], r["system"], r["events"]): int(r["valid_beyond_range"])
        for r in _rows(tmp_path / "with", "coverage")
    }
    assert counted["model", "rod", "forecast events"] == 1
    assert counted["model", "rod", "challenges"] == 0
    assert counted["model", "all systems", "all requests"] == 1
    assert counted["oracle", "all systems", "all requests"] == 0
    for a, b in zip(kept["events"]["model"], plain["events"]["model"], strict=True):
        assert {k: v for k, v in a.items() if k != "beyond_range"} == {
            k: v for k, v in b.items() if k != "beyond_range"
        }
    assert kept["consequences"] == plain["consequences"]


def test_the_truth_has_to_respect_its_own_range(root):
    name = _named(root, "rod")
    _redesign(root, lambda d: d[name].update(upper_bounds={"front": 1.5}))
    with pytest.raises(KeyFault, match="test_new_command exceeds the upper bound"):
        study.load(root)
    _redesign(root, lambda d: d[name].update(upper_bounds={"back": 0.3}))
    with pytest.raises(KeyFault, match="exceeds the upper bound of back"):
        study.load(root)


# --------------------------------------------------------------------- safe to repeat
def test_a_repeat_changes_nothing_and_other_results_are_refused(root, tmp_path):
    out = tmp_path / "out"
    evaluate.score(root, out)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    (out / "coverage.csv").unlink()  # as if the first run had been interrupted
    evaluate.score(root, out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    path = root / "submissions" / "model" / f"{_named(root, 'tank')}.json"
    text = path.read_text()
    path.write_text(text + " ")  # the same forecast in another file
    with pytest.raises(ValueError, match="already holds something else"):
        evaluate.score(root, out)
    document = json.loads(text)
    for event in document["events"].values():
        event["targets"]["level"][7] *= 1.1
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="already holds something else"):
        evaluate.score(root, out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    (out / "scores.json").unlink()  # a new one must not appear beside the old tables
    with pytest.raises(ValueError, match="already holds something else"):
        evaluate.score(root, out)
    assert not (out / "scores.json").exists()


def test_the_record_names_all_code_that_decides_a_score(example):
    record = json.loads((example / "results" / "scores.json").read_text())["study"]
    scripts, package = (
        "scripts/benchmark_expansion",
        "src/autoformalism/benchmarks/expansion",
    )
    assert {
        *(f"{scripts}/{n}.py" for n in ("custodian", "evaluate", "lock_schedules")),
        *(f"{scripts}/{n}.py" for n in ("package", "provenance", "study")),
        *(f"{package}/{n}.py" for n in ("answer_key", "ranges", "scoring", "systems")),
        "configs/phase_c_expansion_grouped_halves.json",
        "configs/phase_c_expansion_run_grid.csv",
    } <= set(record["built_by"]["files"])
    assert record["built_by"]["files"] == evaluate.scorer_identity()
    assert record["scored_by"] == "the same code"


def test_the_command_reports_a_custodian_fault_as_such(root, tmp_path, monkeypatch):
    _redesign(root, _entry(primary=["depth"]))
    command = ["x", "score", "--study", f"{root}", "--output", f"{tmp_path}/out"]
    monkeypatch.setattr("sys.argv", command)
    with pytest.raises(SystemExit, match="nothing was done, custodian-side fault"):
        evaluate.main()
    assert not (tmp_path / "out").exists()


# ----------------------------------------------------------- the custodian's workflow
@pytest.fixture(scope="module")
def rehearsal(tmp_path_factory):
    folder = tmp_path_factory.mktemp("rehearsal") / "new"
    systems = {k: SYSTEMS[k] for k in ("A8", "chemotaxis")}
    return folder, custodian.rehearse(folder, systems), systems


def test_the_rehearsal_covers_both_scores_a_lost_control_and_a_repeat(rehearsal):
    folder, said, _ = rehearsal
    assert said[0].startswith("truth: no error") and said[1].startswith("still: 0 of")
    assert said[2].startswith("silent: stays in every table")
    assert said[3].startswith("lost_control: all forecast events valid")
    assert said[-1].endswith("files unchanged")
    kinds = {r["kind"] for r in _rows(folder / "results", "consequences")}
    assert kinds == set(evaluate.KINDS)
    record = json.loads((folder / "results" / "result.json").read_text())
    assert record["purpose"] == study.REHEARSAL and record["formal"] is False
    assert record["received_sha256"] and record["commitment_sha256"] == content_sha256(
        json.loads((folder / "commitment.json").read_text())
    )
    assert any("published" in m for m in record["missing_conditions"])
    with pytest.raises(ValueError, match="new folder"):
        custodian.rehearse(folder)


@pytest.fixture
def copied(rehearsal, tmp_path):
    """A study of the builder, before anything was sealed or scored."""
    shutil.copytree(rehearsal[0] / "study", tmp_path / "study")
    for name in (evaluate.RECEIVED, evaluate.SCORED):
        (tmp_path / "study" / name).unlink()
    return tmp_path / "study"


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ({"family": "another"}, "its family is not the registered one"),
        ({"upper_bounds": {}}, "its upper_bounds is not the registered one"),
        ({"upper_bounds": {"infectious_fraction": 1000.0}}, "its upper_bounds is not"),
        ({"system": "A7"}, "its system is not the registered one"),
    ],
)
def test_a_design_of_the_builder_has_to_be_the_registered_one(copied, change, words):
    """The digests are honest. The file is wrong all the same."""
    name = _named(copied, "A8")
    _redesign(copied, lambda d: d[name].update(change))
    with pytest.raises(KeyFault, match=words):
        study.load(copied)


def test_a_challenge_cannot_be_declared_a_forecast(copied):
    name = _named(copied, "A8")
    path = copied / "answers" / f"{name}.json"
    assert "role" not in path.read_text()  # the role stands in the design only
    event = next(
        e for e, r in _design(copied)[name]["roles"].items() if r == "challenge"
    )
    _redesign(copied, lambda d: d[name]["roles"].update({event: "forecast"}))
    with pytest.raises(KeyFault, match="its roles is not the registered one"):
        study.load(copied)


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (lambda v: v.update(time_scale=2.0), "its time scale is not the registered"),
        (lambda v: v["claims"].pop(), "its claims are not the registered ones"),
        (
            lambda v: v["claims"][0].update(sentence="It is so."),
            "differs from its definition",
        ),
        (
            lambda v: v["claims"][0]["components"][0].update(rule="sign"),
            "differs from its definition",
        ),
        (
            lambda v: v["claims"][0]["components"][0].update(negligible=0.5),
            "differs from its definition",
        ),
    ],
)
def test_a_claim_of_the_builder_has_to_be_the_registered_one(copied, change, words):
    _claim(copied, "A8", change)
    with pytest.raises(KeyFault, match=words):
        study.load(copied)


def test_an_invented_packet_cannot_pass_as_registered(root):
    named = {"purpose": study.REHEARSAL, "commitment_sha256": "c" * 64}
    _restudy(root, lambda v: v.update(named))
    with pytest.raises(KeyFault, match="this is no registered packet"):
        study.load(root)


def test_a_control_keeps_its_inputs_still(root):
    _redesign(
        root, lambda d: d[_named(root, "tank")]["roles"].update(test_low="control")
    )
    with pytest.raises(KeyFault, match="the control test_low has a changing input"):
        study.load(root)


def test_the_builder_compares_every_event_with_its_schedule(copied, rehearsal):
    """Two names exchanged that no claim uses: the loader cannot see it."""
    name, (folder, _, systems) = _named(copied, "A8"), rehearsal
    digests = json.loads((folder / "commitment.json").read_text())["schedule_sha256"]
    path = folder / "private" / "schedules" / "A8.json"
    rows = holdout.load(systems["A8"], path, digests["A8"])
    (case,) = (c for c in study.load(copied)[0] if c.system == "A8")
    custodian._agrees(systems["A8"], "canonical", case, rows)
    path = copied / "answers" / f"{name}.json"
    value = read_seal(path)
    kinds = _design(copied)[name]["roles"]
    claims = read_seal(copied / "claims" / f"{name}.json")["claims"]
    free = {e for e, r in kinds.items() if r == "forecast"}
    free -= {c["event"] for c in claims}
    a, b = [r for r in value["answers"] if r["event"] in free][:2]
    a["event"], b["event"] = b["event"], a["event"]
    path.unlink()
    seal(path, value)
    _redesign(copied, lambda d: d[name]["sha256"].update(answers=content_sha256(value)))
    (case,) = (c for c in study.load(copied)[0] if c.system == "A8")
    with pytest.raises(RuntimeError, match="is not the event of that name"):
        custodian._agrees(systems["A8"], "canonical", case, rows)


def test_the_handout_holds_packets_and_requests_only(rehearsal):
    folder, _, _ = rehearsal
    handout = folder / "handout"
    kinds = {p.relative_to(handout).parts[0] for p in handout.rglob("*")}
    assert kinds == {"packets", "requests", "study.json", "protocol.json"}
    public = json.loads((handout / "study.json").read_text())
    assert public["methods"] == sorted(custodian.INVENTED)
    shared = read_seal(handout / "protocol.json")
    assert shared == study.protocol(folder / "study")
    _, digest = study.load(folder / "study", public["design_sha256"])
    assert digest == public["design_sha256"]
    assert (folder / "study").stat().st_mode & 0o777 == 0o700


def test_a_study_is_built_only_from_what_was_locked(rehearsal, tmp_path):
    folder, _, systems = rehearsal
    private, locked = (
        folder / "private",
        json.loads((folder / "commitment.json").read_text()),
    )

    def build(change, **places):
        path = tmp_path / "commitment.json"
        path.write_text(json.dumps(locked | change))
        root = places.get("root", tmp_path / "study")
        handout = places.get("handout", tmp_path / "handout")
        return custodian.build(private, path, root, handout, ["model"], systems)

    changed = "src/autoformalism/benchmarks/expansion/systems.py"
    files = locked["source"]["files"] | {changed: "0"}
    with pytest.raises(ValueError, match=f"code changed since the lock: {changed}"):
        build({"source": locked["source"] | {"files": files}})
    with pytest.raises(ValueError, match="earlier record of the code is not complete"):
        build({"source": None})
    with pytest.raises(ValueError, match="is no commitment"):
        build({"note": "x"})
    drawn = {"announcement_sha256": "a" * 64, "value": {}}
    with pytest.raises(ValueError, match="were locked for a final test"):
        build({"purpose": study.FINAL, "drawn_from": drawn})
    swapped = dict(
        zip(systems, reversed(locked["schedule_sha256"].values()), strict=True)
    )
    with pytest.raises(ValueError, match="differs from its published commitment"):
        build({"schedule_sha256": swapped})
    with pytest.raises(ValueError, match="covers other systems"):
        build({"schedule_sha256": {}})
    for place in (
        {"handout": tmp_path / "study" / "handout"},
        {"handout": tmp_path},  # would hold the study
        {"handout": private},
        {"handout": private.parent},  # would hold the key and the answers
        {"handout": tmp_path / "study"},
        {"root": private / "study"},
    ):
        with pytest.raises(ValueError, match="must not lie inside the"):
            build({}, **place)
    inside = lock_schedules.Path(study.__file__).parent / "study-x"
    with pytest.raises(ValueError, match="outside every Git repository"):
        build({}, root=inside)
    assert not inside.exists() and not (tmp_path / "study").exists()
    (tmp_path / "handout").mkdir()
    (tmp_path / "handout" / "notes.txt").write_text("x")
    with pytest.raises(ValueError, match=r"something else as well: notes\.txt"):
        build({})


def test_the_builder_refuses_another_training_packet(rehearsal, tmp_path, monkeypatch):
    folder, _, systems = rehearsal
    monkeypatch.setattr(custodian, "_registered", lambda system: "packet_0")
    with pytest.raises(ValueError, match="the training packet made here is not the"):
        custodian.build(
            folder / "private",
            folder / "commitment.json",
            tmp_path / "study",
            tmp_path / "handout",
            ["model"],
            systems,
        )


def test_the_builder_command_wants_a_clean_checkout_and_an_announcement(
    rehearsal, tmp_path, monkeypatch, capsys
):
    folder, seen = rehearsal[0], []
    words = ["x", "build", "--private", f"{folder}/private", "--commitment", "c"]
    words += ["--study", f"{tmp_path}/s", "--handout", f"{tmp_path}/h"]
    monkeypatch.setattr("sys.argv", words)
    with pytest.raises(SystemExit):
        custodian.main()  # argparse: the announcement holds the list of methods
    assert "--announcement" in capsys.readouterr().err
    monkeypatch.setattr("sys.argv", [*words, "--announcement", f"{tmp_path}/a"])
    announced = {"methods": {"linear": "0", "model": "1"}}
    monkeypatch.setattr(custodian.announce, "read", lambda path: announced)
    dirty = provenance.record() | {"commit": "a", "clean": False}
    monkeypatch.setattr(provenance, "record", lambda: dirty)
    with pytest.raises(SystemExit, match="no study was built: the checkout differs"):
        custodian.main()
    monkeypatch.setattr(provenance, "record", lambda: dirty | {"clean": True})
    monkeypatch.setattr(
        custodian, "build", lambda *a, packets: seen.append(a) or "digest"
    )
    custodian.main()
    assert seen[0][-1] is announced
    assert "registered methods: linear, model" in capsys.readouterr().out


def test_a_long_list_of_methods_can_stand_in_a_file(tmp_path, monkeypatch, capsys):
    (tmp_path / "methods.txt").write_text("pysr.s0.common\npysr.s1.common\n")
    words = ["x", "develop", "--study", f"{tmp_path}/s", "--handout", f"{tmp_path}/h"]
    monkeypatch.setattr("sys.argv", [*words, "--methods", f"@{tmp_path}/methods.txt"])
    clean, seen = provenance.record() | {"commit": "a", "clean": True}, []
    monkeypatch.setattr(provenance, "record", lambda: clean)
    monkeypatch.setattr(
        custodian, "develop", lambda *a, packets: seen.append(a) or "digest"
    )
    custodian.main()
    assert seen[0][-1] == ["pysr.s0.common", "pysr.s1.common"]
    assert "registered methods: pysr.s0.common, pysr" in capsys.readouterr().out


# --------------------------------------------------------- the public validation events
def test_the_development_study_holds_the_public_validation_events_only(tmp_path):
    """Four forecast events, no claim, and the same chain of digests as a test."""
    systems = {"A8": SYSTEMS["A8"]}
    places = tmp_path / "study", tmp_path / "handout"
    digest = custodian.develop(*places, ["truth", "silent"], systems)
    root, handout = places
    (entry,) = _design(root).values()
    assert entry["phase"] == "validation" and set(entry["roles"].values()) == {
        "forecast"
    }
    assert sorted(entry["roles"]) == [
        "validation_pulse_mid",
        "validation_pulse_negative_mid",
        "validation_sine_p12",
        "validation_sine_p24",
    ]
    (case,), _ = study.load(root, digest)
    assert case.questions == () and case.upper_bounds == {"infectious_fraction": 1.0}
    shared = " ".join(p.read_text() for p in handout.rglob("*") if p.is_file())
    assert "validation_" not in shared
    answers = read_seal(root / "answers" / f"{case.packet}.json")["answers"]
    clocks = {
        r["slot"]: r["schedule"]["time"]
        for r in read_seal(handout / "requests" / f"{case.packet}.json")["batch"]
    }
    events = {
        a["slot"]: {"time": clocks[a["slot"]], "targets": a["targets"]} for a in answers
    }
    path = root / "submissions" / "truth" / f"{case.packet}.json"
    document = {"format": FORMAT, "packet": case.packet, "events": events}
    path.write_text(json.dumps(document))
    evaluate.receive(root, digest, final=True)
    rows = evaluate.score(root, tmp_path / "out", digest)
    assert study.protocol(root)["purpose"] == study.DEVELOPMENT
    whole = {r["method"]: r for r in rows if r["system"] == "all systems"}
    assert (whole["truth"]["nmse"], whole["truth"]["valid"]) == (0.0, 4)
    assert (whole["silent"]["nmse"], whole["silent"]["valid"]) == (None, 0)
    assert (tmp_path / "out" / "consequences.csv").read_text() == ""
    again = custodian.develop(*places, ["truth", "silent"], systems)
    assert again == digest  # a repeat changes nothing
    with pytest.raises(ValueError, match="sealed artifact differs"):
        custodian.develop(*places, ["truth"], systems)
    with pytest.raises(ValueError, match="must not lie inside the"):
        custodian.develop(root, root / "handout", ["truth"], systems)
