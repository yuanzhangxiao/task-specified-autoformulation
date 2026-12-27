"""A whole study: files that belong together, both kinds of score, and a safe repeat."""

import csv
import json
import os
import shutil
from contextlib import suppress

import numpy as np
import pytest

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.benchmarks.expansion import consequences, scoring
from autoformalism.benchmarks.expansion.answer_key import KeyFault
from autoformalism.benchmarks.expansion.submission import FORMAT
from autoformalism.benchmarks.expansion.systems import SYSTEMS
from autoformalism.fitting.public_fitting import content_sha256
from scripts.benchmark_expansion import (
    custodian,
    evaluate,
    invented_example,
    lock_schedules,
    study,
)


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
    return tmp_path / "study"


def _design(root):
    return json.loads((root / "design.json").read_text())


def _named(root, system):
    return next(k for k, v in _design(root).items() if v["system"] == system)


def _redesign(root, change):
    design = _design(root)
    change(design)
    (root / "design.json").write_text(json.dumps(design))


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
    with pytest.raises(KeyFault):
        study.load(root)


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
            lambda c: c["components"][0]["options"].update(baseline="old"),
            "baseline cannot be 'old'",
        ),
        (lambda c: c.update(claim=None), "needs a name"),
        (lambda c: c["components"][0].update(negligible=-1.0), "negligible size"),
        (lambda c: c["components"][0].update(negligible=True), "negligible size"),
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
    rows = evaluate.score(root, tmp_path / "out")
    whole = {r["method"]: r for r in rows if r["system"] == "all systems"}
    assert whole["wild"]["all_valid"] == 11 and whole["wild"]["nmse"] == np.inf
    assert whole["model"]["nmse"] == pytest.approx(0.0413992381639)
    result = json.loads((tmp_path / "out" / "scores.json").read_text())
    assert {r["outcome"] for r in result["consequences"]["wild"]} == {"miss"}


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
        assert study_["submissions"][method]["sha256"][name] is None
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


def test_an_odd_method_name_does_not_break_a_repeat(root, tmp_path):
    for name in ("one\rtwo", "one\ntwo", 'a "b", c'):
        shutil.copytree(root / "submissions" / "model", root / "submissions" / name)
    first = evaluate.score(root, tmp_path / "out")
    assert evaluate.score(root, tmp_path / "out") == first
    assert len({r["method"] for r in first}) == 5 + 3


def test_the_record_names_all_code_that_decides_a_score(example):
    record = json.loads((example / "results" / "scores.json").read_text())["study"]
    assert {"evaluate.py", "study.py", "scoring.py", "answer_key.py"} <= set(
        record["scorer_source_sha256"]
    )


def test_the_command_reports_a_custodian_fault_as_such(root, tmp_path, monkeypatch):
    _redesign(root, _entry(primary=["depth"]))
    command = ["x", "score", "--study", f"{root}", "--output", f"{tmp_path}/out"]
    monkeypatch.setattr("sys.argv", command)
    with pytest.raises(SystemExit, match="nothing was scored, custodian-side fault"):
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
    assert said[2].startswith("lost_control: all forecast events valid")
    assert said[-1].endswith("files unchanged")
    kinds = {r["kind"] for r in _rows(folder / "results", "consequences")}
    assert kinds == set(evaluate.KINDS)
    with pytest.raises(ValueError, match="new folder"):
        custodian.rehearse(folder)


def test_the_handout_holds_packets_and_requests_only(rehearsal):
    folder, _, _ = rehearsal
    handout = folder / "handout"
    kinds = {p.relative_to(handout).parts[0] for p in handout.rglob("*")}
    assert kinds == {"packets", "requests", "study.json"}
    public = json.loads((handout / "study.json").read_text())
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
        return custodian.build(private, path, root, handout, systems)

    source = dict(locked["generator_source_sha256"], **{"systems.py": "0"})
    with pytest.raises(ValueError, match="generator changed"):
        build({"generator_source_sha256": source})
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
    with pytest.raises(RuntimeError, match="not the published training packet"):
        custodian.build(
            folder / "private",
            folder / "commitment.json",
            tmp_path / "study",
            tmp_path / "handout",
            systems,
        )
