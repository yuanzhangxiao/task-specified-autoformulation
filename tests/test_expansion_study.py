"""A whole study: files that belong together, both kinds of score, and a safe repeat."""

import csv
import json
import shutil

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
        (lambda c: c["components"][0].update(measure="best"), "faulty: 'best'"),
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
    path = next((root / "submissions" / "model").iterdir())
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="already holds something else"):
        evaluate.score(root, out)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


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
    with pytest.raises(ValueError, match="must not lie inside the study"):
        build({}, handout=tmp_path / "study" / "handout")
    inside = lock_schedules.Path(study.__file__).parent / "study-x"
    with pytest.raises(ValueError, match="outside every Git repository"):
        build({}, root=inside)
    assert not inside.exists() and not (tmp_path / "study").exists()
