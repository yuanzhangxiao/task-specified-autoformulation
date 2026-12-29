"""Anybody can repeat the final test from its published files, on any computer.

A8 stands in for the nine systems, and all hand-ins are invented.
"""

import json
import shutil
from datetime import timedelta
from hashlib import sha256
from math import inf
from types import SimpleNamespace

import numpy as np
import pytest

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.benchmarks.expansion.systems import SYSTEMS
from autoformalism.fitting.public_fitting import content_sha256
from scripts.benchmark_expansion import (
    agreement,
    announce,
    custodian,
    evaluate,
    lock_schedules,
    provenance,
    repeat,
    study,
)
from tests.expansion_final import (
    EARLIER,
    FORGED,
    KEY,
    MOMENT,
    ROUND,
    VALUE,
    clean,
    method,
    table,
)

A8 = {"A8": SYSTEMS["A8"]}
WORDS = "commit x, 8 January 2027"


@pytest.fixture(scope="module", autouse=True)
def one_system(tmp_path_factory):
    """One registered packet, and a checkout that calls itself clean."""
    (packet,) = (p for p, s in study.primary_packets().items() if s in A8)
    path = tmp_path_factory.mktemp("halves") / "halves.json"
    path.write_text(json.dumps({"halves": {"A8": {"packet": packet}}}))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study, "REGISTERED", path)
        clean(patch)
        yield packet


@pytest.fixture(scope="module")
def finished(one_system, tmp_path_factory):
    """A final test from the announcement to the score. ``model`` is nearly exact."""
    root = tmp_path_factory.mktemp("final")
    models = {n: method(n, [one_system]) for n in ("model.s0", "model.s1")}
    announced = announce.announcement(models, ["persistence"], MOMENT, EARLIER)
    (root / "announcement.json").write_text(json.dumps(announced))
    table(root / "models.csv", models)
    drawn = lock_schedules.drawing(announced, VALUE)
    lock_schedules.lock(root / "draw", root / "commitment.json", A8, drawn)
    places = root / "draw", root / "commitment.json", root / "study", root / "handout"
    custodian.build(*places, announced, A8)
    custodian.invented_submissions(root / "study", root / "handout")
    made, name = root / "study" / "submissions", f"{one_system}.json"
    for entry, source, factor in (
        ("model.s0", "truth", 1.001),
        ("model.s1", "truth", 1.002),
        ("persistence", "still", 1.0),
    ):
        document = json.loads((made / source / name).read_text()) | {"method": entry}
        for event in document["events"].values():
            for k, y in event["targets"].items():
                event["targets"][k] = [y[0], *(v * factor for v in y[1:])]
        (made / entry / name).write_text(json.dumps(document))
    for invented in custodian.INVENTED:
        shutil.rmtree(made / invented, ignore_errors=True)
    _score(root)
    return root


def _score(root):
    """Receive and score, as an honest custodian or somebody who cheats would."""
    for old in (evaluate.RECEIVED, evaluate.SCORED):
        (root / "study" / old).unlink(missing_ok=True)
    shutil.rmtree(root / "results", ignore_errors=True)
    digest = content_sha256(json.loads((root / "study" / "design.json").read_text()))
    receipt = evaluate.receive(root / "study", digest)
    evaluate.score(root / "study", root / "results", digest, WORDS, receipt)
    assert json.loads((root / "results" / "result.json").read_text())["formal"]


@pytest.fixture
def copy(finished, tmp_path):
    """The published files, to be changed by somebody."""
    for name in ("study", "results"):
        shutil.copytree(finished / name, tmp_path / "published" / name)
    for name in ("announcement.json", "models.csv", "commitment.json"):
        shutil.copy(finished / name, tmp_path / "published" / name)
    return tmp_path / "published"


def _repeat(root, new=None, value=VALUE):
    said = []
    fine = repeat.repeat(
        announce.read(root / "announcement.json"),
        [root / "models.csv"],
        root / "commitment.json",
        root / "study",
        root / "results",
        root.parent / "repeat",
        lambda: value,
        lambda: EARLIER + timedelta(hours=3),
        new,
        A8,
        said.append,
    )
    return fine, {line[10:].split(":")[0]: line for line in said}


def _differs(lines):
    return {name for name, line in lines.items() if line.startswith("DIFFERS")}


# ----------------------------------------------------------------- an honest final test
def test_the_result_names_the_round_and_the_time(finished):
    """A round of the past used to look like any other final test."""
    result = json.loads((finished / "results" / "result.json").read_text())
    assert result["drawn_from"] == {"round": ROUND, "time": "2024-12-21T17:49:24Z"}
    handed = [p.read_text() for p in (finished / "handout").rglob("*.json")]
    for secret in (KEY, VALUE["randomness"], VALUE["signature"]):
        assert not any(secret in text for text in handed)


def test_an_honest_test_can_be_repeated_to_the_last_digit(copy):
    fine, lines = _repeat(copy, copy / "study" / "submissions")
    assert fine and not _differs(lines)
    assert "existed at 2024-12-19T20:49:24Z, the round" in lines["announcement"]
    assert "3 methods, as announced" in lines["lists of models"]
    assert "the announced versions and the same last digits" in lines["this computer"]
    assert "largest difference 0 of a curve" in lines["true answers"]
    assert "3 files, as sealed" in lines["hand-ins"]
    assert "6 tables, largest difference 0" in lines["tables"]
    assert "3 of 3 methods, largest difference 0 SD" in lines["forecasts"]
    for name in ("commitment.json", "study/design.json", "study/protocol.json"):
        ours, theirs = copy.parent / "repeat" / name, copy / name
        assert ours.read_bytes() == theirs.read_bytes()


@pytest.fixture
def other_computer(monkeypatch):
    """The same code with other last digits, as another matrix library gives them."""
    integrate = custodian.integrate

    def nearly(*words):
        run = integrate(*words)
        for y in run.outputs.values():
            y[:, 1:] *= 1 + 1e-14
        return run

    monkeypatch.setattr(custodian, "integrate", nearly)
    now = provenance.record()
    now["environment"]["matrix library"] = "another one"
    monkeypatch.setattr(provenance, "record", lambda: json.loads(json.dumps(now)))


def test_another_computer_finds_the_same_numbers(copy, other_computer):
    """No digest of a true answer is the same there. That used to end in a traceback."""
    fine, lines = _repeat(copy, copy / "study" / "submissions")
    assert fine and not _differs(lines)
    assert "matrix library was accelerate" in lines["this computer"].replace(
        provenance.environment()["matrix library"], "accelerate"
    )
    assert "largest difference 1e-14 of a curve" in lines["true answers"]
    ours, theirs = copy.parent / "repeat" / "study", copy / "study"
    assert (ours / "design.json").read_bytes() != (theirs / "design.json").read_bytes()


def test_the_official_build_needs_the_published_packet(
    finished, one_system, tmp_path, monkeypatch, other_computer
):
    announced = announce.read(finished / "announcement.json")
    places = finished / "draw", finished / "commitment.json"
    monkeypatch.setattr(provenance, "differences", lambda *_: [])

    def build(name, packets=None):
        new = tmp_path / name / "study", tmp_path / name / "handout"
        return custodian.build(*places, *new, announced, A8, packets)

    with pytest.raises(ValueError, match=r"A8: the training packet made here is not"):
        build("one")
    assert build("two", finished / "study" / "packets")
    monkeypatch.setattr(agreement, "LIMIT", 1e-16)
    with pytest.raises(ValueError, match="A8: the published packet has other numbers"):
        build("three", finished / "study" / "packets")


# ------------------------------------------------------------ what somebody can change
def test_altered_true_answers_are_found(copy, one_system):
    """Everything is sealed again, so the altered files agree with each other."""
    path = copy / "study" / "answers" / f"{one_system}.json"
    answers = read_seal(path)
    chosen = next(a for a in answers["answers"] if "chirp" in a["event"])
    for k, y in chosen["targets"].items():
        chosen["targets"][k] = [*y[:300], *(v * 1.001 for v in y[300:])]
    path.unlink()
    seal(path, answers)
    design = json.loads((copy / "study" / "design.json").read_text())
    design[one_system]["sha256"]["answers"] = content_sha256(answers)
    (copy / "study" / "design.json").write_text(json.dumps(design))
    _score(copy)
    fine, lines = _repeat(copy)
    assert not fine and _differs(lines) == {"true answers"}
    assert f"answers/{one_system}.json/value/answers/" in lines["true answers"]


def test_an_edited_table_is_found(copy):
    """With its digest or without."""
    path = copy / "results" / "scores.csv"
    rows = path.read_text().splitlines()
    cells = rows[1].split(",")
    place = rows[0].split(",").index("nmse")
    cells[place] = repr(float(cells[place]) / 2)
    path.write_text("\n".join([rows[0], ",".join(cells), *rows[2:]]) + "\n")
    _, lines = _repeat(copy)
    assert _differs(lines) == {"result", "tables"}
    assert "scores.csv was changed after the score" in lines["result"]
    result = json.loads((copy / "results" / "result.json").read_text())
    result["tables_sha256"]["scores.csv"] = sha256(path.read_bytes()).hexdigest()
    (copy / "results" / "result.json").write_text(json.dumps(result))
    shutil.rmtree(copy.parent / "repeat")
    _, lines = _repeat(copy)
    assert _differs(lines) == {"tables"}
    assert "scores.csv/0/nmse" in lines["tables"]


@pytest.mark.parametrize(
    ("change", "name", "words"),
    [
        ({"formal": False, "missing_conditions": ["x"]}, "result", "is not formal: x"),
        ({"announcement_sha256": "0"}, "result", "announcement_sha256 is another one"),
        (
            {"unsettled_hand_ins": ["x"]},
            "tables",
            "unsettled_hand_ins (another length)",
        ),
        (
            {"methods": ["model.s0", "persistence"]},
            "tables",
            "methods (another length)",
        ),
        ({"drawn_from": None}, "tables", "result.json/drawn_from"),
        ({"design_sha256": "0"}, "tables", "result.json/design_sha256"),
        ({"received_sha256": "0"}, "tables", "result.json/received_sha256"),
    ],
)
def test_an_edited_result_is_found(finished, copy, change, name, words):
    path = copy / "results" / "result.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    announced = announce.read(copy / "announcement.json")
    public = lock_schedules.read_commitment(copy / "commitment.json")
    steps = {
        "result": repeat.standing(announced, public, copy / "results"),
        "tables": repeat.tables(copy / "study", copy / "results", copy / "again"),
    }
    assert any(words in fault for fault in steps[name][1])


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (lambda c: c["drawn_from"].update(value=FORGED), "drawn_from is another one"),
        (lambda c: c["schedule_sha256"].update(A8="0" * 64), "schedule_sha256 is ano"),
    ],
)
def test_another_draw_is_found(copy, change, words):
    path = copy / "commitment.json"
    public = json.loads(path.read_text())
    change(public)
    path.write_text(json.dumps(public))
    fine, lines = _repeat(copy)
    assert not fine and {"draw", "result"} <= _differs(lines)
    assert words in lines["draw"]


def test_no_step_hides_the_others(copy):
    """The relays are silent. Everything that does not need them is still compared."""

    def silent():
        raise OSError("no route")

    said = []
    places = copy / "commitment.json", copy / "study", copy / "results"
    announced = announce.read(copy / "announcement.json")
    folder = copy.parent / "repeat"
    lists = [copy / "models.csv"]
    fine = repeat.repeat(
        announced, lists, *places, folder, silent, silent, None, A8, said.append
    )
    lines = {line[10:].split(":")[0]: line for line in said}
    assert not fine and _differs(lines) == {"announcement", "draw", "true answers"}
    assert "no route" in lines["draw"] and "6 tables" in lines["tables"]


def test_an_announcement_after_the_round_is_found(finished):
    announced = announce.read(finished / "announcement.json")
    for moment, late in ((MOMENT - timedelta(seconds=1), False), (MOMENT, True)):
        assert bool(repeat.in_time(announced, moment)[1]) == late


def test_other_models_and_other_code_are_found(copy, monkeypatch):
    announced = announce.read(copy / "announcement.json")
    public = lock_schedules.read_commitment(copy / "commitment.json")
    text = (copy / "models.csv").read_text()
    first = text.splitlines()[1].split(",")[3]
    (copy / "models.csv").write_text(text.replace(first, "0" * 64))
    _, faults = repeat.models(announced, [copy / "models.csv"])
    assert faults == ["the list of model.s0 is not the announced one"]
    assert repeat.code(announced, public) == ("the announced one", [])
    monkeypatch.setattr(provenance, "changed_files", lambda _: ["x.py"])
    _, faults = repeat.code(announced, public)
    assert faults == ["x.py is not the file of the final test"]
    corrected = public | {"correction": {"changed_files": ["x.py"]}}
    assert repeat.code(announced, corrected) == ("corrected in 1 files", [])
    monkeypatch.setattr(provenance, "changed_files", lambda _: [])
    assert repeat.code(announced, corrected)[1]  # the corrected code is needed


def test_an_exchanged_hand_in_is_found(copy, one_system):
    """After the sealing by its digest, before it by repeating the forecast."""
    new = copy.parent / "new"
    shutil.copytree(copy / "study" / "submissions", new)
    path = copy / "study" / "submissions" / "model.s1" / f"{one_system}.json"
    document = json.loads(path.read_text())
    slots = list(document["events"])
    for y in document["events"][slots[0]]["targets"].values():
        y[5:] = [v * 1.01 for v in y[5:]]
    document["events"][slots[1]] = {"failed": "the solver stopped"}
    path.write_text(json.dumps(document))
    _, lines = _repeat(copy, new)
    assert _differs(lines) == {"hand-ins", "tables", "forecasts"}
    assert "changed after receipt" in lines["hand-ins"]
    _score(copy)
    shutil.rmtree(copy.parent / "repeat")
    fine, lines = _repeat(copy, new)
    assert not fine and _differs(lines) == {"forecasts"}
    assert lines["forecasts"].count("model.s1, A8, ") == 2
    assert "valid and not failed" in lines["forecasts"]
    assert "training SD" in lines["forecasts"]


def test_new_forecasts_may_differ_by_their_accuracy(copy, one_system):
    new, cases = copy.parent / "new", study.load(copy / "study")[0]
    assert repeat.forecasts(copy / "study", new, cases)[1] == [
        "there is no folder of an announced method"
    ]
    source = copy / "study" / "submissions" / "model.s0" / f"{one_system}.json"
    (new / "model.s0").mkdir(parents=True)
    document = json.loads(source.read_text())
    sd = min(cases[0].fitting.scales.values())
    for shift, faulty in ((5e-4, False), (5e-3, True)):
        moved = json.loads(json.dumps(document))
        for event in moved["events"].values():
            for y in event["targets"].values():
                y[7] += shift * sd
        (new / "model.s0" / source.name).write_text(json.dumps(moved))
        said, faults = repeat.forecasts(copy / "study", new, cases)
        assert bool(faults) == faulty and said.startswith("1 of 3 methods")


# ------------------------------------------------------------------------ the command
def test_the_command_ends_with_one_clear_sentence(copy, monkeypatch, capsys):
    words = ["x", "--announcement", f"{copy}/announcement.json"]
    words += ["--models", f"{copy}/models.csv"]
    words += ["--commitment", f"{copy}/commitment.json", "--study", f"{copy}/study"]
    words += ["--results", f"{copy}/results", "--folder", f"{copy.parent}/repeat"]
    monkeypatch.setattr("sys.argv", words)
    monkeypatch.setattr(lock_schedules, "announced_value", lambda *_: VALUE)
    monkeypatch.setattr(repeat.repeat, "__defaults__", (None, A8, print))
    with monkeypatch.context() as stamped:
        stamped.setattr(repeat.stamp, "existed", lambda path: EARLIER)
        repeat.main()
    said = capsys.readouterr().out.splitlines()
    assert said[-1] == "the final test was repeated: the same result"
    with pytest.raises(SystemExit, match="is not empty; use a new folder"):
        repeat.main()
    shutil.rmtree(copy.parent / "repeat")
    with pytest.raises(SystemExit, match="NOT the same result"):
        repeat.main()  # nobody stamped the announcement
    assert "announcement.json has no stamp" in capsys.readouterr().out
    shutil.rmtree(copy.parent / "repeat")
    monkeypatch.setattr("sys.argv", [*words, "--no-stamp"])
    repeat.main()
    assert "stamp of the announcement was not checked" in capsys.readouterr().out
    shutil.rmtree(copy.parent / "repeat")
    (copy / "results" / "paired.csv").write_text("first,second\n")
    with pytest.raises(SystemExit, match="NOT the same result"):
        repeat.main()
    (copy / "study" / "design.json").write_text("{}")
    shutil.rmtree(copy.parent / "repeat")
    with pytest.raises(SystemExit, match="nothing was repeated: the design file lists"):
        repeat.main()


# ----------------------------------------------------------- numbers of two computers
def test_only_the_last_digits_may_differ():
    one = {"a": [1.0, -2.0, 0.0], "b": {"c": "x", "n": 3, "on": True}, "d": []}
    assert agreement.compare(one, json.loads(json.dumps(one))) == (0.0, [])
    near = one | {"a": [1.0 + 1e-12, -2.0, 1e-13]}  # relative to 2, not to 0
    gap, places = agreement.compare(one, near)
    assert gap == pytest.approx(5e-13, rel=1e-3) and places == []
    for change, place in (
        ({"a": [1.0, -2.0, 1e-8]}, "a"),
        ({"a": [1.0, -2.0]}, "a (another length)"),
        ({"a": [1.0, -2.0, inf]}, "a"),
        ({"a": [1.0, -2.0, "0.0"]}, "a/2"),
        ({"b": {"c": "y", "n": 3, "on": True}}, "b/c"),
        ({"b": {"c": "x", "n": 4, "on": True}}, "b/n"),
        ({"b": {"c": "x", "n": 3, "on": 1}}, "b/on"),
        ({"b": {"c": "x", "n": 3}}, "b (other fields)"),
        ({"d": None}, "d"),
    ):
        assert agreement.compare(one, one | change)[1] == [place]
    assert agreement.compare(one, one | {"b": 0}, {"b"}) == (0.0, [])
    assert agreement.compare([inf, 1.0], [inf, 1.0]) == (0.0, [])
    assert agreement.compare(0.0, 0.0) == (0.0, [])


def test_the_fingerprint_sees_another_last_digit(monkeypatch):
    before = provenance.arithmetic()
    assert provenance.arithmetic() == before and len(before) == 16
    integrate = provenance.integrate

    def nearly(*words):
        run = integrate(*words)
        return SimpleNamespace(
            outputs={k: np.nextafter(y, inf) for k, y in run.outputs.items()}
        )

    monkeypatch.setattr(provenance, "integrate", nearly)
    assert provenance.arithmetic() != before
