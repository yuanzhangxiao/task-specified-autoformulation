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

from autoformalism.benchmarks.audited_release import seal
from autoformalism.benchmarks.expansion import simulate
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
    few_methods,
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
        few_methods(patch)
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


def _digests(root):
    """What was published before the forecasts and before the score."""
    names = ("design.json", evaluate.RECEIVED)
    return tuple(
        content_sha256(json.loads((root / "study" / n).read_text())) for n in names
    )


def _score(root, final=False):
    """Receive and score, as an honest custodian or somebody who cheats would."""
    for old in (evaluate.RECEIVED, evaluate.SCORED):
        (root / "study" / old).unlink(missing_ok=True)
    shutil.rmtree(root / "results", ignore_errors=True)
    digest = content_sha256(json.loads((root / "study" / "design.json").read_text()))
    receipt = evaluate.receive(root / "study", digest, final)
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


def _repeat(root, new=None, digests=None, value=lambda: VALUE):
    """Without ``digests`` the cheat has also changed the ones in the repository."""
    said, folder = [], root.parent / "repeat"
    shutil.rmtree(folder, ignore_errors=True)
    fine = repeat.repeat(
        announce.read(root / "announcement.json"),
        [root / "models.csv"],
        root / "commitment.json",
        root / "study",
        root / "results",
        folder,
        digests or _digests(root),
        value,
        lambda: EARLIER + timedelta(hours=3),
        new,
        A8,
        said.append,
    )
    lines = {line[10:].split(":")[0]: line for line in said}
    assert fine == (not _differs(lines))
    return lines


def _differs(lines):
    return {name for name, line in lines.items() if line.startswith("DIFFERS")}


def _change(path, change):
    """Edit a JSON file, sealed or not. Returns the digest of its content."""
    value = json.loads(path.read_text())
    sealed = isinstance(value, dict) and value.keys() == {"sha256", "value"}
    content = value["value"] if sealed else value
    change(content)
    path.unlink()
    if sealed:
        seal(path, content)
    else:
        path.write_text(json.dumps(content))
    return content_sha256(content)


# ----------------------------------------------------------------- an honest final test
def test_the_result_names_the_round_and_the_time(finished):
    """A round of the past used to look like any other final test."""
    result = json.loads((finished / "results" / "result.json").read_text())
    assert result["drawn_from"] == {"round": ROUND, "time": "2024-12-21T17:49:24Z"}
    handed = [p.read_text() for p in (finished / "handout").rglob("*.json")]
    for secret in (KEY, VALUE["randomness"], VALUE["signature"]):
        assert not any(secret in text for text in handed)


def test_an_honest_test_can_be_repeated_to_the_last_digit(copy):
    lines = _repeat(copy, copy / "study" / "submissions")
    assert not _differs(lines)
    assert "existed at 2024-12-19T20:49:24Z, the round" in lines["time stamp"]
    assert "3 methods, as announced" in lines["lists of models"]
    assert "the same versions and last digits" in lines["this computer"]
    assert "largest difference 0 of a curve" in lines["true answers"]
    assert "3 files, as sealed" in lines["hand-ins"]
    assert "8 files, largest difference 0" in lines["results"]
    assert "3 of 3 methods, largest difference 0 SD" in lines["forecasts"]
    for name in ("commitment.json", "study/design.json", "study/protocol.json"):
        ours, theirs = copy.parent / "repeat" / name, copy / name
        assert ours.read_bytes() == theirs.read_bytes()
    for path in (copy / "results").iterdir():
        assert (copy.parent / "repeat/results" / path.name).read_bytes() == (
            path.read_bytes()
        )


@pytest.fixture
def other_computer(monkeypatch):
    """The same code with other last digits of the inputs, and so of all outputs."""
    knots = simulate.event_knots
    for module in (simulate, custodian):
        monkeypatch.setattr(module, "event_knots", lambda *w: knots(*w) * (1 + 1e-14))
    now = provenance.record()
    now["environment"]["matrix library"] = "another one"
    monkeypatch.setattr(provenance, "record", lambda: json.loads(json.dumps(now)))


def test_another_computer_finds_the_same_numbers(copy, other_computer):
    """No digest of a true answer is the same there, and no slot of an event."""
    lines = _repeat(copy, copy / "study" / "submissions")
    assert not _differs(lines)
    here = provenance.environment()["matrix library"]
    assert f"matrix library was {here} and is another one" in lines["this computer"]
    gap = float(lines["true answers"].split("difference ")[1].split()[0])
    assert 1e-15 < gap < 1e-13
    ours, theirs = (
        json.loads((root / "study" / "design.json").read_text())
        for root in (copy.parent / "repeat", copy)
    )
    (ours,), (theirs,) = ours.values(), theirs.values()
    assert all(ours["sha256"][k] != d for k, d in theirs["sha256"].items())


def test_the_official_build_needs_the_published_packet(
    finished, tmp_path, monkeypatch, other_computer
):
    announced = announce.read(finished / "announcement.json")
    places = finished / "draw", finished / "commitment.json"
    monkeypatch.setattr(provenance, "differences", lambda *_, **__: [])

    def build(name, packets=None):
        new = tmp_path / name / "study", tmp_path / name / "handout"
        return custodian.build(*places, *new, announced, A8, packets)

    with pytest.raises(ValueError, match=r"A8: the training packet made here is not"):
        build("one")
    assert build("two", finished / "study" / "packets")
    monkeypatch.setattr(agreement, "LIMIT", 1e-16)
    with pytest.raises(ValueError, match="A8: the published packet has other numbers"):
        build("three", finished / "study" / "packets")


# ---------------------------------------------------- somebody changes the true answers
def _later(answers, name, factor):
    """The truth of one event, changed from its middle on."""
    chosen = next(a for a in answers if name in a["event"])
    for k, y in chosen["targets"].items():
        chosen["targets"][k] = [*y[:300], *(v * factor for v in y[300:])]


def _exchanged(answers):
    """Two events change their slots. Their curves stay as they are."""
    a, b = (
        next(a for a in answers if name in a["event"])
        for name in ("unseen_chirp", "fast_frequency")
    )
    a["slot"], b["slot"] = b["slot"], a["slot"]


@pytest.mark.parametrize(
    ("change", "place"),
    [
        (lambda a: _later(a, "chirp", 1 + 1e-7), "/targets/infectious_fraction"),
        (_exchanged, "/slot"),
    ],
)
def test_altered_true_answers_are_found(copy, one_system, change, place):
    """Everything is sealed again, so the altered files agree with each other."""
    before = _digests(copy)
    path = copy / "study" / "answers" / f"{one_system}.json"
    digest = _change(path, lambda v: change(v["answers"]))
    _change(
        copy / "study" / "design.json",
        lambda d: d[one_system]["sha256"].update(answers=digest),
    )
    _score(copy)
    lines = _repeat(copy, copy / "study" / "submissions")  # nobody touched these
    assert _differs(lines) == {"true answers"}
    assert f"{one_system}/answers/value/answers/" in lines["true answers"]
    assert place in lines["true answers"]
    with pytest.raises(ValueError, match="differs from its published digest"):
        _repeat(copy, digests=before)  # the repository still holds the true digests


def test_an_archive_may_lose_an_empty_folder(copy, one_system):
    """Git and some archives do. A method that handed in nothing leaves one."""
    for name in ("persistence", "model.s0"):
        (copy / "study" / "submissions" / name / f"{one_system}.json").unlink()
    _score(copy, final=True)
    (copy / "study" / "submissions" / "persistence").rmdir()
    assert not _differs(_repeat(copy))


def test_files_that_nobody_reads_are_named(copy):
    (copy / "study" / "truth_v2.json").write_text("{}")
    (copy / "results" / "summary.csv").write_text("a\n1\n")
    (copy / "results" / "paired.csv").unlink()
    lines = _repeat(copy)
    assert "study/truth_v2.json is unknown or missing" in lines["true answers"]
    assert _differs(lines) == {"true answers", "results"}
    assert "No such file" in lines["results"]


# ---------------------------------------------------------- somebody changes the result
def _reseal_tables(copy):
    """Write the digests of the tables again, as somebody who cheats would."""
    tables = sorted((copy / "results").glob("*.csv"))
    digests = {p.name: sha256(p.read_bytes()).hexdigest() for p in tables}
    _change(
        copy / "results" / "result.json", lambda r: r["tables_sha256"].update(digests)
    )


def _table(copy, name, change):
    """Edit the cells of a table, with its head as the first row."""
    path = copy / "results" / name
    rows = [line.split(",") for line in path.read_text().splitlines()]
    change(rows)
    path.write_text("\n".join(",".join(row) for row in rows) + "\n")


def _better(rows):
    place = rows[0].index("nmse")
    rows[1][place] = repr(float(rows[1][place]) / 2)


def _column_twice(rows):
    """pandas shows the first column of a name, Python's own reader the last."""
    place = rows[0].index("nmse")
    for i, row in enumerate(rows):
        row.insert(place, "0.001" if i else "nmse")


def _odd_number(rows):
    """Python reads 0_0.5 as 0.5. Another program may not."""
    rows[1][rows[0].index("nmse")] = "0_" + rows[1][rows[0].index("nmse")]


@pytest.mark.parametrize("change", [_better, _column_twice, _odd_number])
def test_an_edited_table_is_found(copy, change):
    _table(copy, "scores.csv", change)
    lines = _repeat(copy)
    assert _differs(lines) == {"results"}
    assert "result.json holds other digests than those of the" in lines["results"]
    _reseal_tables(copy)
    lines = _repeat(copy)
    assert _differs(lines) == {"results"} and "scores.csv/" in lines["results"]


@pytest.mark.parametrize(("size", "faulty"), [(4e-17, False), (1e-11, True)])
def test_a_reading_of_nothing_may_hold_rounding(copy, size, faulty):
    """The drift of a settled forecast is 3e-17 with one library, 4e-17 with another."""

    def noisy(result):
        rows = result["consequences"]["persistence"]
        next(r for r in rows if r["forecast"] == 0.0)["forecast"] = size

    _change(copy / "results" / "scores.json", noisy)
    assert bool(_differs(_repeat(copy))) == faulty


def test_a_table_is_written_as_the_scorer_writes_it(copy):
    """A quoted cell can hide a line break or a separator from another program."""
    path = copy / "results" / "scores.csv"
    path.write_text(path.read_text().replace("model.s0", '"model.s0"', 1))
    _reseal_tables(copy)
    lines = _repeat(copy)
    assert "scores.csv is not written as the scorer writes a table" in lines["results"]


@pytest.mark.parametrize(
    ("name", "change", "place"),
    [
        ("scores.json", lambda r: r["study"]["methods"].pop(), "study/methods"),
        (
            "scores.json",
            lambda r: r["scores"]["persistence"]["suite"]["all"].update(nmse=1e-3),
            "scores/persistence/suite/all/nmse",
        ),
        (
            "scores.json",
            lambda r: r["consequences"]["persistence"][0].update(outcome="match"),
            "consequences/persistence/0/outcome",
        ),
        ("result.json", lambda r: r.update(methods=["persistence"]), "methods"),
        ("result.json", lambda r: r.update(drawn_from=None), "drawn_from"),
        ("result.json", lambda r: r.update(formal=False), "formal"),
        ("result.json", lambda r: r.update(design_sha256="0"), "design_sha256"),
        ("result.json", lambda r: r.update(announcement_sha256="0"), "announcement"),
        ("result.json", lambda r: r.update(commitment_sha256="0"), "commitment"),
        (
            "result.json",
            lambda r: r.update(changes_since_the_study_was_built=["x"]),
            "changes_since_the_study_was_built",
        ),
        ("result.json", lambda r: r.update(note="better"), "other fields"),
    ],
)
def test_an_edited_result_is_found(copy, name, change, place):
    _change(copy / "results" / name, change)
    lines = _repeat(copy)
    assert _differs(lines) == {"results"} and place in lines["results"]


def test_a_score_before_the_seal_cannot_call_itself_formal(copy):
    """The published study itself says that a score came first."""
    _change(copy / "study" / evaluate.SCORED, lambda v: v.update(received_sha256=None))
    lines = _repeat(copy)
    assert _differs(lines) == {"hand-ins", "results"}
    assert "or came before the seal" in lines["hand-ins"]
    assert "result.json/formal" in lines["results"]


# ---------------------------------------------------- somebody changes what came before
@pytest.mark.parametrize(
    ("change", "words"),
    [
        (lambda c: c["drawn_from"].update(value=FORGED), "commitment/drawn_from/value"),
        (lambda c: c["schedule_sha256"].update(A8="0" * 64), "commitment/schedule_sha"),
        (lambda c: c["source"].update(clean=False), "commitment/source/clean"),
    ],
)
def test_another_draw_is_found(copy, change, words):
    _change(copy / "commitment.json", change)
    lines = _repeat(copy)
    assert {"draw", "true answers", "results"} == _differs(lines)
    assert words in lines["draw"]


def test_a_correction_that_changes_the_events_is_found(copy, monkeypatch):
    """The present code agrees with the commitment. The announced code does not."""

    def ask(commit, question, *words):
        other = lock_schedules.schedule_digests("another key " + "0" * 32)
        return other if words else provenance.record()["files"]

    monkeypatch.setattr(provenance, "ask", ask)
    lines = _repeat(copy)
    assert _differs(lines) == {"draw"}
    assert "are not those that the announced code draws" in lines["draw"]


def test_no_step_hides_the_others(copy):
    """The relays are silent. Everything that does not need them is still compared."""

    def silent():
        raise OSError("no route")

    lines = _repeat(copy, value=silent)
    assert _differs(lines) == {"draw", "true answers"}
    assert "no route" in lines["draw"] and "8 files" in lines["results"]


def test_an_announcement_after_the_round_is_found(finished):
    announced = announce.read(finished / "announcement.json")
    for moment, late in ((MOMENT - timedelta(seconds=1), False), (MOMENT, True)):
        assert bool(repeat.in_time(announced, moment)[1]) == late


def test_other_lists_of_models_are_found(copy):
    announced, path = announce.read(copy / "announcement.json"), copy / "models.csv"
    text = path.read_text()
    assert repeat.lists(announced, [path])[1] == []
    path.write_text(text.replace(text.splitlines()[1].split(",")[3], "0" * 64))
    _, faults = repeat.lists(announced, [path])
    assert faults == ["methods/model.s0/models_sha256 is not what the lists give"]
    path.write_text("\n".join(text.splitlines()[:2]) + "\n")
    _, faults = repeat.lists(announced, [path])
    assert faults == ["methods (other fields) is not what the lists give"]


def test_other_code_is_found(copy, monkeypatch):
    announced = announce.read(copy / "announcement.json")
    public = lock_schedules.read_commitment(copy / "commitment.json")
    assert repeat.code(announced, public) == ("the announced one", [])
    monkeypatch.setattr(provenance, "changed_files", lambda _: ["x.py"])
    _, faults = repeat.code(announced, public)
    assert faults == ["x.py is not the file of the final test"]
    corrected = public | {"correction": {"changed_files": ["x.py"]}}
    assert repeat.code(announced, corrected) == ("corrected in 1 files", [])
    monkeypatch.setattr(provenance, "changed_files", lambda _: [])
    assert repeat.code(announced, corrected)[1]  # the corrected code is needed
    for field, value in (("trees", {}), ("files", {}), ("clean", False)):
        other = announced | {"source": announced["source"] | {field: value}}
        _, faults = repeat.code(other, public)
        assert faults == [f"the announcement does not describe the commit {'a' * 40}"]


# --------------------------------------------------------- somebody changes a hand-in
def _worse(copy, one_system):
    path = copy / "study" / "submissions" / "model.s1" / f"{one_system}.json"
    document = json.loads(path.read_text())
    slots = list(document["events"])
    for y in document["events"][slots[0]]["targets"].values():
        y[5:] = [v * 1.01 for v in y[5:]]
    document["events"][slots[1]] = {"failed": "the solver stopped"}
    path.write_text(json.dumps(document))


def test_an_exchanged_hand_in_is_found(copy, one_system):
    """After the seal, after the score, and before the seal."""
    new, before = copy.parent / "new", _digests(copy)
    shutil.copytree(copy / "study" / "submissions", new)
    _worse(copy, one_system)
    lines = _repeat(copy, new)
    assert _differs(lines) == {"hand-ins", "results", "forecasts"}
    assert "changed after receipt" in lines["hand-ins"]
    first = (copy / "study" / evaluate.SCORED).read_bytes()
    _score(copy)  # sealed and scored again
    lines = _repeat(copy, new, before)
    assert _differs(lines) == {"hand-ins", "results", "forecasts"}
    assert "is not the one that was published before the score" in lines["hand-ins"]
    (copy / "study" / evaluate.SCORED).write_bytes(first)
    lines = _repeat(copy)
    assert _differs(lines) == {"hand-ins", "results"}
    assert "the first score had other hand-ins" in lines["hand-ins"]
    assert "result.json/formal" in lines["results"]
    _score(copy)
    lines = _repeat(copy, new)  # as if it had never been otherwise
    assert _differs(lines) == {"forecasts"}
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
    assert repeat.not_repeated(copy / "study", new) == ["model.s1", "persistence"]


# ------------------------------------------------------------------------ the command
@pytest.fixture
def command(copy, monkeypatch):
    """Run the command on the published files, with further options."""
    monkeypatch.setattr(lock_schedules, "announced_value", lambda *_: VALUE)
    monkeypatch.setattr(repeat.repeat, "__defaults__", (None, A8, print))
    design, received = _digests(copy)
    words = ["x", "--announcement", f"{copy}/announcement.json"]
    words += ["--models", f"{copy}/models.csv"]
    words += ["--commitment", f"{copy}/commitment.json", "--study", f"{copy}/study"]
    words += ["--results", f"{copy}/results", "--design-sha256", design]
    words += ["--received-sha256", received]

    def run(*more, folder=copy.parent / "repeat"):
        shutil.rmtree(copy.parent / "repeat", ignore_errors=True)
        monkeypatch.setattr("sys.argv", [*words, "--folder", f"{folder}", *more])
        repeat.main()

    return run


def test_the_command_says_what_was_not_checked(copy, command, monkeypatch, capsys):
    with monkeypatch.context() as stamped:
        stamped.setattr(repeat.stamp, "existed", lambda path: EARLIER)
        command("--forecasts", f"{copy}/study/submissions")
    said = capsys.readouterr().out.splitlines()
    assert said[-1] == "the final test was repeated: the same result"
    command("--no-stamp")
    said = capsys.readouterr().out.splitlines()
    assert said[-3:] == [
        "the final test was repeated: the same result",
        "but the time stamp was not looked at",
        "but the forecasts of 3 methods were not repeated",
    ]
    known = {"reason": "a typo", "a_score_was_known": True}
    (last,) = repeat.unchecked({"source": {"commit": "c"}}, {"correction": known}, [])
    assert "was corrected after somebody knew a score: a typo" in last


def test_the_command_ends_with_one_clear_sentence(copy, command, capsys):
    with pytest.raises(SystemExit, match="NOT the same result"):
        command()  # nobody stamped the announcement
    assert "announcement.json has no stamp" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="is not empty; use a new folder"):
        command(folder=copy)
    inside = provenance.ROOT / "output" / "repeat"
    with pytest.raises(SystemExit, match="lies inside a Git repository; use another"):
        command(folder=inside)
    assert not inside.exists()
    (copy / "study" / "design.json").write_text("{}")
    with pytest.raises(SystemExit, match="nothing was repeated: the design file lists"):
        command()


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


def test_a_curve_of_zeros_may_hold_rounding():
    """The resting voltage of A3 is 0 with one library and 5e-17 with another."""
    rest, nearly = [0.0] * 3, [0.0, 5e-17, 5e-17]
    assert agreement.compare(rest, nearly)[1] == [""]
    gap, places = agreement.compare(rest, nearly, floor=agreement.SMALL)
    assert 0 < gap < 1e-12 and places == []
    moved = [0.0, 0.0, 1e-11]
    assert agreement.compare(rest, moved, floor=agreement.SMALL)[1] == [""]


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
