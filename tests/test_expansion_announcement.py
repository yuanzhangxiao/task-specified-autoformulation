"""The final test is announced with all models and drawn from a public random number."""

import csv
import importlib.util
import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from itertools import combinations
from math import inf

import pytest

from autoformalism.benchmarks.expansion import accuracy, beacon, holdout
from autoformalism.benchmarks.expansion.systems import SYSTEMS
from autoformalism.fitting.public_fitting import content_sha256
from scripts.benchmark_expansion import (
    announce,
    check_round,
    custodian,
    decision,
    evaluate,
    lock_schedules,
    provenance,
    study,
)
from tests.expansion_final import (
    COMMIT,
    EARLIER,
    FORGED,
    KEY,
    MOMENT,
    ROUND,
    VALUE,
    clean,
    few_methods,
    method,
    run,
    table,
)

MISSING = decision.missing


@pytest.fixture(autouse=True)
def short_lists(monkeypatch):
    few_methods(monkeypatch)


# --------------------------------------------------------------------- the beacon
def test_a_round_and_its_time_belong_together():
    assert beacon.time_of(ROUND) == MOMENT and beacon.first_round(MOMENT) == ROUND
    assert beacon.first_round(MOMENT + timedelta(seconds=1)) == ROUND + 1
    assert beacon.first_round(MOMENT - timedelta(seconds=3)) == ROUND - 1
    assert beacon.time_of(1).timestamp() == beacon.GENESIS
    with pytest.raises(ValueError, match="with its zone"):
        beacon.first_round(datetime(2027, 1, 6, 20))
    for wrong in (0, -1, 1.5, True, "1"):
        with pytest.raises(ValueError, match="is no round"):
            beacon.time_of(wrong)


@pytest.mark.parametrize(
    ("value", "words"),
    [
        (VALUE | {"round": ROUND + 1}, "this is not round 14000000"),
        (VALUE | {"round": float(ROUND)}, "this is not round 14000000"),
        (VALUE | {"round": str(ROUND)}, "this is not round 14000000"),
        ([VALUE], "this is not round 14000000"),
        ({k: v for k, v in VALUE.items() if k != "signature"}, "has no signature"),
        (VALUE | {"randomness": "ab"}, "has no randomness"),
        (VALUE | {"randomness": KEY}, "is not that of its signature"),
        (VALUE | {"signature": "0" * 96}, "is not that of its signature"),
    ],
)
def test_a_value_has_to_belong_to_its_round(value, words):
    with pytest.raises(ValueError, match=words):
        beacon.check(value, ROUND)


def test_the_key_depends_on_the_round_only():
    assert beacon.key(VALUE | {"relay": "x"}) == beacon.key(VALUE) == KEY
    other = "0" * 96
    value = {"round": ROUND, "signature": other}
    value["randomness"] = sha256(bytes.fromhex(other)).hexdigest()
    assert beacon.key(value) != KEY


def test_every_relay_has_to_give_the_same_value():
    asked = []

    def agree(url):
        asked.append(url)
        return VALUE | {"note": len(asked)}

    assert beacon.fetch(ROUND, agree) == VALUE
    assert len(asked) == 2 and all(
        f"/{beacon.CHAIN}/public/{ROUND}" in u for u in asked
    )
    other = {"round": ROUND, "signature": "0" * 96}
    other["randomness"] = sha256(bytes(48)).hexdigest()
    with pytest.raises(ValueError, match="give different values"):
        beacon.fetch(ROUND, lambda url: VALUE if "cloudflare" in url else other)

    def silent(url):
        raise OSError("no route")

    with pytest.raises(ValueError, match="gave no answer, try again: no route"):
        beacon.fetch(ROUND, silent)
    future = beacon.first_round(datetime.now(UTC) + timedelta(days=1))
    with pytest.raises(ValueError, match=f"round {future} comes out at"):
        beacon.fetch(future, agree)


# --------------------------------------------------------------- the announcement
@pytest.fixture
def models():
    """Two repetitions of a method and one other, each with nine models."""
    packets = sorted(study.primary_packets())
    return {n: method(n, packets) for n in ("pysr.s0.common", "pysr.s1.common", "own")}


def _announced(models, **changes):
    return announce.announcement(models, ["persistence"], MOMENT, EARLIER) | changes


def test_lists_of_models_are_read_as_the_methods_write_them(models, tmp_path):
    parts = ({k: models[k] for k in ks} for ks in (["own"], sorted(models)[1:]))
    first = table(tmp_path / "a.csv", next(parts), "method")
    second = table(tmp_path / "b.csv", next(parts))
    assert announce.read_models([first, second]) == models
    with pytest.raises(ValueError, match="own is listed twice"):
        announce.read_models([first, second, first])
    head, good = "entry,packet,sha256,program", "0" * 64
    for lines, words in (
        (["m,p,n/a,x"], "m has no digest for p"),
        ([f"m,p,{good},"], "m needs one program for all packets"),
        ([f"m,p,{good},{COMMIT}", f"m,q,{good},{COMMIT} b"], "m needs one program"),
        ([f"m,p,{good},see email"], "the program of m needs its full commit"),
        ([f"m,p,{good},commit {COMMIT[:9]}"], "the program of m needs its full commit"),
    ):
        (tmp_path / "c.csv").write_text("\n".join([head, *lines]))
        with pytest.raises(ValueError, match=words):
            announce.read_models([tmp_path / "c.csv"])
    for text in ("", f"entry,packet,sha256\nm,p,{good}\n"):
        (tmp_path / "d.csv").write_text(text)
        with pytest.raises(ValueError, match="needs the columns"):
            announce.read_models([tmp_path / "d.csv"])


def test_an_announcement_names_every_model_the_code_and_the_round(models, tmp_path):
    found = _announced(models)
    assert found["purpose"] == study.FINAL
    assert list(found["methods"]) == sorted([*models, "persistence"])
    assert found["methods"]["persistence"] == {
        "models_sha256": None,
        "program": "the announced code",
    }
    assert found["methods"]["own"] == {
        "models_sha256": content_sha256(models["own"]["models"]),
        "program": f"commit {COMMIT}: forecast own",
    }
    assert (found["beacon"]["round"], found["beacon"]["time"], found["written"]) == (
        ROUND,
        "2024-12-21T17:49:24Z",
        "2024-12-19T17:49:24Z",
    )
    assert found["source"] == provenance.record()
    path = tmp_path / "announcement.json"
    path.write_text(json.dumps(found))
    assert announce.read(path) == found
    changed = models["own"]["models"] | {next(iter(models["own"]["models"])): "0" * 64}
    for later in ({"models": changed}, {"program": f"commit {'2' * 40}"}):
        other = models | {"own": models["own"] | later}
        assert _announced(other) != found


def test_an_announcement_can_be_made_again_from_the_lists(models, tmp_path):
    """One that was written by hand could name a method with a model too few."""
    found, path = _announced(models), table(tmp_path / "m.csv", models)
    assert announce.made_again(found, [path]) == found
    digests = models["own"]["models"]
    fewer = models | {
        "own": models["own"] | {"models": dict(list(digests.items())[1:])}
    }
    by_hand = json.loads(json.dumps(found))
    by_hand["methods"]["own"]["models_sha256"] = content_sha256(fewer["own"]["models"])
    (tmp_path / "a.json").write_text(json.dumps(by_hand))
    assert announce.read(tmp_path / "a.json") == by_hand  # it looks like any other
    with pytest.raises(ValueError, match="own needs one model for each packet"):
        announce.made_again(by_hand, [table(tmp_path / "fewer.csv", fewer)])


def test_an_announcement_needs_all_models_and_a_day_of_notice(models):
    own = models["own"]["models"]
    lacking = dict(list(own.items())[1:])
    for digests in (lacking, own | {"packet_x": "0" * 64}):
        with pytest.raises(ValueError, match="own needs one model for each"):
            _announced(models | {"own": models["own"] | {"models": digests}})
    for wrong in ("own", "pysr.common", "llm_sr"):
        with pytest.raises(ValueError, match=f"{wrong} needs a list of its models"):
            announce.announcement(models, ["persistence", wrong], MOMENT, EARLIER)
    with pytest.raises(ValueError, match="each of them once"):
        announce.announcement(models, ["persistence"] * 2, MOMENT, EARLIER)
    soon = MOMENT - announce.NOTICE + timedelta(seconds=1)
    with pytest.raises(ValueError, match="at least 24 hours from now"):
        announce.announcement(models, [], MOMENT, soon)
    with pytest.raises(ValueError, match="at least 24 hours from now"):
        announce.announcement(models, [], MOMENT)  # long ago


def test_no_method_of_the_rule_can_be_left_out(monkeypatch):
    """A baseline that looks strong could otherwise drop out before the draw."""
    monkeypatch.setattr(decision, "missing", MISSING)
    packets = study.primary_packets()
    names = [run(n) for n in decision.missing([])]
    models = {n: method(n, packets) for n in names}
    found = _announced(models)
    assert len(names) == 54 and found["decides"] == decision.rule()
    assert found["decides"]["pipeline"] == "orion_static.gpt-oss-120b"
    for lost, words in (
        (["sindy.s0.common"], "no list holds sindy.common, which the rule compares"),
        (
            [n for n in names if n.startswith("d3.gemma")],
            "no list holds d3.gemma-4-31b-it.common, and 1 more, which",
        ),
    ):
        with pytest.raises(ValueError, match=words):
            _announced({k: v for k, v in models.items() if k not in lost})


def test_no_correction_can_change_what_decides(models, tmp_path, monkeypatch):
    """Everybody reads the announcement with the code that they have."""
    path = tmp_path / "a.json"
    path.write_text(json.dumps(_announced(models)))
    announce.read(path)
    changes = {"ENOUGH": 7, "PIPELINE": "orion_other", "BUDGETS": ("published",)}
    changes |= {"MODELS": decision.MODELS[::-1], "BASELINES": {"sindy": False}}
    for name, value in changes.items():
        with monkeypatch.context() as later:
            later.setattr(decision, name, value)
            with pytest.raises(ValueError, match="has another rule than the announced"):
                announce.read(path)


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (lambda v: v.pop("source"), "is no announcement"),
        (lambda v: v.pop("decides"), "is no announcement"),
        (lambda v: v["decides"]["baselines"].pop(), "has another rule than the announ"),
        (lambda v: v.update(purpose=study.REHEARSAL), "announces something else"),
        (lambda v: v.update(methods=[]), "no usable list of methods"),
        (lambda v: v["methods"].update(a="0" * 64), "no usable list of methods"),
        (lambda v: v["methods"].update(own=None), "own needs its models and its"),
        (lambda v: v["methods"]["own"].update(program=" "), "own names no program"),
        (lambda v: v["methods"]["own"].update(program="mail"), "own names no program"),
        (lambda v: v.update(written="2024-12-20T18:00:00Z"), "came out too soon after"),
        (lambda v: v.update(written="2024-12-19"), "does not match format"),
        (lambda v: v.update(written=None), "does not match format"),
        (lambda v: v["source"].pop("commit"), "does not say which code belongs to it"),
        (lambda v: v["source"].update(commit="--output=x"), "does not say which code"),
        (
            lambda v: v["methods"]["own"].update(
                models_sha256=None, program="the announced code"
            ),
            "own has no digest of its models",
        ),
        (lambda v: v["source"].pop("files"), "does not say which code belongs to it"),
        (lambda v: v["methods"]["own"].update(models_sha256=None), "no digest of its"),
        (lambda v: v["beacon"].pop("chain"), "names no round"),
        (lambda v: v["beacon"].update(chain="0"), "does not belong to its time or"),
        (lambda v: v["beacon"].update(round=ROUND + 1), "does not belong to its time"),
        (lambda v: v["beacon"].update(round="x"), "is no round"),
    ],
)
def test_an_announcement_that_was_changed_is_refused(models, tmp_path, change, words):
    found = _announced(models)
    change(found)
    (tmp_path / "a.json").write_text(json.dumps(found))
    with pytest.raises(ValueError, match=words):
        announce.read(tmp_path / "a.json")


def test_the_command_announces_once_from_a_clean_checkout(
    models, tmp_path, monkeypatch, capsys
):
    path, listed = tmp_path / "announcement.json", table(tmp_path / "m.csv", models)
    at = f"{datetime.now(UTC) + timedelta(days=2):%Y-%m-%dT%H:%M}"
    words = ["x", "--models", f"{listed}", "--announcement", f"{path}"]
    dirty = provenance.record() | {"commit": "a" * 40, "clean": False}
    monkeypatch.setattr("sys.argv", [*words, "--at", f"{at}Z"])
    with monkeypatch.context() as now:
        now.setattr(provenance, "record", lambda: dirty)
        with pytest.raises(SystemExit, match="nothing was announced: the checkout"):
            announce.main()
    clean(monkeypatch)
    announce.main()
    assert "3 methods, commit aaaa" in capsys.readouterr().out
    assert announce.read(path)["methods"].keys() == models.keys()
    with pytest.raises(SystemExit, match="an announcement is final"):
        announce.main()
    monkeypatch.setattr("sys.argv", [*words, "--at", at])
    with pytest.raises(SystemExit):
        announce.main()
    assert "add the zone" in capsys.readouterr().err


# --------------------------------------------------------------------- the draw
A8 = {"A8": SYSTEMS["A8"]}


@pytest.fixture
def drawn(models):
    return lock_schedules.drawing(_announced(models), VALUE)


def test_everybody_draws_the_same_test(drawn, tmp_path):
    one, two = (
        lock_schedules.lock(tmp_path / f"p{i}", tmp_path / f"c{i}.json", A8, drawn)
        for i in range(2)
    )
    assert one == two and one["purpose"] == study.FINAL and one["correction"] is None
    assert one["drawn_from"]["value"] == VALUE
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    for path in files:
        if "p0" in path.parts:
            twin = tmp_path / "p1" / path.relative_to(tmp_path / "p0")
            assert path.read_bytes() == twin.read_bytes()
    rows = holdout.load(
        A8["A8"], tmp_path / "p0/schedules/A8.json", one["schedule_sha256"]["A8"]
    )
    assert rows == holdout.draw(A8["A8"], KEY) != holdout.development(A8["A8"])


def test_a_draw_belongs_to_one_announcement_and_to_no_rehearsal(
    models, drawn, tmp_path
):
    lock_schedules.lock(tmp_path / "p", tmp_path / "c.json", A8, drawn)
    other = _announced({"own": models["own"]})
    assert lock_schedules.drawing(other, VALUE)["key"] == drawn["key"]  # the same test
    with pytest.raises(ValueError, match="another round or announcement"):
        lock_schedules.lock(
            tmp_path / "p",
            tmp_path / "c.json",
            A8,
            lock_schedules.drawing(other, VALUE),
        )
    places = tmp_path / "study", tmp_path / "handout"
    with pytest.raises(ValueError, match="drawn for another announcement"):
        custodian.build(tmp_path / "p", tmp_path / "c.json", *places, other, A8)
    with pytest.raises(ValueError, match="were locked for a final test"):
        custodian.build(tmp_path / "p", tmp_path / "c.json", *places, ["m"], A8)
    lock_schedules.lock(tmp_path / "r", tmp_path / "d.json", A8)
    with pytest.raises(ValueError, match="belongs to a rehearsal"):
        lock_schedules.lock(tmp_path / "r", tmp_path / "e.json", A8, drawn)
    with pytest.raises(ValueError, match="were locked for a rehearsal"):
        custodian.build(
            tmp_path / "r", tmp_path / "d.json", *places, _announced(models), A8
        )
    assert not places[0].exists()


def test_a_draw_needs_the_announced_round(models):
    with pytest.raises(ValueError, match="this is not round 14000000"):
        lock_schedules.drawing(_announced(models), VALUE | {"round": ROUND + 1})


def test_a_later_commit_without_code_gives_the_same_files(drawn, tmp_path, monkeypatch):
    """Publishing a digest makes a commit. That used to change every later digest."""
    now = provenance.record()
    for commit in ("a" * 40, "b" * 40):
        state = now | {"commit": commit}
        monkeypatch.setattr(provenance, "record", lambda s=state: s)
        lock_schedules.lock(tmp_path / commit, tmp_path / f"{commit}.json", A8, drawn)
        study.register(tmp_path / f"study_{commit}", {}, ["m"], study.FINAL)
    for name in ("{}.json", "study_{}/protocol.json"):
        one, two = (tmp_path / name.format(c * 40) for c in "ab")
        assert one.read_bytes() == two.read_bytes()
        assert "a" * 40 not in one.read_text()


def test_the_build_draws_the_events_again(models, drawn, tmp_path):
    """Another value, the public schedule or another folder used to be accepted."""
    announced, private = _announced(models), tmp_path / "p"
    lock_schedules.lock(private, tmp_path / "c.json", A8, drawn)
    public = lock_schedules.read_commitment(tmp_path / "c.json")

    def build(**changes):
        path = tmp_path / "changed.json"
        path.write_text(json.dumps(public | changes))
        places = tmp_path / "study", tmp_path / "handout"
        custodian.build(private, path, *places, announced, A8)

    origin = public["drawn_from"]
    for value, words in (
        (VALUE | {"round": ROUND + 1}, "this is not round 14000000"),
        (VALUE | {"randomness": "0" * 64}, "is not that of its signature"),
        (FORGED, "the private folder belongs to another draw"),
    ):
        with pytest.raises(ValueError, match=words):
            build(drawn_from=origin | {"value": value})
    for wrong in (None, VALUE, {"value": VALUE}):
        with pytest.raises(ValueError, match="does not say from which value it was"):
            build(drawn_from=wrong)
    path = private / "schedules" / "A8.json"
    content = json.loads(path.read_text())
    known = holdout.development(A8["A8"])
    path.write_text(json.dumps(holdout.record(A8["A8"], known, content["nonce"])))
    digest = content_sha256(json.loads(path.read_text()))
    with pytest.raises(ValueError, match="A8: its events do not follow from the drawn"):
        build(schedule_sha256={"A8": digest})
    assert not (tmp_path / "study").exists()


def test_a_correction_after_the_announcement_is_named(
    models, tmp_path, monkeypatch, capsys
):
    """The key stays. The public file says what was changed and why."""
    monkeypatch.setattr(lock_schedules, "SYSTEMS", A8)
    clean(monkeypatch)
    monkeypatch.setattr(beacon, "fetch", lambda number: VALUE)
    path = tmp_path / "announcement.json"
    path.write_text(json.dumps(_announced(models)))
    words = ["x", "--announcement", f"{path}", "--private", f"{tmp_path}/p"]
    monkeypatch.setattr("sys.argv", [*words, "--commitment", f"{tmp_path}/c.json"])
    lock_schedules.main()
    assert VALUE["randomness"] in capsys.readouterr().out
    first = lock_schedules.read_commitment(tmp_path / "c.json")
    words += ["--commitment", f"{tmp_path}/d.json"]
    said = ["--correction", "a typo in a unit", "--score-known", "no"]

    def lock(*more):
        monkeypatch.setattr("sys.argv", [*words, *more])
        lock_schedules.main()

    with pytest.raises(SystemExit, match="so there is no correction"):
        lock(*said)
    program = "scripts/state_space_baseline/run.py"  # no file of the scorer
    monkeypatch.setattr(provenance, "changed_files", lambda _: [program, "x.py"])
    refused = rf"the code is not the announced one \({program} and 1 more\)"
    for part in ([], said[:2], said[2:]):
        with pytest.raises(SystemExit, match=refused):
            lock(*part)
    lock(*said)
    assert f"not as announced: {program}" in capsys.readouterr().out
    second = lock_schedules.read_commitment(tmp_path / "d.json")
    assert second["schedule_sha256"] == first["schedule_sha256"]
    assert second["correction"] == {
        "reason": "a typo in a unit",
        "a_score_was_known": False,
        "changed_files": [program, "x.py"],
        "changed_environment": [],
    }


def test_another_computer_after_the_announcement_is_named(models, monkeypatch):
    """The message used to say that the code had changed."""
    clean(monkeypatch)
    announced = _announced(models)
    announced["source"]["environment"]["python"] = "3.12.0"
    with pytest.raises(ValueError, match=r"the computer is not .*\(python was 3\.12"):
        lock_schedules.corrected(announced)
    found = lock_schedules.corrected(announced, "an update", True)
    assert found["changed_files"] == [] and found["a_score_was_known"] is True
    assert len(found["changed_environment"]) == 1


def test_no_correction_can_change_the_events(models, tmp_path, monkeypatch):
    """A milder range with the reason "a typo" used to draw other events.

    The code of the announced commit is asked with the real key. A fixed trial would
    not be enough, because its key would be known to whoever corrects the code.
    """
    clean(monkeypatch)
    path = tmp_path / "announcement.json"
    path.write_text(json.dumps(_announced(models)))
    announced, draw = lock_schedules.schedule_digests(KEY), holdout.draw

    def milder(system, key):
        rows = draw(system, key)
        return rows[1:] + rows[:1] if (system.key, key) == ("A4", KEY) else rows

    monkeypatch.setattr(holdout, "draw", milder)
    monkeypatch.setattr(provenance, "ask", lambda *_: announced)
    monkeypatch.setattr(provenance, "changed_files", lambda _: ["holdout.py"])
    monkeypatch.setattr(beacon, "fetch", lambda number: VALUE)
    words = ["x", "--announcement", f"{path}", "--private", f"{tmp_path}/p"]
    words += ["--commitment", f"{tmp_path}/c.json", "--correction", "a typo"]
    monkeypatch.setattr("sys.argv", [*words, "--score-known", "no"])
    with pytest.raises(SystemExit, match="nothing was locked: this code draws other"):
        lock_schedules.main()
    assert not (tmp_path / "p").exists()


def test_a_draw_that_leaves_the_domain_is_a_sentence(models, tmp_path, monkeypatch):
    path = tmp_path / "announcement.json"
    clean(monkeypatch)
    path.write_text(json.dumps(_announced(models)))
    monkeypatch.setattr(beacon, "fetch", lambda number: VALUE)

    def outside(system, rows):
        raise RuntimeError("A1: a drawn event leaves the domain")

    monkeypatch.setattr(lock_schedules, "reference_statuses", outside)
    places = ["--private", f"{tmp_path}/p", "--commitment", f"{tmp_path}/c.json"]
    monkeypatch.setattr("sys.argv", ["x", "--announcement", f"{path}", *places])
    with pytest.raises(SystemExit, match="nothing was locked: A1: a drawn event leav"):
        lock_schedules.main()


def test_nothing_is_drawn_from_a_modified_checkout(models, tmp_path, monkeypatch):
    path = tmp_path / "announcement.json"
    path.write_text(json.dumps(_announced(models)))
    places = ["--private", f"{tmp_path}/p", "--commitment", f"{tmp_path}/c.json"]
    monkeypatch.setattr("sys.argv", ["x", "--announcement", f"{path}", *places])
    for state, words in (
        ({"commit": "a", "clean": False}, "differs from its commit"),
        ({"commit": None, "clean": None}, "is no Git checkout"),
    ):
        now = provenance.record() | state
        monkeypatch.setattr(provenance, "record", lambda now=now: now)
        with pytest.raises(SystemExit, match=f"nothing was locked: .*{words}"):
            lock_schedules.main()
    assert list(tmp_path.iterdir()) == [path]


# ------------------------------------------------- from the announcement to the score
def test_a_final_test_runs_from_the_announcement_to_a_formal_score(
    tmp_path, monkeypatch
):
    """Two systems stand in for nine. Nothing but the announcement names the methods."""
    systems = {k: SYSTEMS[k] for k in ("A8", "chemotaxis")}
    known = {p: s for p, s in study.primary_packets().items() if s in systems}
    halves = tmp_path / "halves.json"
    halves.write_text(
        json.dumps({"halves": {s: {"packet": p} for p, s in known.items()}})
    )
    monkeypatch.setattr(study, "REGISTERED", halves)
    clean(monkeypatch)
    for name, value in (
        ("missing", MISSING),
        ("MODELS", ("gpt-oss-120b",)),
        ("BASELINES", {"pysr": False}),
    ):
        monkeypatch.setattr(decision, name, value)
    budgets = decision.BUDGETS
    names = [f"pysr.s{i}.{b}" for b in budgets for i in (0, 1)]
    names += [f"orion_static.gpt-oss-120b.s0.{b}" for b in budgets]
    models = {n: method(n, known) for n in names}
    announced = announce.announcement(models, ["persistence"], MOMENT, EARLIER)
    private, commitment = tmp_path / "draw", tmp_path / "commitment.json"
    lock_schedules.lock(
        private, commitment, systems, lock_schedules.drawing(announced, VALUE)
    )
    root, handout = tmp_path / "study", tmp_path / "handout"
    digest = custodian.build(private, commitment, root, handout, announced, systems)
    protocol = study.protocol(root)
    assert protocol["methods"] == sorted([*names, "persistence"])
    assert protocol["announcement_sha256"] == content_sha256(announced)
    shared = " ".join(p.read_text() for p in handout.rglob("*") if p.is_file())
    assert KEY not in shared and VALUE["randomness"] not in shared
    first, _ = custodian.invented_submissions(root, handout)
    made = root / "submissions"
    sources = ("truth", "still") * 2 + ("truth",) * 2 + ("still",)
    for name, source in zip([*names, "persistence"], sources, strict=True):
        for path in sorted((made / source).glob("*.json")):
            document = json.loads(path.read_text()) | {"method": name}
            (made / name / path.name).write_text(json.dumps(document))
    for invented in custodian.INVENTED:
        folder = made / invented
        if folder.exists():
            for path in folder.iterdir():
                path.unlink()
            folder.rmdir()
    lost = json.loads((made / "pysr.s0.common" / f"{first}.json").read_text())
    slot = next(iter(lost["events"]))
    receipt = evaluate.receive(root, digest)
    out = tmp_path / "results"
    evaluate.score(root, out, digest, "commit x, 6 January 2027", receipt)
    result = json.loads((out / "result.json").read_text())
    assert (result["purpose"], result["formal"]) == (study.FINAL, True)
    assert result["announcement_sha256"] == content_sha256(announced)
    with (out / "repetitions.csv").open(newline="") as stream:
        rows = {(r["method"], r["system"]): r for r in csv.DictReader(stream)}
    whole = rows["pysr.common", evaluate.EVERY]
    assert (whole["repetitions"], whole["complete"]) == ("2", "2")
    still = float(rows["persistence", evaluate.EVERY]["nmse"])
    assert float(whole["nmse"]) == pytest.approx(still / 2) and still > 0
    assert (float(whole["lowest_nmse"]), float(whole["highest_nmse"])) == (0.0, still)
    with (out / "paired.csv").open(newline="") as stream:
        pairs = {(r["first"], r["second"]) for r in csv.DictReader(stream)}
    ours = [f"orion_static.gpt-oss-120b.{b}" for b in budgets]
    others = [*ours, "persistence", "pysr.common", "pysr.published"]
    assert pairs == set(combinations(others, 2))
    assert slot  # every request has a slot
    with (out / "decision.csv").open(newline="") as stream:
        verdicts = list(csv.DictReader(stream))
    with (out / "decision_by_system.csv").open(newline="") as stream:
        behind = list(csv.DictReader(stream))
    assert [r["budget"] for r in verdicts] == list(budgets) and len(behind) == 4
    for r in verdicts:
        assert (r["baseline"], r["pipeline_lower"], r["systems"]) == ("pysr", "2", "2")
        assert r["better_than_baseline"] == "False"  # two systems are not eight
    for r in behind:  # the median of an exact run and of one that never moves
        half = rows["pysr." + r["budget"], r["system"]]["median_nmse"]
        assert (r["pipeline_nmse"], r["baseline_nmse"], r["clear"]) == (
            "0.0",
            half,
            "True",
        )
    assert result["tables_sha256"].keys() >= {"decision.csv", "decision_by_system.csv"}


# ---------------------------------------------------------------------- repetitions
def test_repetitions_are_read_from_the_names():
    names = ["llm_sr.gemma-4.s0.common", "llm_sr.gemma-4.s1.common", "pipeline.s2"]
    assert study.repeated([*names, "a.sx", "s0"]) == {
        "llm_sr.gemma-4.common": names[:2],
        "pipeline": names[2:],
        "a.sx": ["a.sx"],
        "s0": ["s0"],
    }


@pytest.mark.parametrize(
    ("names", "words"),
    [
        (["pysr", "pysr.s0", "pysr.s1"], "is a method and the name of its repetitions"),
        (
            ["a.s0.common", "a.s2.common"],
            r"a\.common: number its 2 repetitions from s0",
        ),
        (["a.s1", "a.s2"], "a: number its 2 repetitions from s0 on"),
        (["a.s1", "a.s01"], "a: number its 2 repetitions from s0 on"),
        (["a.s00"], "a: number its 1 repetitions from s0 on"),
        (["PySR.s0.common", "pysr.s1.common"], "differ in upper case only"),
        (["a.S0.common", "a.S1.common"], r"a\.S\d\.common: name a repetition once"),
        (["d.s0.s1", "d.s1.s1"], r"d\.s\d\.s1: name a repetition once"),
        (
            ["a.s0.common", "a.s0.published", "a.s1.published"],
            r"a\.\w+ has another number of repetitions",
        ),
    ],
)
def test_names_cannot_split_skip_or_double_a_repetition(names, words):
    """A good run could stand alone, or a bad one could be missing unnoticed."""
    for order in (names, names[::-1]):
        with pytest.raises(ValueError, match=words):
            study.roster([*order, "persistence"])


def test_the_planned_names_are_accepted():
    names = ["sindy.s0.common", "sindy.s0.published", "persistence", "state_space"]
    for model in ("gpt-oss-120b", "gemma-4-31b-it", "qwen4-35b-a3b"):
        for i in range(3):
            names += [f"llm_sr.{model}.s{i}.{b}" for b in ("common", "published")]
    assert study.roster(names[::-1]) == sorted(names)
    assert len(study.repeated(names)) == 4 + 6


def _record(event, nmse, status="valid", fallback=False):
    return {
        "system": "A1",
        "event": event,
        "status": status,
        "nmse": nmse,
        "raw_nmse": nmse,
        "fallback": fallback,
    }


def test_an_event_has_the_mean_error_of_its_repetitions():
    one = [_record("a", 1.0), _record("b", 2.0)]
    two = [_record("a", 3.0), _record("b", None, "failed", fallback=True)]
    a, b = accuracy.averaged([one, two])
    assert (a["nmse"], a["status"], a["fallback"]) == (2.0, "valid", False)
    assert (b["nmse"], b["status"], b["fallback"]) == (None, "failed", True)
    assert accuracy.averaged([one]) == one
    with pytest.raises(ValueError, match="answered different requests"):
        accuracy.averaged([one, one[::-1]])


def test_a_failed_repetition_withholds_the_mean_and_counts_in_the_median():
    def scored(*errors):
        systems = {"A1": {"all": {"nmse": errors[0]}}, "A2": {"all": {"nmse": 1.0}}}
        whole = None if errors[0] is None else (errors[0] + 1) / 2
        return {"systems": systems, "suite": {"all": {"nmse": whole}}}

    rows = evaluate.repetition_table(
        {"m.s0": scored(3.0), "m.s1": scored(None), "m.s2": scored(5.0)}
    )
    first, second, whole = rows
    assert (first["system"], first["repetitions"], first["complete"]) == ("A1", 3, 2)
    assert (first["nmse"], first["median_nmse"]) == (None, 5.0)
    assert (first["lowest_nmse"], first["highest_nmse"]) == (3.0, inf)
    assert (second["nmse"], second["complete"]) == (1.0, 3)
    assert (whole["system"], whole["nmse"]) == (evaluate.EVERY, None)
    assert whole["median_nmse"] == 3.0
    assert whole["median_system_nmse"] == 3.0  # of 5 and 1
    assert first["median_system_nmse"] is None


def test_every_median_counts_what_is_missing_as_infinite():
    """The two tables used to follow different rules for the same column."""

    def errors(*values):
        rows = []
        for i, v in enumerate(values):
            status = "valid" if v is not None else "missing"
            rows.append(_record("e", v, status) | {"system": f"A{i}"})
            rows[-1] |= {"start_outside": False, "command_outside": False}
        return rows

    for values, middle in (((1.0, 2.0, None), 2.0), ((1.0, None, None), inf)):
        found = accuracy.suite(errors(*values), dict.fromkeys(("A0", "A1", "A2"), "f"))
        whole = found["suite"]["all"]
        assert (whole["nmse"], whole["nmse_median_system"]) == (None, middle)
        assert whole["worst_nmse"] == inf
        row = evaluate.repetition_table({"m": found})[-1]
        assert (row["nmse"], row["median_system_nmse"]) == (None, middle)
    empty = accuracy.suite(errors(1.0), {"A0": "f"})["suite"]["start_outside"]
    assert empty["requested"] == 0 and empty["nmse_median_system"] is None


def test_two_methods_are_compared_on_every_system():
    """On events that both can forecast, a method that fails half of them looks fine."""

    def rows(name, values):
        return [
            {"method": name, "system": f"A{i}", "median_nmse": v}
            for i, v in enumerate(values)
        ]

    whole = dict.fromkeys(("pairs", "systems", "first_better", "ties"), 0)
    whole |= {"first_mean_by_system": 1.0, "second_mean_by_system": 1.0}
    paired = {("a", "b"): {"requested": 9, "strata": {"all": whole}}}
    table = [*rows("a", [1.0] * 9), *rows("b", [2.0] * 3 + [inf] * 5 + [0.5])]
    table += [{"method": m, "system": evaluate.EVERY, "median_nmse": 0} for m in "ab"]
    (found,) = evaluate.paired_table(paired, table)
    assert (found["systems"], found["first_better_systems"]) == (9, 8)
    assert found["second_better_systems"] == 1 and found["systems_with_pairs"] == 0
    assert found["sign_test_p"] == pytest.approx(20 / 512)
    assert found["first_median_system_nmse"] == 1.0
    assert found["second_median_system_nmse"] == inf


@pytest.mark.parametrize(
    ("wins", "losses", "p"),
    [(9, 0, 2 / 512), (0, 9, 2 / 512), (7, 2, 92 / 512), (5, 4, 1.0), (0, 0, 1.0)],
)
def test_the_sign_test_is_exact(wins, losses, p):
    assert evaluate.sign_test(wins, losses) == pytest.approx(p)


def test_consequences_are_counted_over_all_repetitions():
    rows = {"m.s0": [{"a": 1}], "m.s1": [{"a": 2}], "n": [{"a": 3}]}
    assert evaluate.over_repetitions(rows) == {
        "m": [{"a": 1}, {"a": 2}],
        "n": [{"a": 3}],
    }


# ---------------------------------------------------------- the signature of a round
def _invented():
    """Anybody can make a value that is the digest of some signature."""
    signature = "a7" * 48
    digest = sha256(bytes.fromhex(signature)).hexdigest()
    return {"round": ROUND, "signature": signature, "randomness": digest}


def test_a_value_from_a_file_needs_a_valid_signature(models, tmp_path, monkeypatch):
    announced, path = _announced(models), tmp_path / "value.json"
    for value, valid in ((VALUE, True), (_invented(), False)):
        assert beacon.check(value, ROUND) == value  # this check alone cannot tell them
        path.write_text(json.dumps(value))
        monkeypatch.setattr(beacon, "signed", lambda value, valid=valid: valid)
        if valid:
            assert lock_schedules.announced_value(announced, path) == VALUE
            continue
        with pytest.raises(ValueError, match="signature of round 14000000 is not"):
            lock_schedules.announced_value(announced, path)


def test_the_signature_is_checked_with_the_public_key(
    drawn, tmp_path, monkeypatch, capsys
):
    """Needs ``py_ecc``, which nothing else in the project uses."""
    path = tmp_path / "c.json"
    lock_schedules.lock(tmp_path / "p", path, A8, drawn)
    monkeypatch.setattr("sys.argv", ["x", f"{path}"])
    if importlib.util.find_spec("py_ecc") is None:
        with pytest.raises(SystemExit, match="only be checked with the package py_ecc"):
            check_round.main()
        pytest.skip("py_ecc is not installed")
    check_round.main()
    assert "round 14000000 of drand quicknet is signed" in capsys.readouterr().out
    assert not beacon.signed(VALUE | {"round": ROUND + 1})
    assert not beacon.signed(_invented())
    negative = f"{int(VALUE['signature'], 16) ^ 1 << 381:096x}"
    nothing = "c0" + "0" * 94  # the neutral element
    for signature in (negative, nothing):
        digest = sha256(bytes.fromhex(signature)).hexdigest()
        value = {"round": ROUND, "signature": signature, "randomness": digest}
        assert beacon.check(value, ROUND) and not beacon.signed(value)


def test_a_point_outside_the_group_is_no_signature():
    """Anybody could make thousands of these for one round and choose among them."""
    pytest.importorskip("py_ecc")
    assert beacon.check(FORGED, ROUND) == FORGED and beacon.key(FORGED) != KEY
    assert beacon.signed(VALUE) and not beacon.signed(FORGED)
