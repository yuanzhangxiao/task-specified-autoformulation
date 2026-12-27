"""Release boundary: learner packets, blind requests, the grid and locked schedules."""

import json
import stat
from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from autoformalism.benchmarks.expansion import (
    answer_key,
    clauses,
    grid,
    holdout,
    release,
    submission,
    text,
)
from autoformalism.benchmarks.expansion.candidates import project_replay
from autoformalism.benchmarks.expansion.events import training
from autoformalism.benchmarks.expansion.observe import SparseSplit, mask, thin
from autoformalism.benchmarks.expansion.simulate import integrate
from autoformalism.benchmarks.expansion.systems import SYSTEMS
from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.research.formal_task import Task
from autoformalism.schemas.public_fitting import PublicSplit
from scripts.benchmark_expansion import (
    custodian,
    lock_schedules,
    package,
    provenance,
    study,
)
from tests.expansion_runs import held, trained

CONDITIONS = {c.name: c for c in grid.load()}
SEED = 7
PRIMARY = {  # identities of the reviewed training packets; they must never change
    "A1": "packet_09d57d907654fd25",
    "A2": "packet_31ec9c70a470fbc6",
    "A3": "packet_3d0f4fff8d020c13",
    "A4": "packet_52ca5ef9cff2925b",
    "A5": "packet_d200b3ce2d2ad37d",
    "A6": "packet_2c4d5b6176f14e5a",
    "A7": "packet_b62d3bcfbe95dd98",
    "A8": "packet_35e85d8b00fdc981",
    "chemotaxis": "packet_e250166ddc5498e6",
}


def _packet(name, key="A1", law="canonical"):
    return package.learner_packet(CONDITIONS[name], trained(key, law), SEED)


# --------------------------------------------------------------------- split boundary
def test_only_training_and_validation_can_become_public_splits():
    """The reviewed version returned a validation object for test and control."""
    system, run = SYSTEMS["A1"], held("A1")
    rows = holdout.development(system)
    split = release.design_split(system, run, rows, "validation", "hard")
    assert split.name == "val" and len(split.rows) == 4
    for name in ("test", "challenge", "control", "val", "Train", ""):
        with pytest.raises(ValueError, match="cannot be packaged"):
            release.design_split(system, run, rows, name, "hard")
    with pytest.raises(ValueError, match="no train events"):
        release.design_split(system, run, rows, "train", "hard")


def test_training_can_be_rebuilt_without_any_future_schedule(monkeypatch):
    first = release.training_manifest(SYSTEMS["A1"])

    def unavailable(*_):
        raise AssertionError("a future schedule was requested")

    monkeypatch.setattr(holdout, "_build", unavailable)
    again = release.training_manifest(SYSTEMS["A1"])
    assert again["commitments"] == first["commitments"]
    fresh = integrate(SYSTEMS["A1"], "canonical", training(SYSTEMS["A1"]))
    condition = CONDITIONS["A1_canonical_named_hard"]
    assert package.learner_packet(condition, fresh, SEED) == _packet(condition.name)


@pytest.mark.parametrize("key", SYSTEMS)
def test_the_primary_training_packets_keep_their_identity(key):
    """The digest covers prompt, task, observation law and every training number."""
    packet = _packet(f"{key}_canonical_named_hard", key)
    assert packet.packet_id == PRIMARY[key]


def test_the_primary_packets_can_be_written_without_a_future_schedule(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(package, "integrate", lambda s, law, _: trained(s.key, law))
    monkeypatch.setattr(holdout, "_build", None)
    assert package.write_primary(tmp_path) == PRIMARY
    assert {p.name for p in tmp_path.iterdir()} == set(PRIMARY.values())


# -------------------------------------------------------------------- learner packets
def test_learner_folder_has_four_files_and_an_identity_from_its_content(tmp_path):
    packet = _packet("A1_canonical_anonymous_hard")
    folder = release.write_learner(tmp_path, packet)
    assert sorted(p.name for p in folder.iterdir()) == list(release.LEARNER_FILES)
    assert release.read_learner(folder) == packet
    assert release.write_learner(tmp_path, packet) == folder  # identical resume
    assert folder.name == packet.packet_id != replace(packet, prompt="x").packet_id
    (folder / "val.json").write_text("{}")
    with pytest.raises(ValueError, match="exactly four files"):
        release.read_learner(folder)
    (folder / "val.json").unlink()
    (folder / ".DS_Store").write_text("Finder looked into the folder")
    assert release.read_learner(folder) == packet
    data = json.loads((folder / "train.json").read_text())
    data["value"]["rows"][0]["targets"]["v01"][5] += 1e-9
    (folder / "train.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        release.read_learner(folder)


def test_event_identities_are_opaque_and_shared_by_every_presentation():
    names = [
        "A1_canonical_named_hard",
        "A1_canonical_named_easy",
        "A1_canonical_anonymous_hard",
        "A1_canonical_named_hard_p05_r0",
        "A1_canonical_named_hard_s2",
    ]
    packets = [_packet(n) for n in names]
    ids = [[r["trajectory_id"] for r in p.train["rows"]] for p in packets]
    assert all(i == [f"train_{k:02d}" for k in range(1, 17)] for i in ids)
    inputs = [
        [next(iter(r["external_inputs"].values())) for r in p.train["rows"]]
        for p in packets
    ]
    assert all(i == inputs[0] for i in inputs)
    assert len({p.packet_id for p in packets}) == len(packets)
    order = [e.event_id for e in training(SYSTEMS["A1"])]
    ranked = sorted(order, key=release.opaque_ids(SYSTEMS["A1"]).get)
    assert ranked != order


@pytest.mark.parametrize("key", SYSTEMS)
def test_no_design_word_reaches_a_learner(key):
    system = SYSTEMS[key]
    for name in (f"{key}_canonical_named_hard", f"{key}_canonical_anonymous_hard"):
        packet = _packet(name, key)
        assert release.leaks(system, packet, CONDITIONS[name].naming) == []
    changed = _packet(f"{key}_changed_anonymous_hard", key, "changed")
    assert release.leaks(system, changed, "anonymous") == []


def test_the_leak_check_detects_what_the_review_found():
    system, packet = SYSTEMS["A7"], _packet("A7_canonical_anonymous_hard", "A7")
    law = packet.observation | {"benchmark_id": "phase_c_expansion_A7_changed_v1"}
    marked = replace(packet, observation=packet.observation | {"id": "A7 changed"})
    assert {"A7", "changed"} <= set(release.leaks(system, marked, "anonymous"))
    rows = json.loads(json.dumps(packet.train))
    rows["rows"][0]["trajectory_id"] = "train_left_pulse_p1"
    named = replace(packet, train=rows)
    assert "train_left_pulse_p1" in release.leaks(system, named, "anonymous")
    hidden = replace(packet, task=packet.task | {"note": "left_adaptation"})
    assert "left_adaptation" in release.leaks(system, hidden, "anonymous")
    assert law["benchmark_id"] and release.leaks(system, packet, "anonymous") == []


# ------------------------------------------------- fixed question across presentations
@pytest.mark.parametrize("key", SYSTEMS)
def test_question_and_constraints_are_fixed_across_tiers_and_names(key):
    system = SYSTEMS[key]
    base = text.formal_reading(system, "named", "hard")
    primary = {c["name"]: c for c in base["channels"] if c["role"] == "targets"}
    tiers = ["hard", "easy", *(["swap"] if system.swap else [])]
    for tier in tiers:
        task = text.formal_reading(system, "named", tier)
        Task.model_validate(task)
        assert task["mechanisms"] == base["mechanisms"]
        channels = {c["name"]: c for c in task["channels"]}
        assert {k: channels[k] for k in primary} == primary
    domains = [c.get("domain") for c in base["channels"]]
    units = [c["unit"] for c in base["channels"]]
    renamed = text.formal_reading(system, "renamed", "hard")["channels"]
    assert [c.get("domain") for c in renamed] == domains
    assert [c["unit"] for c in renamed] == units
    anonymous = text.formal_reading(system, "anonymous", "hard")["channels"]
    assert [c.get("domain") for c in anonymous] == domains
    assert {c["unit"] for c in anonymous} == {""}


@pytest.mark.parametrize("key", SYSTEMS)
def test_every_prompt_states_its_constraints_and_hides_names_when_asked(key):
    system = SYSTEMS[key]
    for naming in ("named", "anonymous", "renamed"):
        words = text.prompt(system, naming, "easy")
        for k in system.easy:
            assert text.DOMAIN_WORDS[system.quantity(k).domain] in words
        assert ("[unit: " in words) == (naming != "anonymous")
        assert "tanh" not in words and words.count("A. Task specification") == 1
        lines, where = words.splitlines(), text.citations(words)
        assert all(lines[i - 1].strip() for group in where.values() for i in group)
        if naming != "named":
            hidden = [q.key for q in (*system.states, *system.inputs)]
            assert not any(k in words for k in hidden if len(k) > 1)


def test_open_statements_are_listed_next_to_the_graph_reading():
    kinds, more = {}, {}
    for key, system in SYSTEMS.items():
        records = clauses.audit(system)["clauses"]
        assert [r["text"] for r in records] == list(system.clause_named)
        assert all(r["formal_predicate"] and r["must_stay_unresolved"] for r in records)
        for found, name in (
            (kinds, "conditions_stated_by_the_text"),
            (more, "stronger_readings_without_obligation"),
        ):
            found[key] = {x["kind"] for r in records for x in r[name]}
    assert {"response", "removal"} <= kinds["A2"] and "exclusive" in kinds["A8"]
    assert "negative feedback" in more["A2"] and "negative feedback" not in kinds["A2"]
    assert "exclusive" not in kinds["A1"] and "return" in kinds["chemotaxis"]
    assert clauses.audit(SYSTEMS["A2"])["extra_search_assumptions"] == []
    assert clauses.audit(SYSTEMS["A7"])["extra_search_assumptions"]


# ----------------------------------------------------------------- noise and thinning
def test_sparse_targets_keep_every_input_knot_and_replay_on_the_full_clock():
    full, sparse = (_packet(f"A1_canonical_named_hard{s}") for s in ("", "_s4"))
    a, b = release.training_data(full), release.training_data(sparse)
    assert isinstance(b, SparseSplit)
    for x, y in zip(a.rows, b.rows, strict=True):
        assert x.time == y.time and x.external_inputs == y.external_inputs
        keep = np.asarray(y.observed)
        assert keep.sum() == 151 and keep[0] and keep[-1]
        assert np.array_equal(np.asarray(x.targets["ADP"])[keep], y.targets["ADP"])
    replay = project_replay(SYSTEMS["A1"], "canonical", "hard", "named", b)
    assert not replay["failed_rows"] and replay["readings_compared"] == 16 * 151
    assert replay["max_abs_difference"]["ADP"] < 1e-6


def test_the_sparse_schema_refuses_guesses_and_coarse_inputs():
    clean = package.clean_training(SYSTEMS["A1"], trained("A1"), "hard")
    row = thin(clean, 2).model_dump(mode="json")["rows"][0]

    def rebuilt(**change):
        return SparseSplit(fingerprint="x", rows=[row | change])

    rebuilt()
    dropped = {"ADP": [0.0, *row["targets"]["ADP"]]}
    with pytest.raises(ValidationError, match="one value per marked reading"):
        rebuilt(targets=dropped)
    with pytest.raises(ValidationError, match="must cover the forcing clock"):
        rebuilt(
            external_inputs={"F6P_supply": row["external_inputs"]["F6P_supply"][::2]}
        )
    with pytest.raises(ValidationError, match="start and the end"):
        rebuilt(observed=[False, *row["observed"][1:]])
    with pytest.raises(ValueError):
        mask(601, 3)
    validation = release.design_split(
        SYSTEMS["A1"],
        held("A1"),
        holdout.development(SYSTEMS["A1"]),
        "validation",
        "hard",
    )
    with pytest.raises(ValueError, match="only training"):
        thin(validation, 2)


def test_noise_is_drawn_before_thinning_and_before_names():
    system, clean = (
        SYSTEMS["A1"],
        package.clean_training(SYSTEMS["A1"], trained("A1"), "hard"),
    )
    noisy = CONDITIONS["A1_canonical_named_hard_p05_r0"]
    full, law = package.measured_training(noisy, clean, SEED)
    thinned, _ = package.measured_training(replace(noisy, stride=2), clean, SEED)
    keep = mask(601, 2)
    for x, y in zip(full.rows, thinned.rows, strict=True):
        assert np.array_equal(np.asarray(x.targets["ADP"])[keep], y.targets["ADP"])
    named = release.present(system, "named", "hard", full, law)
    other = release.present(system, "anonymous", "hard", full, law)
    for x, y in zip(named.train["rows"], other.train["rows"], strict=True):
        assert x["targets"]["ADP"] == y["targets"]["v01"]
    assert (
        named.observation["target_sd"]["ADP"] == other.observation["target_sd"]["v01"]
    )
    second = CONDITIONS["A1_canonical_named_hard_p05_r1"]
    assert package.measured_training(second, clean, SEED)[0] != full
    found = package.acquisition_check(clean, full, law)
    assert found["starts_inputs_clock_exact"]
    assert found["realized_over_declared_sd"][0] == pytest.approx(1, abs=0.05)


# ------------------------------------------------------------------ frozen interfaces
def test_frozen_intake_accepts_full_packets_and_refuses_sparse_ones(tmp_path):
    for name in ("A2_canonical_named_hard", "A2_canonical_named_easy"):
        packet = _packet(name, "A2")
        folder = release.write_learner(tmp_path / "a", packet)
        found = package.frozen_intake(
            package.intake_view(folder, tmp_path / "b"), packet.task
        )
        assert found["interface"] == "system" and found["assumptions"] == []
        assert found["domains"]["iodide"] == "positive"
    sparse = _packet("A2_canonical_named_hard_s2", "A2")
    view = package.intake_view(
        release.write_learner(tmp_path / "a", sparse), tmp_path / "b"
    )
    with pytest.raises(ValueError):
        package.frozen_intake(view, sparse.task)


def test_blind_requests_hold_starts_and_inputs_only():
    system, rows = SYSTEMS["A7"], holdout.development(SYSTEMS["A7"])
    ask, answers = package.future_requests(
        system, held("A7"), rows, "test", "hard", "anonymous", "packet_x"
    )
    assert len(ask["batch"]) == sum(e.split != "validation" for e in rows)
    for r in ask["batch"]:
        assert set(r) == {"slot", "schedule"}
        assert set(r["schedule"]) == {
            "initial",
            "time",
            "inputs",
            "auxiliaries",
            "covariates",
        }
        assert set(r["schedule"]["initial"]) == {"v01", "v02"}
    assert not any(e.event_id in json.dumps(ask) for e in rows)
    clocks = {r["slot"]: r["schedule"]["time"] for r in ask["batch"]}
    truth = {
        a["slot"]: {"time": clocks[a["slot"]], "targets": a["targets"]}
        for a in answers["answers"]
    }
    task = text.formal_reading(system, "anonymous", "hard")
    key = answer_key.verify(
        ask,
        task,
        answers,
        packet="packet_x",
        phase="test",
        roles=holdout.roles(rows, "test"),
    )

    def scored(submitted):
        checked = submission.check(key.contract, submitted)
        return package.by_event(system, "hard", "anonymous", key, checked)

    curves = scored(truth).events
    expected = held("A7").output("left_percept", "test_antiphase_sine")
    assert np.array_equal(
        curves["test_antiphase_sine"].targets["left_percept"], expected
    )
    assert all(f.valid for f in curves.values())
    slot, event = (answers["answers"][0][k] for k in ("slot", "event"))
    lost = scored({slot: {"failed": "solver"}})
    assert lost.events[event].status == "failed" and len(lost.events) == len(clocks)
    assert lost.coverage()["missing"] == len(clocks) - 1
    assert scored({"other": {}}).problems


# --------------------------------------------------------------------------- the grid
def test_grid_is_the_frozen_design_and_covers_every_condition(tmp_path):
    rows = grid.load()
    assert len(rows) == 136 and sum(r.clean for r in rows) == 37
    assert sum(r.primary for r in rows) == 9
    assert (
        sum(r.percent > 0 for r in rows) == 81 and sum(r.stride > 1 for r in rows) == 18
    )
    missed = {f"{k}_changed_anonymous_hard" for k in SYSTEMS}
    assert missed <= {r.name for r in rows if r.clean}  # absent from the first return
    edited = tmp_path / "grid.csv"
    edited.write_text(grid.GRID.read_text().replace(",1,1,1,3,1,1", ",2,1,1,3,1,1", 1))
    with pytest.raises(ValueError, match="differs from the frozen design"):
        grid.load(edited)


@pytest.mark.parametrize(
    ("name", "key", "law"),
    [
        ("A3_changed_anonymous_hard", "A3", "changed"),
        ("chemotaxis_changed_named_hard", "chemotaxis", "changed"),
        ("A7_canonical_named_easy", "A7", "canonical"),
    ],
)
def test_packets_replay_through_the_project_simulator(name, key, law):
    c = CONDITIONS[name]
    data = release.training_data(_packet(name, key, law))
    replay = project_replay(SYSTEMS[key], law, c.tier, c.naming, data)
    sd = min(trained(key, law).outputs[k].std() for k in SYSTEMS[key].hard)
    assert not replay["failed_rows"]
    assert max(replay["max_abs_difference"].values()) / sd < 1e-5


def test_the_replay_check_detects_the_wrong_law_and_a_shifted_input():
    """A check that cannot fail would say nothing about the 136 passing conditions."""
    system = SYSTEMS["A1"]
    changed = _packet("A1_changed_anonymous_hard", law="changed")
    data = release.training_data(changed)
    sd = trained("A1", "changed").outputs["ADP"].std()
    wrong = project_replay(system, "canonical", "hard", "anonymous", data)
    assert wrong["max_abs_difference"]["v01"] / sd > 0.1
    rows = json.loads(json.dumps(changed.train["rows"]))
    for row in rows:
        u = row["external_inputs"]["u01"]
        row["external_inputs"]["u01"] = [u[0], *u[:-1]]  # one knot late
    late = PublicSplit(name="train", fingerprint="x", rows=rows)
    moved = project_replay(system, "changed", "hard", "anonymous", late)
    assert moved["max_abs_difference"]["v01"] / sd > 1e-2


def test_sensor_swap_keeps_the_primary_output_and_the_sensor_count():
    system = SYSTEMS["A8"]
    assert system.swap[0] == system.easy[0] == system.hard[0]
    assert len(system.swap) == len(system.easy) and system.swap != system.easy
    swap = replace(CONDITIONS["A8_canonical_named_easy"], tier="swap")
    data = release.training_data(package.learner_packet(swap, trained("A8"), SEED))
    replay = project_replay(system, "canonical", "swap", "named", data)
    assert not replay["failed_rows"]
    assert max(replay["max_abs_difference"].values()) < 1e-7
    with pytest.raises(ValueError, match="no swap tier"):
        text.formal_reading(SYSTEMS["A1"], "named", "swap")


# ------------------------------------------------------------------- locked schedules
def test_private_draws_are_reproducible_and_differ_from_development():
    key = "k" * 40
    for system in SYSTEMS.values():
        rows = holdout.draw(system, key)
        assert rows == holdout.draw(system, key) != holdout.draw(system, key + "x")
        public = holdout.development(system)
        assert rows != public
        assert [e.event_id for e in rows] == [e.event_id for e in public]
        assert [e.contrast for e in rows] == [e.contrast for e in public]
    with pytest.raises(ValueError, match="at least 32"):
        holdout.draw(SYSTEMS["A1"], "short")
    with pytest.raises(ValueError, match="not in the declared range"):
        holdout.Pick()(9.05, 8, 10, 0.5)


def test_a_locked_schedule_is_bound_to_its_commitment(tmp_path):
    system = SYSTEMS["A4"]
    rows = holdout.draw(system, "p" * 32)
    data = holdout.record(system, rows, "n" * 32)
    path, digest = tmp_path / "A4.json", content_sha256(data)
    path.write_text(json.dumps(data))
    assert holdout.load(system, path, digest) == rows
    assert content_sha256(holdout.record(system, rows, "m" * 32)) != digest
    with pytest.raises(ValueError, match="another protocol or system"):
        holdout.load(SYSTEMS["A5"], path, digest)
    data["events"][0]["shapes"][0]["amplitude"] += 0.05
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="commitment"):
        holdout.load(system, path, digest)


def test_locking_keeps_private_files_out_of_reach(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lock_schedules, "SYSTEMS", {"A8": SYSTEMS["A8"]})
    monkeypatch.setattr(provenance, "unfit", lambda state: "")  # a clean checkout
    monkeypatch.setattr(
        "sys.argv",
        ["x", "--private", f"{tmp_path}/p", "--commitment", f"{tmp_path}/c.json"],
    )
    lock_schedules.main()
    public = json.loads((tmp_path / "c.json").read_text())
    private = tmp_path / "p" / "schedules" / "A8.json"
    assert stat.S_IMODE(private.stat().st_mode) == 0o600
    assert stat.S_IMODE((tmp_path / "p").stat().st_mode) == 0o700
    rows = holdout.load(SYSTEMS["A8"], private, public["schedule_sha256"]["A8"])
    key = json.loads((tmp_path / "p" / "key.json").read_text())["key"]
    printed = capsys.readouterr().out
    assert str(public["source"]["commit"]) in printed  # to compare with the agreed one
    said = printed + json.dumps(public)
    assert key not in said and not any(e.event_id in said for e in rows)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    lock_schedules.main()  # a repeat keeps the key and draws nothing new
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    (tmp_path / "p" / "key.json").unlink()
    with pytest.raises(SystemExit, match="must be new"):
        lock_schedules.main()
    inside = release.PACKAGE / "private"
    with pytest.raises(ValueError, match="outside every Git repository"):
        lock_schedules.lock(inside, tmp_path / "d.json")
    assert not inside.exists()


def test_a_lock_that_was_interrupted_continues_with_its_key(tmp_path, monkeypatch):
    systems, places = {"A8": SYSTEMS["A8"]}, (tmp_path / "p", tmp_path / "c.json")

    def stop(*_):
        raise KeyboardInterrupt

    with monkeypatch.context() as now:
        now.setattr(lock_schedules, "reference_statuses", stop)
        with pytest.raises(KeyboardInterrupt):
            lock_schedules.lock(*places, systems)
    assert not places[1].exists()
    key = (tmp_path / "p" / "key.json").read_text()
    first = (tmp_path / "p" / "schedules" / "A8.json").read_bytes()
    public = lock_schedules.lock(*places, systems)
    assert (tmp_path / "p" / "key.json").read_text() == key
    assert (tmp_path / "p" / "schedules" / "A8.json").read_bytes() == first
    assert json.loads(places[1].read_text()) == public
    later = provenance.record() | {"commit": "0" * 40}
    monkeypatch.setattr(provenance, "record", lambda: later)
    text = places[1].read_text()
    assert lock_schedules.lock(*places, systems) == public  # only a document changed
    assert places[1].read_text() == text


def test_a_correction_that_changes_a_reference_can_be_locked_again(
    tmp_path, monkeypatch
):
    """The schedules stay. The statuses of both versions are kept beside each other."""
    systems, private = {"A8": SYSTEMS["A8"]}, tmp_path / "p"
    public = lock_schedules.lock(private, tmp_path / "c.json", systems)
    statuses = lock_schedules.reference_statuses

    def corrected(system, rows):
        found = statuses(system, rows)
        return found | {next(iter(found)): "weak"}

    later = provenance.record()
    later["files"]["src/autoformalism/benchmarks/expansion/scoring.py"] = "0"
    monkeypatch.setattr(provenance, "record", lambda: later)
    monkeypatch.setattr(lock_schedules, "reference_statuses", corrected)
    with pytest.raises(ValueError, match="already holds something else"):
        lock_schedules.lock(private, tmp_path / "c.json", systems)
    again = lock_schedules.lock(private, tmp_path / "c2.json", systems)
    assert again["schedule_sha256"] == public["schedule_sha256"]  # the same test
    assert again["source"] != public["source"]  # under a correction that is visible
    old, new = (
        json.loads(lock_schedules.statuses_file(private, x["source"]).read_text())
        for x in (public, again)
    )
    changed = [k for k in old["A8"] if old["A8"][k] != new["A8"][k]]
    assert len(changed) <= 1 and old["A8"].keys() == new["A8"].keys()


def test_the_schedules_of_a_rehearsal_cannot_serve_a_private_test(tmp_path):
    """Its key was thrown away, but the folder may still be there."""
    systems, private = {"A8": SYSTEMS["A8"]}, tmp_path / "p"
    public = lock_schedules.lock(private, tmp_path / "c.json", systems, study.REHEARSAL)
    assert public["purpose"] == study.REHEARSAL
    with pytest.raises(ValueError, match="belongs to a rehearsal"):
        lock_schedules.lock(private, tmp_path / "c2.json", systems)
    assert not (tmp_path / "c2.json").exists()
    with pytest.raises(ValueError, match="were locked for a rehearsal"):
        custodian.build(
            private,
            tmp_path / "c.json",
            tmp_path / "study",
            tmp_path / "handout",
            ["model"],
            systems,
        )
    assert not (tmp_path / "study").exists()


@pytest.mark.parametrize("text", ["[]", "{}", '{"source": 1}'])
def test_a_file_that_is_no_commitment_is_named(tmp_path, text):
    (tmp_path / "c.json").write_text(text)
    with pytest.raises(ValueError, match="is no commitment"):
        lock_schedules.read_commitment(tmp_path / "c.json")


def test_nothing_is_locked_from_a_modified_checkout(tmp_path, monkeypatch):
    places = ["--private", f"{tmp_path}/p", "--commitment", f"{tmp_path}/c.json"]
    monkeypatch.setattr("sys.argv", ["x", *places])
    for state, words in (
        ({"commit": "a", "clean": False}, "differs from its commit"),
        ({"commit": None, "clean": None}, "is no Git checkout"),
    ):
        now = provenance.record() | state
        monkeypatch.setattr(provenance, "record", lambda now=now: now)
        with pytest.raises(SystemExit, match=f"nothing was locked: .*{words}"):
            lock_schedules.main()
    assert not list(tmp_path.iterdir())


def test_a_packet_that_was_interrupted_can_be_written_again(tmp_path, monkeypatch):
    packet, write = _packet("A1_canonical_named_hard"), type(tmp_path).write_bytes

    def half(self, data):
        write(self, data[:100])
        raise KeyboardInterrupt

    release.write_learner(tmp_path, packet)
    with monkeypatch.context() as now:
        now.setattr(type(tmp_path), "write_bytes", half)
        assert release.write_learner(tmp_path, packet)  # nothing is written again
        with pytest.raises(KeyboardInterrupt):
            release.write_learner(tmp_path / "new", packet)
    assert release.write_learner(tmp_path / "new", packet).name == packet.packet_id


def test_the_order_of_a_private_request_does_not_give_the_events_away():
    """The generator is public, so an unsalted order could be looked up."""
    system, rows = SYSTEMS["A7"], holdout.development(SYSTEMS["A7"])

    def order(salt):
        _, answers = package.future_requests(
            system, held("A7"), rows, "test", "hard", "named", "packet_x", salt
        )
        return [a["event"] for a in answers["answers"]]

    assert order("") == order("") and sorted(order("a")) == sorted(order(""))
    assert len({tuple(order(s)) for s in ("", "a", "b", "c")}) == 4


def test_public_split_type_is_unchanged():
    """The shared schema is used as it is; sparse data have their own type."""
    clean = package.clean_training(SYSTEMS["A1"], trained("A1"), "hard")
    assert type(clean) is PublicSplit
    with pytest.raises(ValidationError):
        PublicSplit.model_validate(thin(clean, 2).model_dump(mode="json"))
