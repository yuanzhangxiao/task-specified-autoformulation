"""Training-only integration checks for one-term nonlinear family revision."""

import shutil

import pytest

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_automatic_memory as automatic
from scripts import run_memory_shape_shortlist as shortlist
from scripts import run_quiet_turn_memory as quiet
from scripts import run_turn_constrained_memory as turns
from scripts import run_witness_nonlinear as run
from tests.test_run_automatic_memory import packet


def _history(base, *, reversal=False):
    """Make a scalar task with a quiet run, a turn and an affine contradiction."""
    template = packet(base / "template", turn=True)
    public = base / "public"
    public.mkdir()
    for name in ("specification.json", "proposer_prompt.txt"):
        shutil.copyfile(template / name, public / name)
    train = read_seal(template / "train.json")
    rows = sorted(train["rows"], key=lambda r: r["trajectory_id"])
    quiet_event, driven, twice = rows[2], rows[4], rows[8]
    quiet_event["external_inputs"]["w"] = [0.0] * len(quiet_event["time"])
    quiet_event["targets"]["v"] = [2.0] * len(quiet_event["time"])
    for field, name in (("external_inputs", "w"), ("targets", "v")):
        twice[field][name] = [2 * x for x in driven[field][name]]
    if reversal:
        twice["targets"]["v"][-1] -= 0.5
    seal(public / "train.json", train)
    upstream, prior, source, nominees = [
        base / s for s in ("auto", "turn", "quiet", "shortlist")
    ]
    automatic.experiment(upstream, public)
    turns.experiment(prior, public, upstream)
    shortlist.experiment(nominees, public, prior, upstream)
    quiet.experiment(source, public, nominees, prior, upstream)
    return public, source, upstream


@pytest.mark.parametrize(
    "rates,terms", [(0, 0), (4, 0), (0, 3), (3, 8), (8, 3), (49, 4)]
)
def test_breadth_covers_a_fixed_number_of_rate_slots(rates, terms):
    split = run._schedule(rates, terms)
    assert len(split) == terms
    assert sum(map(len, split)) == (rates if terms else 0)
    if terms:
        assert max(map(len, split)) - min(map(len, split)) <= 1
    for slots in split:
        assert slots == list(range(len(slots))) and all(i < rates for i in slots)


def test_nonlinear_run_rotates_training_events_and_replays_without_fitting(
    tmp_path, monkeypatch
):
    public, source, upstream = _history(tmp_path)
    root = tmp_path / "run"
    ids = [f"train_{i:03}" for i in range(16)]
    panels = {tuple(ids[::2]), tuple(ids[1::2])}
    seen = []
    prepare = run.solver.prepare
    load_rows = run.prior.fixed.pilot.load_rows

    def check_prepare(parent, fitting, *args, driver=None):
        fitting_ids = tuple(r["id"] for r in fitting)
        assert fitting_ids in panels
        seen.append((fitting_ids, driver))
        return prepare(parent, fitting, *args, driver=driver)

    def training_only(path, split):
        assert split == "train"
        return load_rows(path, split)

    monkeypatch.setattr(run.solver, "prepare", check_prepare)
    monkeypatch.setattr(run.prior.fixed.pilot, "load_rows", training_only)
    summary = run.experiment(root, public, source, upstream)
    assert summary["status"] == "complete"
    structure = summary["structure"]
    assert len(structure["equivalent_starts"]) == 2
    assert structure["start"] == min(structure["equivalent_starts"])
    assert all((panel, driver) in seen for panel in panels for driver in (None, "w"))
    groups = summary["groups"]
    even, odd = groups["even"]["nomination"], groups["odd"]["nomination"]
    assert [p["inputs"] for p in even["nominated"]] == [["w", "w"]]
    assert all(w["index"] > 0 for w in even["witnesses"])
    assert not odd["witnesses"] and not odd["nominated"]
    assert groups["even"]["families"]["memory_1"]["verified"] > 0
    roster = sealed_read(upstream / "roster.json")["roster"]
    screen = sealed_read(source / "fitting-screen.json")
    other = structure["equivalent_starts"][-1]
    roster["starts"][other]["model"]["terms"].pop()
    assert run._structure(screen, roster) is None
    choice = sealed_read(root / "choice.json")["folds"]
    for key, fold in summary["folds"].items():
        f, s, c = (
            set(fold["events"][part])
            for part in ("fitting", "selection", "confirmation")
        )
        assert set.union(f, s, c) == set(ids)
        assert (len(f), len(s), len(c)) == (8, 4, 4)
        assert not ((f & s) | (s & c) | (c & f))
        decisions = fold["policies"]
        assert decisions["breadth"]["cells"] == decisions["memory"]["cells"] > 0
        assert decisions["ranked"]["cells"] == decisions["memory"]["cells"]
        if fold["group"] == "odd":
            assert decisions["breadth"] == decisions["memory"] == decisions["ranked"]
        for k, outcome in decisions.items():
            assert "confirmation" not in choice[key]["policies"][k]
            assert choice[key]["policies"][k]["selected"] == outcome["selected"]
        for row in fold["rows"].values():
            assert set(row["fitting"]["events"]) == f
            assert set(row["selection"]["events"]) == s
            assert set(row["confirmation"]["events"]) == c

    def no_fit(*args, **kwargs):
        pytest.fail("Replay attempted a fit")

    monkeypatch.setattr(run.solver, "fit_cell", no_fit)
    monkeypatch.setattr(run, "_parent_and_grid", no_fit)
    assert run.experiment(root, public, source, upstream, replay=True) == summary
    assert sealed_read(root / "replay.json")["optimizer_calls"] == 0
    (root / "even" / "memory_1.json").unlink()
    with pytest.raises(ValueError, match="Missing fit receipt memory_1"):
        run.experiment(root, public, source, upstream, replay=True)
