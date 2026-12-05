"""Training-only integration checks for fitting turn and quiet constraints together."""

import shutil

import pytest

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_automatic_memory as automatic
from scripts import run_memory_shape_shortlist as shortlist
from scripts import run_quiet_turn_memory as run
from scripts import run_turn_constrained_memory as turns
from tests.test_run_automatic_memory import packet
from tests.test_run_turn_constrained_memory import no_optimizer


def _history(base, *, turn=True, confirmation_shift=0.0):
    """Build an anonymous training history with a quiet event and a separate turn."""
    template = packet(
        base / "template", turn=turn, confirmation_shift=confirmation_shift
    )
    public = base / "public"
    public.mkdir()
    for name in ("specification.json", "proposer_prompt.txt"):
        shutil.copyfile(template / name, public / name)
    train = read_seal(template / "train.json")
    event = next(r for r in train["rows"] if r["trajectory_id"] == "train_002")
    event["external_inputs"]["w"] = [0.0] * len(event["time"])
    event["targets"]["v"] = [2.0] * len(event["time"])
    seal(public / "train.json", train)
    source, previous, upstream = (
        base / name for name in ("shortlists", "turns", "initial")
    )
    automatic.experiment(upstream, public)
    turns.experiment(previous, public, upstream)
    shortlist.experiment(source, public, previous, upstream)
    return public, source, previous, upstream


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    return _history(tmp_path_factory.mktemp("joint-memory-fixture"))


def test_confirmation_is_separate_and_outcomes_can_be_replayed(
    history, tmp_path, monkeypatch
):
    public, source, previous, upstream = history
    root = tmp_path / "joint"
    # The synthetic public packet contains training rows only.
    seen = set()
    original = automatic.assess

    def ordered(model, rows, target, scale):
        ids = {r["id"] for r in rows}
        if "train_001" in ids:
            assert (root / "fitting-screen.json").is_file()
            seen.add("selection")
        if "train_003" in ids:
            assert (root / "choice.json").is_file()
            seen.add("confirmation")
        return original(model, rows, target, scale)

    monkeypatch.setattr(automatic, "assess", ordered)
    answer = run.experiment(root, public, source, previous, upstream)
    assert seen == {"selection", "confirmation"}
    assert answer["status"] == "complete"
    assert answer["families"]
    assert answer["comparison"].keys() >= {"joint", "turn_only"}
    elig = answer["comparison"]["joint"]
    assert elig["strict"] or elig["improvements"]
    assert elig["selected"] is not None
    for protected in answer["quiet"].values():
        assert [b["event"] for b in protected] == ["train_002"]
    assert answer["bounds"] and all(
        bound["event"] in answer["events"]["fitting"] for bound in answer["bounds"]
    )
    work = answer["work"]
    assert work["joint_fit_calls"] > 0 and work["reused_optima"] > 0
    assert work["agrees_with_exhaustive"]
    assert work["rate_pairs"] == (
        work["skipped_by_proof"] + work["joint_fit_calls"] + work["reused_optima"]
    )
    assert (
        work["advanced"] * len(answer["events"]["selection"])
        == (work["new_selection_forecasts"])
    )
    full_measurements = work["verified_endpoints"] * len(answer["events"]["selection"])
    assert full_measurements == (
        work["new_selection_forecasts"] + work["audit_only_selection_forecasts"]
    )
    for family in answer["families"].values():
        data = sealed_read(root / family["receipt"])["result"]
        for endpoint in data:
            if "model" in endpoint:
                assert endpoint["quiet_audit"]["passed"]
    monkeypatch.setattr(run.solver, "fit_quiet_cell", no_optimizer)
    assert run.experiment(root, *history) == answer
    assert run.experiment(root, *history, replay=True) == answer
    assert sealed_read(root / "replay.json")["optimizer_calls"] == 0
    (root / next(iter(answer["families"].values()))["receipt"]).unlink()
    with pytest.raises(ValueError, match="Missing fit receipt"):
        run.experiment(root, *history, replay=True)


def test_no_turn_on_anonymous_task_does_not_create_memory(tmp_path):
    args = _history(tmp_path, turn=False)
    root = tmp_path / "joint"
    result = run.experiment(root, *args)
    assert result["status"] == "complete"
    assert not result["families"]
    assert not result["bounds"]
    assert run.experiment(root, *args, replay=True) == result


def test_conflicting_sealed_history_is_refused(history, tmp_path):
    public, source, previous, upstream = history
    forged = tmp_path / "other"
    shutil.copytree(source, forged)
    name = "plan.json"
    payload = sealed_read(forged / name)
    del payload["artifact_sha256"]
    payload["upstream_plan"] = "1" * 64
    unrelated = tmp_path / "unrelated.json"
    sealed_write(unrelated, payload)
    shutil.copyfile(unrelated, forged / name)
    with pytest.raises(ValueError, match="upstream fitting plan or code"):
        run.experiment(tmp_path / "joint", public, forged, previous, upstream)


def test_changing_confirmation_preserves_fitting_and_choices(history, tmp_path):
    base = tmp_path / "new"
    base.mkdir()
    other = _history(base, confirmation_shift=70.0)
    old = run.experiment(tmp_path / "old-run", *history)
    new = run.experiment(tmp_path / "changed-run", *other)
    for field in ("quiet", "bounds", "work", "comparison", "display", "exclusions"):
        assert old[field] == new[field]
    assert set(old["rows"]) == set(new["rows"])
    for key, row in old["rows"].items():
        assert {k: v for k, v in row.items() if k != "confirmation"} == {
            k: v for k, v in new["rows"][key].items() if k != "confirmation"
        }
    assert any(
        r["confirmation"] != new["rows"][k]["confirmation"]
        for k, r in old["rows"].items()
    )
