"""Use only frozen model receipts and public training data to reproduce decisions."""

import shutil

import pytest

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import replay_automatic_memory as check
from tests.test_run_automatic_memory import packet


def copy_run(tmp_path, *, turn=True, **spec):
    public = packet(tmp_path / "public", turn=turn, **spec)
    original, replay = tmp_path / "original", tmp_path / "replay"
    summary = check.run.experiment(original, public)
    replay.mkdir()
    names = ["plan.json", "summary.json"]
    if summary["status"] == "complete":
        names.append("choice.json")
    for name in names:
        shutil.copyfile(original / name, replay / name)
    return public, replay, summary


@pytest.mark.parametrize("turn", [True, False])
def test_receipts_alone_reproduce_all_forecasts_without_optimizer(
    tmp_path, monkeypatch, turn
):
    public, root, summary = copy_run(tmp_path, turn=turn)

    def reject(*_args, **_kwargs):
        pytest.fail("Replay attempted to fit a candidate")

    monkeypatch.setattr(check.run.parents, "select_parents", reject)
    monkeypatch.setattr(check.run.extension, "fit", reject)
    result = check.replay(root, public)
    assert result["status"] == "verified" and result["optimizer_calls"] == 0
    assert result["selected"] == summary["choice"]["selected"]
    assert result["diagnostic_lag"] == summary["choice"]["diagnostic_lag"]
    assert (
        result["forecasts_verified"]
        == sum("model" in r for r in summary["actions"].values()) * 16
    )
    assert result == sealed_read(root / "replay.json") == check.replay(root, public)
    # Every curve is computed with only the target initial and supplied schedules.
    assert {len(dr) for dr in result["curve_sha256"].values()} == {16}


@pytest.mark.parametrize("corruption", ["scores", "foreign_choice", "source"])
def test_replay_detects_self_consistent_artifact_with_wrong_contents(
    tmp_path, corruption
):
    public, clean, _ = copy_run(tmp_path)
    tampered = tmp_path / "tampered"
    tampered.mkdir()

    def value(name):
        d = sealed_read(clean / f"{name}.json")
        d.pop("artifact_sha256")
        return d

    plan, choice, summary = map(value, ["plan", "choice", "summary"])
    if corruption == "source":
        plan["inputs_and_code"]["run_automatic_memory.py"] = "a" * 64
    spec = sealed_write(tampered / "plan.json", plan)
    summary["plan"] = choice["plan"] = spec["artifact_sha256"]
    sealed = sealed_write(tampered / "choice.json", choice)
    summary["choice_seal"] = sealed["artifact_sha256"]
    if corruption == "scores":
        row = next(iter(summary["actions"].values()))
        row["confirmation"]["events"]["train_003"]["nmse"] += 0.5
    elif corruption == "foreign_choice":
        summary["choice_seal"] = "b" * 64
    sealed_write(tampered / "summary.json", summary)
    with pytest.raises(ValueError, match="Replay mismatch"):
        check.replay(tampered, public)
    assert not (tampered / "replay.json").exists()


def test_unsupported_can_be_verified_before_training(tmp_path):
    public, root, summary = copy_run(tmp_path, noise_sd_fraction=0.1)
    assert summary["status"] == "unsupported" and not (root / "choice.json").exists()
    result = check.replay(root, public)
    assert (
        result["status"] == "unsupported_reproduced"
        and result["forecasts_verified"] == 0
    )
    assert result["reason"] == summary["reason"]


def test_ambiguous_public_contract_does_not_authorize_exact_replay(tmp_path):
    public = packet(tmp_path / "public")
    spec = read_seal(public / "specification.json")
    altered = spec | {
        "preparation_contract": spec["preparation_contract"]
        + " However hidden initial quantities may vary freely."
    }
    assert (
        check.run.contract(altered, spec["public_prompt"])[1]
        == "common_preparation_unverified"
    )
    duplicate = spec["public_prompt"] + "\n- w(t): alternate [unit: X]"
    assert (
        check.run.contract(spec | {"public_prompt": duplicate}, duplicate)[1]
        == "ambiguous_unit_annotations"
    )
