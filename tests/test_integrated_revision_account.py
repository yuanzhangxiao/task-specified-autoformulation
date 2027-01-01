"""Training diagnostics recheck a full panel without access to later requests."""

import pytest

from scripts.discovery_llm import protocol as p
from scripts.information_revision import account, experiment, upstream
from tests.test_scratch_transfer_registry import prepare, write_manifest


def test_account_preserves_failures_and_checks_stage(tmp_path):
    public, home, review = (tmp_path / k for k in ("packet", "training", "review"))
    approval = write_manifest(public, prepare(public))
    run = upstream.run(public, approval, home)

    def check(reverse):
        return account.run(public, home, run["digest"], review, verify=reverse)

    pin = check(False)
    assert check(True) == pin
    assert not (public / "held").exists()
    record = p.load(review / "summary.json", pin)
    result = p.load(review / "cases/box/s0.json", record["jobs"]["box/s0"])
    assert set(result["arms"]) == set(experiment.ALL)
    assert (
        result["arms"]["joint"]["identity"] == result["arms"]["unchanged"]["identity"]
    )
    assert result["arms"]["reference"]["conditional"]["status"] == "checked"
    initial = result["initial"]["pools"]["unchanged"]
    assert 0 < initial["eligible"] <= initial["starts"] <= 40
    assert initial["calls"] >= initial["unique_calls"] > 0
    f = next((home / "jobs/box/s0/groups").glob("*/chain.json"))
    f.write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest"):
        check(True)


def test_failed_receipts_have_no_ablation_credit():
    row = {"slot": "a", "result": {"issues": ["mesh failure"]}, "admissible": False}
    item = account._contribution(row)
    assert item["loss"] is None and not item["admitted"] and item["removal"] == []
