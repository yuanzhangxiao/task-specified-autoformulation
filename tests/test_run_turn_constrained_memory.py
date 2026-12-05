"""End-to-end training-only checks for matched turn-constrained memory fits."""

import shutil

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_turn_constrained_memory as run
from tests.test_run_automatic_memory import packet


def inputs(root, *, turn=True, confirmation_shift=0.0):
    """Make only the four pre-confirmation upstream receipts available."""
    public = packet(root / "public", turn=turn, confirmation_shift=confirmation_shift)
    full, source = root / "upstream", root / "source"
    run.prior.experiment(full, public)
    source.mkdir()
    for name in ("plan", "choice", "roster", "trigger"):
        shutil.copyfile(full / f"{name}.json", source / f"{name}.json")
    return public, source


def no_optimizer(*args, **kwargs):
    pytest.fail("This operation must use saved coefficients only")


def test_no_turn_retains_scalar_and_never_fits_a_lag(tmp_path, monkeypatch):
    public, source = inputs(tmp_path, turn=False)
    monkeypatch.setattr(run.profile, "profile_memory", no_optimizer)
    result = run.experiment(tmp_path / "study", public, source)
    assert result["fits"] == {}
    assert {r["kind"] for r in result["actions"].values()} == {"retain"}
    assert (
        result["decisions"]["archived"]
        == result["decisions"]["unconstrained"]
        == result["decisions"]["constrained"]
    )


def test_same_families_both_arms_and_no_confirmation_before_choice(
    tmp_path, monkeypatch
):
    public, source = inputs(tmp_path)
    root = tmp_path / "study"
    assess = run.prior.assess

    def check_order(model, rows, target, scale):
        if "train_003" in {r["id"] for r in rows}:
            assert (root / "choice.json").is_file()
        return assess(model, rows, target, scale)

    monkeypatch.setattr(run.prior, "assess", check_order)
    result = run.experiment(root, public, source)
    actions = result["actions"]
    lags = {
        k
        for k, r in actions.items()
        if r["method"] == "archived" and r["kind"] == "lag"
    }
    assert lags == set(result["fits"]) and lags
    for arm in run.ARMS:
        assert {r["source"] for r in actions.values() if r["method"] == arm} == lags
        assert all(actions[f"{k}|{arm}"]["start"] == actions[k]["start"] for k in lags)
    for k in lags:
        assert actions[f"{k}|constrained"]["margin_audit"]["passed"]
    assert not (source / "summary.json").exists()

    monkeypatch.setattr(run.profile, "profile_memory", no_optimizer)
    assert run.experiment(root, public, source) == result
    assert run.experiment(root, public, source, replay=True) == result
    receipt = sealed_read(root / "replay.json")
    assert receipt["status"] == "verified" and receipt["optimizer_calls"] == 0
    assert receipt["scored_event_forecasts"] == 16 * sum(
        "model" in r for r in actions.values()
    )
    # A replay lacking its required fit must refuse to silently refit.
    (root / next(iter(result["fits"].values()))["receipt"]).unlink()
    with pytest.raises(ValueError, match="Missing fit receipt"):
        run.experiment(root, public, source, replay=True)


def test_changing_confirmation_outcomes_preserves_fits_and_choices(tmp_path):
    root, other = tmp_path / "original", tmp_path / "shifted"
    p, s = inputs(root)
    q, t = inputs(other, confirmation_shift=70.0)
    result = run.experiment(root / "study", p, s)
    changed = run.experiment(other / "study", q, t)
    assert result["decisions"] == changed["decisions"]
    assert result["diagnostic"] == changed["diagnostic"]
    assert result["actions"].keys() == changed["actions"].keys()
    for k, row in result["actions"].items():
        trial = changed["actions"][k]
        assert {key: v for key, v in row.items() if key != "confirmation"} == {
            key: v for key, v in trial.items() if key != "confirmation"
        }
    assert any(
        r["confirmation"] != changed["actions"][k]["confirmation"]
        for k, r in result["actions"].items()
    )


@pytest.mark.parametrize(
    ("receipt", "cause"),
    [
        ("trigger", "detector disagrees"),
        ("choice", "different plan|another plan"),
        ("roster", "do not match"),
    ],
)
def test_reject_individually_sealed_but_incorrect_source_receipts(
    tmp_path, receipt, cause
):
    public, clean = inputs(tmp_path, turn=False)
    source = tmp_path / "wrong"
    source.mkdir()
    for p in clean.glob("*.json"):
        data = sealed_read(p)
        del data["artifact_sha256"]
        if p.stem == receipt:
            if receipt == "trigger":
                data["trigger"]["holds_examined"] += 1
            elif receipt == "choice":
                data["plan"] = "a" * 64
            else:
                data["roster"]["actions"] = {}
        sealed_write(source / p.name, data)
    with pytest.raises(ValueError, match=cause):
        run.experiment(tmp_path / "study", public, source)
