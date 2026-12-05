"""Public-only end-to-end tests of automatic scalar memory revision."""

import numpy as np
import pytest

from autoformalism.benchmarks.audited_release import seal
from scripts import memory_scalar_parents as cold
from scripts import run_automatic_memory as run


def packet(root, *, turn=False, confirmation_shift=0.0, **changes):
    """Generate an anonymous scalar task with an optional constant-input turn."""
    preparation = (
        "Before every run, unobserved initial quantities are reset to the same "
        "reproducible preparation. Use globally shared initialization parameters."
    )
    prompt = (
        "A. Task specification\n"
        "The primary objective is to recover the following task-required mechanism:\n"
        "- a response to the applied drive.\n\n"
        "B. Available data\n"
        "- v(t): observed response [unit: X]\n"
        "- w(t): applied drive [unit: Y]\n"
        "All external inputs are continuous piecewise-linear through supplied knots.\n"
        + preparation
    )
    spec = {
        "targets": ["v"],
        "external_inputs": ["w"],
        "auxiliaries": [],
        "preparation_contract": preparation,
        "noise_sd_fraction": 0,
        "initial_observation_noise": 0,
        "public_prompt": prompt,
        "input_contract": "continuous-rates-1",
        "fixed_covariates": [],
    } | changes
    seal(root / "specification.json", spec)
    (root / "proposer_prompt.txt").write_text(spec["public_prompt"])
    t = np.arange(13, dtype=float) / 4
    rows = []
    for index in range(16):
        amplitude = (-1) ** (index // 2) * (10 + index / 2)
        w = amplitude * (1 + 0.15 * np.sin((1 + index % 3) * t))
        v = np.r_[0.0, np.cumsum(np.diff(t) * (w[1:] + w[:-1]) / 2)]
        if index == 0 and turn:
            w = np.zeros_like(t)
            v = 3 * (1 - np.abs(t - 1.5) / 1.5)
        if index % 4 == 3:
            v = v + confirmation_shift * t
        rows.append(
            {
                "trajectory_id": f"train_{index:03d}",
                "time": t.tolist(),
                "targets": {"v": v.tolist()},
                "external_inputs": {"w": w.tolist()},
                "auxiliaries": {},
            }
        )
    seal(root / "train.json", {"name": "train", "rows": rows})
    return root


def test_training_scalar_that_never_turns_needs_no_memory(tmp_path):
    result = run.experiment(tmp_path / "study", packet(tmp_path / "public"))
    assert result["trigger"]["trigger"] is False
    assert result["nomination_reason"] == "training_trigger_absent"
    assert {a["kind"] for a in result["actions"].values()} == {"retain"}


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"noise_sd_fraction": 0.05}, "exact_observation_contract_unverified"),
        ({"initial_observation_noise": False}, "exact_observation_contract_unverified"),
        (
            {"preparation_contract": "Preparation changes separately in each run."},
            "common_preparation_unverified",
        ),
        (
            {"fixed_covariates": ["condition"]},
            "requires_one_target_and_one_to_three_exogenous_inputs",
        ),
    ],
)
def test_unsupported_public_contract_abstains_before_fitting(
    tmp_path, monkeypatch, change, reason
):
    def reject(*_args, **_kwargs):
        pytest.fail("Unsupported contract attempted a fit")

    monkeypatch.setattr(cold.fixed.scalar, "search", reject)
    result = run.experiment(tmp_path / "study", packet(tmp_path / "public", **change))
    assert result["status"] == "unsupported" and result["reason"] == reason


def test_confirmation_outcomes_cannot_change_fits_or_selection(tmp_path, monkeypatch):
    data = packet(tmp_path / "public", turn=True)
    study = tmp_path / "study"
    original = run.experiment(study, data)
    changed = run.experiment(
        tmp_path / "other",
        packet(tmp_path / "changed", turn=True, confirmation_shift=200),
    )
    assert original["trigger"]["trigger"]
    assert original["trigger"] == changed["trigger"]
    assert original["starts"] == changed["starts"]
    assert original["choice"] == changed["choice"]
    actions = original["actions"]
    assert actions.keys() == changed["actions"].keys()
    assert {a["kind"] for a in actions.values()} == {"retain", "scalar", "lag"}
    observed = cold.fixed.pilot.load_rows(data, "train")
    first = original["events"]["confirmation"][0]
    event = observed[first]
    hidden_future = event | {"targets": {"v": event["targets"]["v"][:1]}}
    for key, row in actions.items():
        other = changed["actions"][key]
        assert row["model"] == other["model"]
        assert row["fitting"] == other["fitting"]
        assert row["selection"] == other["selection"]
        # The same stored forecast error must be reproducible with no future
        # target values available to the prediction path.
        pred = run.forecast(row["model"], hidden_future, "v")
        expected = np.mean(((pred - event["targets"]["v"]) / original["scale"]) ** 2)
        assert row["confirmation"]["events"][first]["nmse"] == pytest.approx(expected)
    assert any(
        v["confirmation"] != changed["actions"][k]["confirmation"]
        for k, v in actions.items()
    )

    def unexpected(*_args, **_kwargs):
        pytest.fail("Resume attempted an already sealed fit")

    monkeypatch.setattr(cold.fixed.scalar, "search", unexpected)
    monkeypatch.setattr(cold.primary.extension, "fit", unexpected)
    assert run.experiment(study, data) == original
    with pytest.raises(ValueError, match=r"frozen|differ"):
        run.experiment(study, tmp_path / "changed")
