"""The two baselines with hidden states: units, models, training, campaign, budget."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.baselines.latent_ode import Arrays
from autoformalism.data import Trajectory
from autoformalism.expansion_baselines import (
    forecast,
    hidden,
    hidden_campaign,
    picks,
    plans,
    work,
)
from autoformalism.rebuttal.prefit_replay import sealed_write
from tests.test_expansion_baselines import (  # noqa: F401  (the invented packet)
    PROMPT,
    SPLIT,
    packets,
    release,
)
from tests.test_expansion_baselines import SOURCES as OTHER_SOURCES

REPO = Path(__file__).resolve().parents[1]
PLANS = REPO / "configs/expansion_baselines/hidden"
TIME = np.arange(41) * 0.1
SOURCES = {
    "sindy_autoencoder": "cstr_hard_sindy_autoencoder_v1",
    "latent_ode": "latent_ode_intervention_v1",
}


def driven(events: int, first: int = 0) -> Arrays:
    """One measured state, a hidden one that follows it, and a command that steps."""
    y, u = [], []
    for k in range(first, first + events):
        command = np.where(0.4 * (k + 1) > TIME, -0.5, 1.0 - 0.3 * k)
        done = solve_ivp(
            lambda t, x, c=command: [
                np.interp(t, TIME, c) - x[0] - x[1],
                0.8 * (x[0] - x[1]),
            ],
            (0.0, TIME[-1]),
            [0.2 * k - 0.3, -0.25],
            t_eval=TIME,
            max_step=0.05,
            rtol=1e-10,
            atol=1e-12,
        )
        y.append(done.y[0])
        u.append(command)
    return Arrays(TIME, np.stack(y)[..., None], np.stack(u)[..., None])


# -------------------------------------------------------------------------------- plans
@pytest.mark.parametrize("method", picks.HIDDEN)
def test_a_plan_keeps_the_settings_of_the_reactor_study(method):
    plan = json.loads((PLANS / f"{method}.json").read_text())
    source = json.loads((REPO / f"configs/{SOURCES[method]}.json").read_text())
    new, old = plan["settings"], source["settings"]
    old = {k: v for k, v in old.items() if not k.startswith("replay_")}
    assert new.pop("rollout_seconds") == 60  # as SINDy and PySR have it here
    if method == "sindy_autoencoder":
        assert old.pop("threshold") in new.pop("thresholds")
        assert new.pop("time_units_per_event") == 30 and new.pop("inputs_in_window")
        # The reactor study had 301 samples in an event, and here there are 601.
        assert new.pop("delays") == [2 * n for n in old.pop("delays")]
    else:
        assert new.pop("iterations") == 3 * old.pop("iterations")
    assert new == old and plan["repetitions"] == [0, 1, 2]
    other = json.loads((PLANS.parent / "full/sindy.json").read_text())
    for name in ("cells", "release_summary_sha256"):
        assert plan[name] == other[name]
    loaded = hidden_campaign.HiddenPlan.model_validate(
        json.loads((PLANS / f"{method}.json").read_text())
    )
    assert loaded.status.startswith("frozen") and plans.method_of(plan) == method
    changed = {
        "inputs_in_window": True,
        "delays": (10, 20, 40),
        "iterations": 6000,
    }
    for name, value in loaded.settings.model_dump().items():
        default = type(loaded.settings).model_fields[name].default
        assert value == changed.get(name, default)


def test_a_plan_needs_the_settings_of_its_method_and_cells_of_the_packets():
    plan = json.loads((PLANS / "latent_ode.json").read_text())
    load = hidden_campaign.HiddenPlan.model_validate
    with pytest.raises(ValueError, match="not the settings of sindy_autoencoder"):
        load(plan | {"method": "sindy_autoencoder"})
    with pytest.raises(ValueError, match="different cells of the expansion packets"):
        load(plan | {"cells": [plan["cells"][0]] * 2})


def test_every_method_has_its_plan_compared_with_a_source():
    assert {*SOURCES, *OTHER_SOURCES} == set(picks.METHODS)
    assert {p.stem for p in PLANS.glob("*.json")} == set(SOURCES)
    assert plans.language_model(PLANS) is None


def test_the_search_runs_in_its_own_script_and_needs_no_language_model(
    release,  # noqa: F811
    tmp_path,
):
    root = tmp_path / "latent_ode"
    root.mkdir()
    plan = {"rows": [{"index": 0, "benchmark_id": SPLIT, "repetition": 0}], "plan": {}}
    sealed_write(root / "plan.json", plan)
    places = work.Places(release, tmp_path / "models", *[Path("/x")] * 6)
    (job,) = work.jobs(tmp_path, places, ["latent_ode"])
    assert (job.name, job.kind, job.yields) == ("latent_ode-0", "short", False)
    assert job.command[1].endswith("scripts/expansion_hidden.py")
    assert job.command[2:] == ("run", "--root", str(root), "--index", "0")
    assert work.language_model(picks.tasks(tmp_path, "latent_ode", release)) is None


def test_a_second_output_adds_one_latent_dimension():
    settings = hidden.AutoencoderSettings()
    one, two = settings.choices(1), settings.choices(2)
    assert len(one) == len(two) == 27
    assert {c["latent_dimension"] for c in one} == {2, 3, 4}
    assert {c["latent_dimension"] for c in two} == {3, 4, 5}


def test_the_public_text_says_which_outputs_cannot_be_negative():
    text = (
        "Target channels:\n- a(t): a level, always positive [unit: fraction]\n"
        "- b(t): a share, never negative [unit: fraction]\n"
        "- c(t): a voltage, either sign [unit: mV]\n- d(t): unknown [unit: mV]\n"
    )
    positive = hidden_campaign.positive_outputs
    assert positive(text, ("c", "b", "a")) == [False, True, True]
    with pytest.raises(ValueError):
        positive(text, ("d",))


# ------------------------------------------------------------------------------- units
def test_a_positive_output_comes_back_from_its_state_also_if_it_is_tiny():
    values = np.array([[3e-8, 2e-7], [0.3, 0.9], [1.0, 1.1]])[None]
    events = Arrays(np.arange(3.0), values, np.ones((1, 3, 1)))
    scale = hidden.Scale.of(events, 2.0, [True, True])
    saved = json.loads(json.dumps(scale.save()))
    assert hidden.Scale.load(saved).save() == saved
    back = scale.output(scale.state(values)) * scale.output_sd
    np.testing.assert_allclose(back, values, rtol=1e-12)
    assert np.all(scale.output(np.full((1, 2), -500.0)) > 0)
    assert scale.input(events.inputs).tolist() == np.zeros((1, 3, 1)).tolist()
    # Far above zero the link changes almost nothing.
    high = Arrays(events.time, 20 + values, events.inputs)
    linked, plain = (
        hidden.Scale.of(high, 1.0, [link] * 2).state(high.targets)
        for link in (True, False)
    )
    np.testing.assert_allclose(linked, plain, atol=1e-12)


def _model(method: str, positive: bool = False, **parts) -> dict:
    outputs = np.array([[[1.0], [3.0], [2.0]]])
    fitted = Arrays(np.arange(3.0), outputs, np.zeros((1, 3, 1)))
    return {
        "kind": "hidden_states",
        "method": method,
        "targets": ["y"],
        "inputs": ["u"],
        "scale": hidden.Scale.of(fitted, 2.0, [positive]).save(),
        **parts,
    }


def _run(y0: float, u: np.ndarray, time: np.ndarray = TIME) -> Trajectory:
    return forecast.trajectory(
        "r",
        {
            "time": time.tolist(),
            "initial": {"y": y0},
            "inputs": {"u": u.tolist()},
            "auxiliaries": {},
            "covariates": {},
        },
    )


def test_a_sindy_autoencoder_is_solved_as_its_equations_say():
    # y and u in training units: dy/dt = -y + z + u, dz/dt = -0.5 z, per unit of two.
    coefficients = np.zeros((10, 2))
    coefficients[1:4, 0] = -1.0, 1.0, 1.0
    coefficients[2, 1] = -0.5
    encoder = [
        {"weight": [[0.0] * 6], "bias": [1.0]},
        {"weight": [[9.0], [0.7]], "bias": [0.0, 0.1]},
    ]
    saved = _model(
        "sindy_autoencoder",
        delays=3,
        inputs_in_window=True,
        encoder=encoder,
        coefficients=coefficients.tolist(),
    )
    u = np.where(TIME > 1.0, 1.0, 0.0)
    found = forecast.rollouts(saved, [_run(2.5, u)], sd={"y": 1.0})[0]["y"]
    mean, sd = 2.0, np.sqrt(2 / 3)
    exact = solve_ivp(
        lambda t, x: [
            (np.interp(t, TIME, u) - x[0] + x[1]) / 2,
            -0.25 * x[1],
        ],
        (0, TIME[-1]),
        [0.5 / sd, 0.8],  # the encoder's 9.0 for y gives way to the first reading
        t_eval=TIME,
        max_step=0.02,
        rtol=1e-11,
        atol=1e-13,
    )
    assert found[0] == pytest.approx(2.5, rel=1e-14)
    np.testing.assert_allclose(found, mean + sd * exact.y[0], rtol=1e-8)
    assert hidden.equations(saved) == {"y": "-1*y +1*z1 +1*u", "z1": "-0.5*z1"}


def test_a_latent_ode_starts_at_the_first_reading_and_stays_positive():
    encoder = [{"weight": [[0.0] * k], "bias": [0.0]} for k in (2, 1)]
    dynamics = [
        {"weight": [[1.0, 0.0, 0.0]], "bias": [0.0]},
        {"weight": [[0.0], [0.0]], "bias": [-30.0, 0.0]},
    ]
    saved = _model("latent_ode", True, encoder=encoder, dynamics=dynamics)
    low = forecast.rollouts(saved, [_run(2.5, 0 * TIME)], sd={"y": 1.0})[0]["y"]
    assert low[0] == pytest.approx(2.5, rel=1e-12) and 0 < low[-1] < 1e-20
    saved["scale"]["positive"] = [False]
    low = forecast.rollouts(saved, [_run(2.5, 0 * TIME)], sd={"y": 1.0})[0]["y"]
    assert low[-1] == pytest.approx(2.5 - 30 * 2 * np.sqrt(2 / 3))


def test_an_explosion_and_a_time_limit_end_a_forecast_with_a_reason():
    square = np.zeros((10, 2))
    square[4, 0] = 5.0  # dy/dt = 5 y * y
    still = [{"weight": [[0.0] * 3, [0.0] * 3], "bias": [0.0, 0.0]}]
    saved = _model(
        "sindy_autoencoder",
        delays=3,
        inputs_in_window=False,
        encoder=still,
        coefficients=square.tolist(),
    )
    runs = [_run(2.9, 0 * TIME), _run(1.5, 0 * TIME)]
    bad, good = forecast.rollouts(saved, runs, sd={"y": 1.0})
    assert "RK45" in bad and "Radau" in bad and good["y"][-1] < 2.0
    (late,) = forecast.rollouts(saved, runs[1:], seconds=0.0)
    assert late == "over 0 s in all"


def test_a_model_with_hidden_states_reads_no_output_after_the_start():
    still = [{"weight": [[1.0] * 3, [1.0] * 3], "bias": [0.0, 0.0]}]
    saved = _model(
        "sindy_autoencoder",
        delays=3,
        inputs_in_window=False,
        encoder=still,
        coefficients=np.full((10, 2), -0.01).tolist(),
    )
    run = _run(2.5, np.sin(TIME))
    assert np.isnan(run.targets["y"][1:]).all()  # it holds nothing after the start
    assert np.isfinite(forecast.rollouts(saved, [run])[0]["y"]).all()


# ------------------------------------------------------------------- read at the budget
def test_models_count_once_they_were_judged_inside_the_budget(release, tmp_path):  # noqa: F811
    root, folder = tmp_path / "run/latent_ode", tmp_path / "run/latent_ode/results/0"
    folder.mkdir(parents=True)
    plan = {"rows": [{"index": 0, "benchmark_id": SPLIT, "repetition": 0}], "plan": {}}
    sealed_write(root / "plan.json", plan)
    models = [{"kind": "hidden_states", "name": k} for k in range(3)]
    tried = [
        {"number": 0, "validation_nmse": 0.5, "model": models[0]},
        {"number": 1, "validation_nmse": None, "error": "1 of 4 failed"},
        {"number": 2, "validation_nmse": 0.1, "model": models[2]},
    ]
    (folder / "tried.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tried))
    log = [("training", 40.0), ("selection", 2.0)] * 3
    (folder / "processor.jsonl").write_text(
        "".join(json.dumps({"stage": s, "seconds": t}) + "\n" for s, t in log)
    )
    (task,) = picks.tasks(tmp_path / "run", "latent_ode", release)
    assert task.entry("common") == "latent_ode.s0.common" and task.model is None
    assert picks.published(task).status == "unfinished"
    assert picks.common(task, 126.0).status == "unfinished"  # it may still go on
    early = picks.common(task, 125.0)  # the third one is trained but not judged
    assert early.status == "ready" and early.model == models[0]
    assert early.seconds == 124.0 and early.cut == {"models_judged": 2}
    assert early.costs == {"training": 120.0, "selection": 4.0}
    none = picks.common(task, 41.0)
    assert none.status == "failed" and none.failure == "no model inside the budget"
    result = {"model": models[2], "validation_normalized_mse": 0.1}
    sealed_write(folder / "result.json", result | {"status": "complete"})
    whole = picks.common(task, 126.0)
    assert whole == picks.published(task) and whole.model == models[2]
    assert picks.common(task, 125.0).model == models[0]
    assert picks.recorded_error(task) == 0.1


def test_a_search_without_a_model_is_the_methods_failure(release, tmp_path):  # noqa: F811
    root, folder = tmp_path / "run/latent_ode", tmp_path / "run/latent_ode/results/0"
    folder.mkdir(parents=True)
    plan = {"rows": [{"index": 0, "benchmark_id": SPLIT, "repetition": 0}], "plan": {}}
    sealed_write(root / "plan.json", plan)
    (folder / "processor.jsonl").write_text('{"stage": "training", "seconds": 3.0}\n')
    result = {"status": "no_model", "error": hidden_campaign.NO_MODEL}
    sealed_write(folder / "result.json", result)
    (task,) = picks.tasks(tmp_path / "run", "latent_ode", release)
    found = picks.published(task)
    assert (found.status, found.failure) == ("failed", hidden_campaign.NO_MODEL)
    assert picks.recorded_error(task) is None


# ----------------------------------------------------------------------- training (JAX)
def test_windows_hold_the_past_and_the_next_samples_are_marked():
    training = pytest.importorskip("autoformalism.expansion_baselines.hidden_training")
    y = np.array([[[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]])
    found = training.windows(y, 2, y[:, :1])
    assert found.tolist() == [[1, 1, 10, 10], [2, 1, 20, 10], [3, 2, 30, 20]]
    later, there = training.following(y, 2)
    assert later[1].tolist() == [[2, 20], [3, 30], [3, 30]]
    assert there.tolist() == [[True] * 3, [True, True, False]]


#: What the PyTorch code of the reactor study (commit 154bad5) gives on ``driven``, from
#: the same weights and with the same order of the samples. Computed on 1 January 2027.
AUTOENCODER = {
    "loss": [
        0.33799002034869985,
        0.22783071756620352,
        0.16868130073164025,
        0.12009529229909667,
        0.07696287885241619,
        0.053180722588188525,
    ],
    "kept_terms": 8,
    "sums": [0.029467674793392382, -0.022283000917431343],
    "first_layer": 48.49475866942847,
}
LATENT_ODE = {
    "loss": [2.640991313623826, 1.6118574582896252, 1.4183646954604014],
    "error": [3.241375174613108, 3.2801469402333954, 3.295169630997507],
}


def _blocks(method: str, settings, choice: dict) -> list:
    training = pytest.importorskip("autoformalism.expansion_baselines.hidden_training")
    fitted, held = driven(3), driven(2, 3)
    if method == "autoencoder":
        unit = 10 * hidden.spacing(fitted)
        scale = hidden.Scale.of(fitted, unit, [False], largest_deviation=True)
    else:
        scale = hidden.Scale.of(fitted, 0.1 * TIME[-1], [False])
    train = getattr(training, method)
    return list(train(fitted, held, scale, choice, 0, settings))


def test_the_autoencoder_trains_as_the_pytorch_code_of_the_reactor_study():
    """The numbers come from that code, from the same weights and the same order."""
    settings = hidden.AutoencoderSettings(
        epochs=4, threshold_every=2, refinement_epochs=2, evaluate_every=1
    )
    choice = {"latent_dimension": 2, "delays": 5, "threshold": 0.011}
    blocks = _blocks("autoencoder", settings, choice)
    losses = [b.note["loss"] for b in blocks]
    assert losses == pytest.approx(AUTOENCODER["loss"], rel=1e-9)
    assert blocks[-1].note["kept_terms"] == AUTOENCODER["kept_terms"]
    assert all(b.error is None for b in blocks[:3])  # only the refinement is judged
    found = np.asarray(blocks[-1].weights["coefficients"])
    np.testing.assert_allclose(found.sum(axis=0), AUTOENCODER["sums"], rtol=1e-9)
    first = np.asarray(blocks[-1].weights["encoder"][0][0])
    assert np.abs(first).sum() == pytest.approx(AUTOENCODER["first_layer"], rel=1e-9)


def test_the_latent_ode_trains_as_the_pytorch_code_of_the_reactor_study():
    settings = hidden.LatentOdeSettings(iterations=9, evaluate_every=4)
    blocks = _blocks("latent_ode", settings, {"latent_dimension": 2})
    assert [b.step for b in blocks] == [4, 8, 9]
    losses, errors = [b.note["loss"] for b in blocks], [b.error for b in blocks]
    assert losses == pytest.approx(LATENT_ODE["loss"], rel=1e-9)
    assert errors == pytest.approx(LATENT_ODE["error"], rel=1e-9)


#: Small searches: the settings that a test can wait for.
SMALL = {
    "sindy_autoencoder": {
        "latent_dimensions": [2],
        "delays": [5],
        "thresholds": [0.1, 0.01],
        "epochs": 20,
        "threshold_every": 10,
        "refinement_epochs": 10,
        "time_units_per_event": 6.0,
        "inputs_in_window": True,
    },
    "latent_ode": {"latent_dimensions": [1, 2], "iterations": 40, "evaluate_every": 10},
}


@pytest.mark.parametrize("method", picks.HIDDEN)
def test_a_search_is_judged_as_it_forecasts_and_is_read_at_both_budgets(
    method,
    release,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    pytest.importorskip("jax")
    plan = json.loads((PLANS / f"{method}.json").read_text())
    receipt = hashlib.sha256((release / "summary.json").read_bytes()).hexdigest()
    prompt = hashlib.sha256(PROMPT.encode()).hexdigest()
    cell = {"benchmark_id": SPLIT, "tier": "fixed", "public_prompt_sha256": prompt}
    plan |= {
        "status": "frozen_before_training",
        "release_summary_sha256": receipt,
        "cells": [cell],
        "repetitions": [0],
        "settings": SMALL[method],
    }
    (tmp_path / "plans").mkdir()
    (tmp_path / "plans" / f"{method}.json").write_text(json.dumps(plan))
    run = tmp_path / "run"
    assert plans.prepare(tmp_path / "plans", release, run) == {method: 1}
    folder = run / method / "results/0"
    folder.mkdir(parents=True)
    (folder / "tried.jsonl").write_text("an interrupted search\n")
    result = hidden_campaign.run(run / method, 0)
    json.dumps(result, allow_nan=False)  # a forecast that diverged has no error
    assert (folder.with_name("0.interrupted-1") / "tried.jsonl").is_file()
    assert result["status"] == "complete" and len(result["tried"]) == 2
    errors = [t["validation_nmse"] for t in result["tried"]]
    assert result["validation_normalized_mse"] == min(errors) < 1.0
    for t in result["tried"]:  # the quick steps of the training are accurate enough
        assert t["validation_nmse"] == pytest.approx(t["error_while_trained"], rel=1e-3)
    monkeypatch.setattr(hidden_campaign, "runtime_source_hash", lambda: "another code")
    assert hidden_campaign.run(run / method, 0) == result  # it is only read

    (task,) = picks.tasks(run, method, release)
    whole = picks.published(task)
    assert picks.common(task, whole.seconds + 1) == whole
    log = [json.loads(x) for x in (folder / "processor.jsonl").read_text().splitlines()]
    judged = [i for i, line in enumerate(log) if line["stage"] == "selection"]
    first = sum(line["seconds"] for line in log[: judged[0] + 1])
    early = picks.common(task, first + 1e-9)
    assert early.cut == {"models_judged": 1}
    written = (folder / "tried.jsonl").read_text().splitlines()
    assert early.model == json.loads(written[0])["model"]
    rows = forecast.freeze(task, tmp_path / "models", whole.seconds + 1)
    assert [r["entry"] for r in rows] == [f"{method}.s0.{b}" for b in picks.BUDGETS]
    assert {r["kind"] for r in rows} == {"hidden_states"}
    assert forecast.compare(task, tmp_path / "models")["status"] == "same"
