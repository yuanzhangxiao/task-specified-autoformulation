"""CSTR rehearsal uses disjoint public training events and a causal frozen model."""

import pytest

from scripts import bounded_rehearsal_cstr as cstr
from tests.test_thermal_balance_trial import rows


def training_rows():
    return [
        row.model_copy(update={"trajectory_id": f"train_{i:03d}"})
        for i, row in enumerate(rows() * 2)
    ]


def test_train_only_fit_resume_and_causal_forecast(monkeypatch, tmp_path):
    train = training_rows()
    reads = []
    spec = {"targets": ["T"], "external_inputs": ["Tf"], "auxiliaries": ["C", "Tj"]}

    def read(_, dataset, name):
        assert dataset == cstr.thermal.EASY
        reads.append(name)
        return {"specification": spec, "train": train}[name]

    monkeypatch.setattr(cstr.thermal, "_read", read)
    design = cstr.plan()
    assert design["split"]["selection"] == ["train_003", "train_007"]
    design["fit_budget"].update(window_partitions=[3, 1], max_nfev_per_stage=2)
    result = cstr.train(tmp_path, design)
    assert result["candidates"][cstr.CONTROL]["valid"]
    assert result["nomination"]["allocation"]["selected"] == []
    assert set(result["candidates"][cstr.CONTROL]["events"]) == set(
        design["split"]["selection"]
    )
    model = result["models"][cstr.CONTROL]
    r = train[3]
    changed = r.model_copy(
        update={"targets": {"T": [r.targets["T"][0]] + [450.0] * 30}}
    )
    inputs = cstr._input(r)
    prediction = cstr.forecast(model, inputs)
    assert inputs == cstr._input(changed)
    assert cstr.score(model, cstr._observed(r), prediction)["nmse"] < 1e-5
    assert cstr.score(model, cstr._observed(changed), prediction)["nmse"] > 1.0
    assert set(reads) == {"train", "specification"}

    def no_refitting(*args):
        raise AssertionError("A deterministic resume must reuse the sealed fit")

    monkeypatch.setattr(cstr, "_fit", no_refitting)
    assert cstr.train(tmp_path, design) == result
    with pytest.raises(ValueError, match="Checkpoint inputs changed"):
        cstr.train(tmp_path, {**design, "protocol": "changed"})
    with pytest.raises(ValueError, match="forcings"):
        cstr.forecast(model, {**inputs, "future_T": r.targets["T"]})
    with pytest.raises(ValueError, match="nonnegative"):
        cstr.forecast(model, {**inputs, "C": [-1.0] * len(inputs["time"])})


def test_invalid_split_and_unavailable_task(monkeypatch, tmp_path):
    monkeypatch.setattr(cstr.thermal, "_read", lambda *args: training_rows())
    ids = [r.trajectory_id for r in training_rows()]
    with pytest.raises(ValueError, match="partition"):
        cstr.train(
            tmp_path, {"split": {"fit": ids, "selection": ids[:2], "final_fit": ids}}
        )
    monkeypatch.setattr(cstr.thermal, "_read", lambda *args: {"auxiliaries": ["C"]})
    with pytest.raises(ValueError, match="supplied"):
        cstr.plan()


def test_triggered_screen_fits_only_discovery_events(monkeypatch):
    train = training_rows()
    fitting = [r for i, r in enumerate(train) if i % 4 != 3]
    allow = {r.trajectory_id for r in fitting}
    visited = []
    original = cstr.thermal.fit

    def checked_fit(subset, laws):
        visited.append({r.trajectory_id for r in subset})
        return original(subset, laws)

    monkeypatch.setattr(cstr.thermal, "fit", checked_fit)
    result = cstr._screen(
        fitting,
        {
            "concentration_powers": [0.5, 1.0, 2.0],
            "heat_laws": ["concentration", "exponential_inverse_temperature"],
            "fit_budget": {"width": 2},
        },
        dict.fromkeys(allow, 0.15),
    )
    assert len(result["nomination"]["generated"]) == 5
    assert len(set(result["allocation"]["selected"])) == 2
    for left, right in zip(visited[::2], visited[1::2], strict=True):
        assert left.isdisjoint(right) and left | right == allow
