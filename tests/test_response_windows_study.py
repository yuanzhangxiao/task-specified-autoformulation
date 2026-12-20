import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.orion_cycles import model
from scripts.response_windows import study
from tests.test_orion_cycles import point, waves


def test_predict_checks_independent_solver():
    rows = waves()
    x, y, s, _ = model.prepare(rows)
    m = model._seal(
        {
            "protocol": model.VERSION,
            "input": x,
            "target": y,
            "scales": s,
            "equations": model.equations(),
            "parameters": dict(zip(model.NAMES, point().tolist(), strict=True)),
            "orientation": [1, 1],
        }
    )
    d = {"choices": {"parent": "a", "level": "a"}, "trials": {"a": {"model": m}}}
    forecast = study.predict(d, {"item": inputs(rows[1])})
    assert forecast["gap"] < 1e-4
    assert list(forecast["curves"]) == ["a"]
    with pytest.raises(ValueError):
        study.predict(d, {"item": rows[0]})


def test_output_separate(tmp_path):
    with pytest.raises(ValueError):
        study.run(tmp_path, tmp_path / "old", [tmp_path / "data"], 1)
    with pytest.raises(ValueError):
        study.run(tmp_path / "new", tmp_path / "old", [], 1)
