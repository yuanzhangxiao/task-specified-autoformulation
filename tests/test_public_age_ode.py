"""Controls for the public-only proposal, grouped objective and split boundaries."""

import json

import numpy as np
import pytest

from autoformalism.expressions.diagnostics import ModelValidationError
from autoformalism.research import public_age_ode as ode
from autoformalism.research.grouped_incidence import Bands
from scripts import fit_public_age_proposals as trial
from scripts import prompt_20b_transport as api
from scripts import public_age_proposals as study


def sample():
    return {
        "interpretation": "groups",
        "hypothesis": "growth",
        "prediction": "growth",
        "coefficients": "a is growth",
        "states": [{"name": "x", "meaning": "stock", "initial": "1", "rhs": "a*x"}],
        "output": "x",
    }


def exposure():
    return Bands(np.arange(2, 14), np.ones(12) * 100_000)


def test_older_groups_cannot_affect_requests(tmp_path):
    d = exposure()
    base = study.packets(d.subset(0, 8))
    d.cases[8:] += 9999
    assert study.packets(d.subset(0, 8)) == base
    with pytest.raises(ValueError, match="training ages"):
        study.packets(d)
    plan = api.prepare(tmp_path, base, keep_order=True, sampling=api.worker.SAMPLING)
    for i in range(12):
        h, low = [plan["requests"][f"{arm}{i:02}"] for arm in ("p", "e")]
        assert h["seed"] == low["seed"] == 100 + i
        assert h["temperature"] == low["temperature"] == 0.8
        assert (
            h["messages"][1]["content"].replace(study.HINT + " ", "")
            == low["messages"][1]["content"]
        )
        assert "65-69" not in str(h)
    assert study.HINT not in json.dumps(low)
    assert not any(
        substring in json.dumps(base)
        for substring in (
            "equations.json",
            "age_ode.py",
            "dashboard",
            "competence",
            "reference model",
        )
    )
    with pytest.raises(ValueError, match="sampling"):
        api.worker.request("p12", **base["p00"], sampling=api.worker.SAMPLING)


def test_graph_checks():
    valid = sample()
    valid["states"][0]["rhs"] = "d(x)/dt = a*x(t)^2"
    valid["states"][0]["initial"] = "x(0)=1"
    valid["output"] = "I(t) = x(t)"
    result = ode.specification(valid)
    assert result["formula"]["equations"]["x"] == "a * x ** 2"
    assert result["graph"]["sources"]["rate"] == ["x"]
    for text in ("x+z", "x+foo", "x.real", "x[0]", "open('name')", "cos(x)", "y", "1"):
        with pytest.raises((ValueError, ModelValidationError)):
            ode.specification(sample() | {"output": text})
    for field, text in [("initial", "x"), ("initial", "t"), ("rhs", "dy/dt=x")]:
        invalid = sample()
        invalid["states"][0][field] = text
        with pytest.raises((ValueError, ModelValidationError)):
            ode.specification(invalid)


def test_nonnegative_and_state_paths():
    pytest.importorskip("casadi")
    negative = sample()
    negative["states"][0]["rhs"] = "-5"
    spec = ode.specification(negative)
    with pytest.raises(ArithmeticError, match="Negative"):
        ode.forecast(spec, {"params": {}, "scale": 2}, 17)
    proposal = sample()
    proposal["states"].append(
        {"name": "y", "meaning": "hidden", "initial": "0", "rhs": "x"}
    )
    with pytest.raises(ValueError, match="cannot influence"):
        ode.specification(proposal)
    assert ode.specification(proposal | {"output": "y"})["graph"]["sources"]["y"] == [
        "x"
    ]


def test_numerical_fit_and_known_age_average():
    pytest.importorskip("casadi")
    spec = ode.specification(sample())
    ages = np.arange(18) / 20
    expected = 10 * np.diff(np.exp(2 * ages)) / 0.1
    pred = ode.forecast(spec, {"scale": 10, "params": {"a": 2}}, 17)
    np.testing.assert_allclose(pred["curve"], expected, rtol=1e-8)
    d = Bands(np.round(expected[5:13] * 1e5), np.full(8, 1e10))
    r = ode.fit(spec, d, study.PLAN)
    assert r["params"]["a"] == pytest.approx(2, abs=1e-4)
    assert r["scale"] == pytest.approx(10, abs=1e-4)


def test_selection_and_abstention():
    def eligible(deviance):
        return {"status": "eligible", "selection": {"deviance": deviance}}

    records = {
        "p01": eligible(2),
        "p04": eligible(1),
        "p03": eligible(1),
        "e00": {"status": "fit_failed"},
    }
    assert trial.choose(records) == {"p": "p03", "e": None}


def test_closed_loop_and_resume(tmp_path, monkeypatch):
    pytest.importorskip("casadi")
    table = tmp_path / "counts.tsv"
    rows = "".join(f"{i}\t{i + 20}\t3000\n" for i in range(6, 18))
    table.write_text("age\tcases\tpy\n" + rows)
    batch = tmp_path / "batch"
    study.prepare(table, batch)
    with pytest.raises(ValueError, match="Incomplete"):
        trial.experiment(table, batch, tmp_path / "out")

    def send(_, body):
        item = sample()
        if body["seed"] > 100:
            item["output"] = "missing"
        return {
            "model": body["model"],
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(item)}}
            ],
        }

    api.worker.transport.run(
        batch, "http://127.0.0.1:1234", send, read_manifest=api.worker.load_manifest
    )
    out = tmp_path / "out"
    r = trial.experiment(table, batch, out)
    assert r["winner"] == {"e": "e00", "p": "p00"}
    assert r["counts"]["p"] == {"eligible": 1, "invalid": 11}
    assert "evaluation" not in json.loads((out / "locked.json").read_text())["p00"]
    assert len(r["forecasts"]["p00"]["evaluation"]["observed"]) == 2
    monkeypatch.setattr(ode, "fit", None)
    assert trial.experiment(table, batch, out) == r
    table.write_text(table.read_text().replace("\t37\t", "\t38\t"))
    with pytest.raises(ValueError, match="Changed"):
        trial.experiment(table, batch, out)


def test_posthoc_normalization_preserves_the_math_and_original_reply():
    from scripts.replay_age_notation import clean

    proposal = sample()
    first = proposal["states"][0]
    proposal["states"].append(first | {"meaning": "also stock"})
    proposal["output"] = "R(t) = a*x  (per unit-time)"
    corrected = clean(proposal)
    assert len(corrected["states"]) == 1
    assert "also stock" in corrected["states"][0]["meaning"]
    assert len(proposal["states"]) == 2 and first["meaning"] == "stock"
    assert corrected["output"] == "a*x"
    assert clean(proposal | {"output": "Rate(t) = x*(1 - x)"})["output"] == "x*(1 - x)"
    assert (
        clean(proposal | {"output": "x ; (nonnegative in unit-years)"})["output"] == "x"
    )
    assert clean(proposal | {"output": "x ; (x + y)"})["output"] == "x ; (x + y)"
    conflict = proposal | {"states": [first, first | {"rhs": "b"}]}
    with pytest.raises(ValueError, match="distinct"):
        ode.specification(clean(conflict))
