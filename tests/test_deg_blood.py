"""ODE parity, exposure, evidence isolation and independent proposal caching."""

import json

import numpy as np
import pandas as pd
import pytest
from jsonschema import ValidationError
from scipy.integrate import solve_ivp

from scripts import deg_blood as blood
from scripts import deg_slates
from scripts.deg_select import choose


@pytest.mark.parametrize("competition", ["pairwise", "crowded"])
@pytest.mark.parametrize("age", ["constant", "linear", "quadratic", "sigmoid"])
def test_analytic_solution(competition, age):
    spec = {"age": age, "competition": competition, "strata": "gene"}
    x = np.array([0.1, 0.05, 0.14, -0.1])

    def rhs(a, p):
        f = {
            "constant": 0,
            "linear": (a - 75) / 20,
            "quadratic": ((a - 55) / 20) ** 2,
            "sigmoid": 1 / (1 + np.exp(-(a - 75) / 10)),
        }[age]
        return (
            (x[1] + x[-1] * f) * p * (1 - p) ** (2 if competition == "crowded" else 1)
        )

    truth = solve_ivp(rhs, (59, 95), [0.18], rtol=1e-10, atol=1e-12)
    pred = blood.predict(spec, x, np.array(0.18), np.array(1), np.array(59.0), truth.t)
    assert np.allclose(pred, truth.y[0], rtol=1e-8, atol=1e-10)


def test_baseline_eligibility():
    data = pd.DataFrame(
        {
            "person_id": ["a"] * 4,
            "clone_id": [1, 1, 2, 2],
            "gene": ["TET2"] * 4,
            "age": [78, 65, 66, 80],
            "vaf": [0, 0.003, 0, 0.04],
        }
    )
    frame = blood.panel(data)
    assert len(frame) == 1 and frame.initial.iloc[0] == 0.003 and not frame.vaf.iloc[0]
    with pytest.raises(ValueError, match="Inconsistent"):
        blood.panel(pd.concat([data, data]))
    with pytest.raises(ValueError, match="No follow"):
        blood.panel(data.assign(vaf=0))


def test_scale_and_forecast_boundary():
    spec = {
        "age": "constant",
        "competition": "pairwise",
        "strata": "common",
        "progression": 2,
    }
    rates = np.ones(7)
    rates[-1] = 10
    ans = blood.stress(spec, np.zeros(1), rates, np.ones(3) / 3, 0.01)
    assert np.allclose(ans["predicted"], 1)
    assert ans["mape_75plus"] == pytest.approx(30)


def test_invalid_source_and_checkpoint(tmp_path):
    path = tmp_path / "summary.json"
    blood.save(path, {"a": 1})
    blood.save(path, {"a": 1})
    with pytest.raises(ValueError, match="Conflicting"):
        blood.save(path, {"a": 2})
    with pytest.raises(ValueError, match="Unexpected"):
        blood.aml(path)


def test_slate_verification(tmp_path):
    deg_slates.stage(tmp_path)
    for arm in "ABCD":
        props = deg_slates.packet(arm)["schema"]["properties"]
        rows = [
            {k: v.get("enum", ["prediction"])[0] for k, v in props.items()}
            for i in range(4)
        ]
        for i, row in enumerate(rows):
            if arm in "AB":
                row["age"] = props["age"]["enum"][i]
            elif arm == "C":
                row.update(selection="monotone", loss=props["loss"]["enum"][i])
            else:
                row["closure"] = str(i + 1)
        (tmp_path / f"{arm}-response.json").write_text(json.dumps(rows))
    assert len(deg_slates.slates(tmp_path)["models"]["C"]) == 4
    response = tmp_path / "D-response.json"
    response.write_text(response.read_text() + " ")
    with pytest.raises(ValueError, match="Changed slate"):
        deg_slates.slates(tmp_path)
    response.write_text("[{}]")
    with pytest.raises(ValidationError):
        deg_slates.slates(tmp_path)


def test_nominated_only():
    e = [
        {"model": "detection", "power": 4, "tail": 95, "deviance": 100},
        {"model": "turnover", "power": 2, "tail": 95, "deviance": 5},
    ]
    d = [
        {
            "K": k,
            "variable_cycle": True,
            "selection": True,
            "validation_rmse": loss,
            "dimension": i + 1,
        }
        for i, (k, loss) in enumerate([("poisson", 0.077), (4, 0.071)])
    ]
    slate = {
        "C": {"C1": {"selection": "monotone", "loss": "detection", "power": 4}},
        "D": {
            str(i): {"closure": str(k), "cycle": "variable", "fitness": "include"}
            for i, k in enumerate(["poisson", 4])
        },
    }
    result = choose(slate, e, d)
    assert result["winner_c"] == 0 and result["winner_d"] == 0


def test_blood_lock_before_holdout_and_replay(tmp_path, monkeypatch):
    """Sealed donor forecasts can be replayed without fitting to held-out values."""
    source = tmp_path / "evidence"
    source.mkdir()
    hashes = {}
    for split in ("train", "validation", "test"):
        records = [
            (f"{split}{i}", f"marker{i}", gene, 60 + 4 * i + j, 0.01 + 0.001 * j)
            for i, gene in enumerate(["TET2", "DNMT3A", "ASXL1"])
            for j in [0, 6, 13]
        ]
        path = source / f"{split}.csv"
        pd.DataFrame(
            records, columns=["person_id", "clone_id", "gene", "age", "vaf"]
        ).to_csv(path, index=False)
        hashes[path.name] = blood.sha(path)
    blood.save(source / "sha256.json", hashes)
    (tmp_path / "aml.html").write_text("synthetic")
    monkeypatch.setattr(blood, "aml", lambda _: np.arange(1.0, 8))
    spec = {
        "age": "constant",
        "strata": "gene",
        "competition": "pairwise",
        "progression": 1,
    }
    monkeypatch.setattr(
        blood,
        "slates",
        lambda _: {
            "models": {
                "A": {"A1": spec},
                "B": {"B1": dict(spec, age="sigmoid"), "B2": spec},
            },
            "audit": {},
        },
    )
    original = blood.read

    def training_only(root, split):
        assert split != "test"
        return original(root, split)

    monkeypatch.setattr(blood, "read", training_only)
    fits = blood.stage(tmp_path)
    assert len(fits) == 16
    locked = blood.lock(tmp_path, fits, "codex")
    assert locked["winners"]["B_first"]["age"] == "sigmoid"
    monkeypatch.setattr(blood, "read", original)
    result = blood.evaluate(tmp_path, "codex", locked)
    assert result["test"]["B"]["markers"] == 3
    monkeypatch.setattr(blood, "read", training_only)
    assert blood.evaluate(tmp_path, "codex", locked) == result
    (source / "test.csv").write_text("tampered")
    with pytest.raises(ValueError, match="Conflicting"):
        blood.evaluate(tmp_path, "codex", locked)
