"""Independent checks of the competitive model and its scoring boundaries."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from scripts import deg_downturn as study


@pytest.mark.parametrize("model", study.POWERS)
def test_competition(model):
    power = study.POWERS[model][-1]
    params = {"log10_u": -1.7, "sigma": 13, "k": 11, "theta": 0.18, "c": 1.3, "d": 47}
    result = study.trajectory(model, power, params)
    n, p = result["normal"], result["mutant"]
    np.testing.assert_allclose(n + p, 1.0)
    assert (p >= 0).all() and (n >= 0).all()
    if model != "reversal":
        assert np.all(np.diff(p) >= 0)

    def rhs(t, y):
        s = 13 if model == "fixed" else 13 * np.tanh(11 * (t - 0.18))
        if model == "reversal":
            s -= 47 * t**power
        r = np.exp(-1.3 * t**power) if model == "turnover" else 1.0
        return r * (1 - y) * (10**-1.7 + s * y)

    direct = solve_ivp(
        rhs,
        (0, 1),
        [0.0],
        t_eval=np.linspace(0, 1, len(p)),
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
    )
    np.testing.assert_allclose(p, direct.y[0], atol=2e-7)


def test_average_and_limits():
    ages = np.linspace(0, 100, 201)
    for end in study.TAILS:
        out = study.average(ages**2, end, 2)
        edges = np.r_[np.arange(25, 86, 5), end]
        np.testing.assert_allclose(out, np.diff(edges**3) / (3 * np.diff(edges)))
    with pytest.raises(ValueError):
        study.average(ages, 92, 2)
    with pytest.raises(ValueError):
        study.bounds("detection", 0)
    with pytest.raises(ValueError):
        study.bounds("fake", 4)
    with pytest.raises(ValueError):
        study.check_counts(np.ones(12), np.ones(13))


def test_profiled_scale_and_fit():
    p = study.trajectory("fixed", 0, {"log10_u": -2.0, "sigma": 12.0})
    cases = np.rint(study.average(p["rate"], 95, study.STEPS) * 1e6)
    exposure = np.full(13, 1e7)
    fit = study.fit_start("fixed", 0, 95, cases, exposure, 0)
    assert fit["eu_mape"] < 0.01
    assert np.dot(exposure, fit["predicted"]) / 1e5 == pytest.approx(cases.sum())
    assert fit["params"]["C"] == pytest.approx(1e4, rel=0.001)


def test_observation_and_turnover_differ_in_latent_state():
    params = {"log10_u": -1.5, "sigma": 12, "k": 5, "theta": 0.2, "c": 1}
    control = study.trajectory("monotone", 0, params)
    detection = study.trajectory("detection", 4, params)
    turnover = study.trajectory("turnover", 4, params)
    np.testing.assert_array_equal(control["mutant"], detection["mutant"])
    np.testing.assert_array_equal(detection["detection"], turnover["turnover"])
    assert turnover["mutant"][-1] < detection["mutant"][-1]
    assert detection["rate"][-1] < control["rate"][-1]


def test_freeze_resume_and_transfer(tmp_path, monkeypatch):
    path = tmp_path / "cases.tsv"
    path.write_text(
        "age\tcases\tpy\n" + "".join(f"{i}\t{i**2}\t100000\n" for i in range(1, 19))
    )
    monkeypatch.setattr(study, "STARTS", 1)
    monkeypatch.setattr(study, "TAILS", (95,))
    monkeypatch.setattr(study, "POWERS", {"monotone": (0,)})
    out = tmp_path / "run"
    locked = study.fit_all(path, out)
    assert locked["eu"] == [float(i**2) for i in range(6, 19)]
    assert locked["ages"][0] == "25-29" and locked["ages"][-1] == "85+"
    assert locked["fits"][0]["selected"]
    assert "us" not in locked and (out / "adult-shift.json").exists()
    with pytest.raises(FileNotFoundError):
        study.score_us(out, tmp_path / "missing")
    monkeypatch.setattr(study, "fit_start", lambda *a, **kw: pytest.fail("refit"))
    assert study.fit_all(path, out) == locked
    monkeypatch.setattr(study.seer, "observed", lambda _: [0] * 6 + locked["eu"])
    results = study.score_us(out, path)
    assert results["fits"][0]["us_mape"] == pytest.approx(locked["fits"][0]["eu_mape"])
    path.write_text(path.read_text().replace("100000", "110000"))
    with pytest.raises(ValueError, match="Existing run differs"):
        study.fit_all(path, out)


def test_invalid_source(tmp_path):
    path = tmp_path / "cases.tsv"
    path.write_text("age\tcases\tpy\n1\t101\t100000\n")
    with pytest.raises(ValueError, match="age group"):
        study.read_counts(path)
