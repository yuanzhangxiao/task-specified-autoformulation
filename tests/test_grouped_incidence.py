"""Analytic and failure controls for the age-group observation adapter."""

import numpy as np
import pytest

from autoformalism.research.grouped_incidence import Bands, candidates, fit, predict


@pytest.mark.parametrize(
    ("counts", "exposure"),
    [([2], [0]), ([2.5], [1]), ([-1], [1]), ([1], [np.inf]), ([1], [2, 3])],
)
def test_invalid_bands(counts, exposure):
    with pytest.raises(ValueError):
        Bands(np.array(counts), np.array(exposure))


def test_count_likelihood_and_calibration():
    d = Bands(np.array([0, 60]), np.array([1e5, 2e5]), start=1)
    r = np.array([40, 10, 5])
    assert d.scale(r) == pytest.approx(3)
    assert d.residuals(r)[0] ** 2 == pytest.approx(20)
    assert d.subset(1, 2).expected(r).tolist() == [10]
    with pytest.raises(ValueError):
        d.expected(r[:-1])
    with pytest.raises(ValueError):
        d.subset(0, 1).scale(r)


def test_rate_integral_and_deterministic_fit():
    pytest.importorskip("casadi")
    c = candidates()[0]
    model = c.compile()
    params = {"scale": 100, "m": 2}
    rates = predict(model, params)
    truth = 100 * np.diff(np.arange(21) ** 3) / 300
    np.testing.assert_allclose(truth, rates, rtol=1e-9)
    train = Bands(np.round(rates[5:13] * 3), np.full(8, 3e5))
    first = fit(c, model, train, 2)
    assert first == fit(c, model, train, 2)
    assert first["params"]["m"] == pytest.approx(2, abs=1e-6)


def test_compartment_mass_balance():
    pytest.importorskip("casadi")
    c = next(c for c in candidates() if c.name == "linear-constant")
    h = 0.04
    params = {"scale": 1.0, "b": np.log(h)}
    t = 5 * np.arange(21)
    # Pool solves L' = t / 50 - h L with L(0) = 0.
    pool = (t * h + np.expm1(-h * t)) / (50 * h**2)
    np.testing.assert_allclose(
        predict(c.compile(), params), np.diff(t**2 / 100 - pool) / 5
    )


def test_older_counts_cannot_change_calibration():
    from scripts.compare_age_incidence import transfer

    control = Bands(np.full(9, 10), np.full(9, 100000))
    changed = Bands(np.array([10] * 6 + [30] * 3), control.exposure)
    r = np.ones(14)
    a, b = transfer(control, r), transfer(changed, r)
    assert a["factor"] == b["factor"] == 10
    assert a["calibrated"]["rates"] == b["calibrated"]["rates"]
    assert a["calibrated"]["mape"] == 0 < b["calibrated"]["mape"]


def test_exclusion_subtracts_cases_and_keeps_one_exposure():
    import pandas as pd

    from scripts.compare_age_incidence import remove_sites

    tab = pd.DataFrame(
        {
            "registry": "x",
            "sex": 2,
            "age": 8,
            "year": 1978,
            "site": ["allcancer", "a", "b"],
            "cases": [41, 8, 3],
            "py": 12000,
        }
    )
    result = remove_sites(tab, ["a", "b"])
    assert result.cases.tolist() == [30]
    assert result.py.tolist() == [12000]
    tab.loc[1, "py"] *= 2
    with pytest.raises(ValueError, match="exposure"):
        remove_sites(tab, ["a", "b"])


def test_no_imputation_of_missing_registry_cells():
    import pandas as pd

    from scripts.compare_age_incidence import panel_groups

    with pytest.raises(ValueError, match="Incomplete"):
        panel_groups(
            pd.DataFrame(
                columns=["year", "site", "registry", "age", "sex", "cases", "py"]
            )
        )


def test_sealed_fit_can_resume_without_optimizer(tmp_path):
    from scripts.compare_age_incidence import checkpoint

    pytest.importorskip("casadi")
    c = candidates()[0]
    d = Bands(np.arange(1, 9), np.full(8, 1e5))
    first = checkpoint(tmp_path, "source", c, c.compile(), d)
    assert checkpoint(tmp_path, "source", c, None, d) == first
    with pytest.raises(ValueError, match="Incompatible"):
        checkpoint(tmp_path, "changed", c, None, d)


def test_period_check_freezes_before_scoring(tmp_path):
    import pandas as pd

    from scripts.compare_age_incidence import check_period

    index = pd.MultiIndex.from_product(
        [["Denmark", "Norway"], range(1998, 2008), range(6, 15), [1, 2]],
        names=["registry", "year", "age", "sex"],
    )
    panel = index.to_frame(index=False).assign(site="allcancer", cases=20, py=100000)
    shapes = {sex: {"model": np.ones(14).tolist()} for sex in ["1", "2"]}
    result = check_period(panel, shapes, tmp_path, {})
    assert result["Denmark-2"]["model"]["mape"] == 0
    panel.loc[panel.age >= 12, "cases"] *= 2
    result = check_period(panel, shapes, tmp_path, {})
    assert result["Denmark-2"]["model"]["mape"] == 50
    panel.loc[panel.age == 6, "cases"] *= 2
    with pytest.raises(ValueError, match="forecasts"):
        check_period(panel, shapes, tmp_path, {})
