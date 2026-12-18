"""No case from the oldest band may enter local calibration."""

import numpy as np
import pandas as pd
import pytest

from scripts import deg_forecast as fc


def test_calibration_and_integrator():
    x = [-4.8, -0.7, 5.4]
    y = fc.emergence(x)
    np.testing.assert_allclose(y[25:], fc.emergence(x, 48)[25:], rtol=3e-5)
    age = np.arange(6, 18)
    cases = np.rint(fc.cell.group(y)[:12] * 1e5)
    df = pd.DataFrame({"cases": cases, "py": 1e6}, index=age)
    fit = fc.calibrate("emergence", "power", {}, df)
    assert fit["parameters"] == pytest.approx(x, abs=1e-4)
    df.loc[18] = [1, 1]
    with pytest.raises(ValueError):
        fc.calibrate("emergence", "power", {}, df)


def test_select_by_young_exposure():
    ids = pd.DataFrame({"id_code": [2, 3], "country_code": [1, 1]})
    df = pd.MultiIndex.from_product(
        [[2, 3], [1, 2], fc.data.YEARS, fc.data.AGES], names=fc.data.KEYS
    ).to_frame(index=False)
    df["py"] = np.where(df.id_code == 2, 10, 5)
    df.loc[(df.id_code == 3) & (df.age == 18), "py"] = 1e8
    assert fc.regions(df, ids).id_code.tolist() == [2]
    assert fc.regions(df.iloc[1:], ids).id_code.tolist() == [3]
    with pytest.raises(ValueError):
        fc.regions(pd.concat([df, df]), ids)


def test_outcome_scoring(tmp_path):
    with pytest.raises(ValueError, match="Freeze"):
        fc.run(tmp_path, True)
    held = pd.DataFrame({"id_code": [11], "age": [18], "cases": [80], "py": [100000]})
    r = {"label": "Sample", "age80": 100, "models": {"d": {"predicted": [80]}}}
    summary = fc.report({"11": r}, held.set_index(["id_code", "age"]))["summary"]
    assert summary["d"]["direction"] == 1 and not summary["d"]["mape"]
    assert summary["carry"]["mape"] == 25
