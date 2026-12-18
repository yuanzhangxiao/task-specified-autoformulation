"""Check age-specific extraction and rounding with synthetic registry counts."""

import zipfile
from xml.etree import ElementTree as et

import numpy as np
import pandas as pd
import pytest

from scripts import deg_hybrid_panel as panel


@pytest.fixture
def synthetic():
    return pd.DataFrame(
        [
            (sex, age, n, r)
            for age in panel.AGES.values()
            for sex, n, r in (("Males", 100, 50.0), ("Females", 50, 100.0))
        ],
        columns=["sex", "age", "cases", "rate"],
    )


def test_reconstruct_and_pool(synthetic):
    frame = panel.combine(synthetic.iloc[::-1])
    assert frame.age.tolist() == list(range(25, 91, 5))
    np.testing.assert_array_equal(frame.cases, 150)
    np.testing.assert_array_equal(frame.py, 250000.0)
    np.testing.assert_array_equal(frame.rate, 60.0)
    assert ((frame.rate_min < frame.rate) & (frame.rate < frame.rate_max)).all()
    np.testing.assert_allclose(frame.rate_min, 150 / (100 / 49.95 + 50 / 99.95))


@pytest.mark.parametrize(
    "key,wrong",
    [("rate", 0.0), ("cases", np.nan), ("cases", 0.0), ("age", 27), ("sex", "Other")],
)
def test_missing_or_bad(synthetic, key, wrong):
    synthetic.loc[0, key] = wrong
    with pytest.raises(ValueError):
        panel.combine(synthetic)


def test_incomplete_and_duplicated(synthetic):
    for df in (synthetic.iloc[:-1], pd.concat([synthetic, synthetic.iloc[[0]]])):
        with pytest.raises(ValueError):
            panel.combine(df)


def test_extract_resume_and_reject_tamper(tmp_path, monkeypatch, synthetic):
    root = et.Element("sheet")
    for tag in ("Table_1", "Table_2"):
        table = et.SubElement(root, panel.TABLE + "table", {panel.TABLE + "name": tag})
        for sex, age, count, rate in synthetic.itertuples(index=False, name=None):
            label = next(s for s, t in panel.AGES.items() if t == age)
            for name in ("Age-specific", "Age-standardised"):
                row = et.SubElement(table, panel.TABLE + "table-row")
                cells = (
                    panel.SITE,
                    "description",
                    "Country",
                    "E92000001",
                    "England",
                    "All",
                    sex,
                    label,
                    count,
                    name,
                    rate,
                )
                for value in cells:
                    et.SubElement(row, panel.TABLE + "table-cell").text = str(value)
    path = tmp_path / "england19.ods"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("content.xml", et.tostring(root))
    with pytest.raises(ValueError, match="Changed England workbook"):
        panel.load(tmp_path)
    monkeypatch.setattr(panel, "DIGEST", panel.sha(path))
    expected = panel.combine(synthetic)
    for _ in range(2):
        pd.testing.assert_frame_equal(panel.load(tmp_path), expected)
    (tmp_path / "england19.tsv").write_text("drift")
    with pytest.raises(ValueError, match="Changed England table"):
        panel.load(tmp_path)
