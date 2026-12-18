"""Check geographic selection and the age boundary using synthetic CI5plus data."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from scripts import deg_ode_panel as panel


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    src = panel.data
    ids = pd.DataFrame(
        {
            "id_code": [15600199, 15600299, 15600201, 84000199, 15600399],
            "country_code": [156, 156, 156, 840, 156],
            "ethnic_code": [99, 99, 1, 99, 99],
            "id_label": ["Prior", "New", "Subgroup", "Excluded", "Incomplete"],
        }
    )
    ids["registry_code"] = ids.id_code // 100
    rows = pd.MultiIndex.from_product(
        [ids.id_code, [1, 2], src.YEARS, src.AGES], names=src.KEYS
    ).to_frame(index=False)
    rows["cancer_code"] = 1
    rows["py"] = np.where(rows.id_code == 15600299, 100, 500)
    rows.loc[(rows.id_code == 15600399) & (rows.age == 18), "py"] = 0
    rows.loc[(rows.id_code == 15600299) & (rows.age == 18), "py"] = 2000
    monkeypatch.setattr(panel, "COUNTRIES", {"15600299": 156})
    monkeypatch.setattr(panel, "PRIOR", (15600199,))
    monkeypatch.setattr(src, "ROOT", tmp_path)
    monkeypatch.setattr(panel, "MANIFEST", tmp_path / "selection.json")
    return ids, rows


def _archive(inputs, monkeypatch, oldest=3):
    ids, rows = inputs
    rows = rows.assign(cases=np.where(rows.id_code.eq(15600299), 2, -1))
    rows.loc[(rows.age == 18) & rows.id_code.eq(15600299), "cases"] = oldest
    path = panel.data.ROOT / panel.data.ARCHIVE
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("id_dict.csv", ids.to_csv(index=False))
        z.writestr("data.csv", rows.sample(frac=1, random_state=2).to_csv(index=False))
    monkeypatch.setattr(panel.data, "DIGEST", panel.sha(path))


def test_selection_coverage_and_boundaries(inputs):
    ids, rows = inputs
    assert panel.eligible(ids, rows).id_label.tolist() == ["New"]
    with pytest.raises(ValueError, match="metadata"):
        panel.eligible(ids, rows.assign(cases=0))
    with pytest.raises(ValueError, match="Repeated"):
        panel.eligible(ids, pd.concat([rows, rows]))
    old = (rows.age == 18) & rows.id_code.eq(15600299)
    with pytest.raises(ValueError, match="catchments"):
        panel.eligible(ids, rows[~old])
    with pytest.raises(ValueError, match="Earlier"):
        panel.eligible(ids, rows[rows.id_code != 15600199])
    with pytest.raises(ValueError, match="catchments"):
        panel.eligible(ids.assign(id_label="Same name"), rows)


def test_read_and_replay(inputs, monkeypatch):
    _archive(inputs, monkeypatch)
    dev = panel.load()
    assert list(dev) == ["15600299"]
    label, df = dev["15600299"]
    assert label == "New"
    assert list(df.columns) == ["cases", "py"]
    assert list(df.index) == list(range(6, 18))
    assert df.cases.eq(40).all() and df.py.eq(2000).all()
    manifest = json.loads(panel.MANIFEST.read_text())
    assert manifest["country"] == panel.COUNTRIES
    assert manifest["age_held"] == 18
    assert "cases" not in manifest
    full = panel.load(evaluate=True)["15600299"][1]
    assert full.loc[18].tolist() == [60, 40000]
    pd.testing.assert_frame_equal(full.iloc[:-1], df)
    pd.testing.assert_frame_equal(panel.load()["15600299"][1], df)
    panel.MANIFEST.write_text("{}")
    with pytest.raises(ValueError, match="Conflicting run"):
        panel.load()


def test_invalid_held_cases_cannot_affect_calibration(inputs, monkeypatch):
    _archive(inputs, monkeypatch, oldest=-30)
    assert len(panel.load()["15600299"][1]) == 12
    with pytest.raises(ValueError, match="boolean"):
        panel.load(evaluate="False")
    with pytest.raises(ValueError, match="Invalid registration"):
        panel.load(evaluate=True)


def test_all_reviewed_regions():
    assert len(panel.COUNTRIES) == 34
    assert len(set(panel.COUNTRIES.values())) == 8
    assert not set(panel.COUNTRIES.values()).intersection(panel.prior.EXCLUDE)
    assert not set(map(int, panel.COUNTRIES)).intersection(panel.PRIOR)
