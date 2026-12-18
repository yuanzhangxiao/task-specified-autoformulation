"""Verify matched registry selection and sealed replay using synthetic cells."""

import itertools
import json
import zipfile

import pandas as pd
import pytest

from scripts import deg_external as ext


@pytest.fixture
def cells():
    keys = itertools.product(ext.MAPPING, (1, 2), ext.YEARS, ext.AGES)
    df = pd.DataFrame(keys, columns=ext.KEYS)
    return df.assign(cancer_code=1, cases=2, py=5000)


def test_aggregate_and_exclusions(cells):
    extra = [
        cells.assign(**{key: val}, cases=5000)
        for key, val in [
            ("id_code", 41000299),  # Nested Busan record
            ("cancer_code", 11),  # Lung, already in all sites
            ("year", 2007),
            ("age", 19),
            ("sex", 3),
        ]
    ]
    result = ext.aggregate(pd.concat([*extra, cells]))
    assert list(result.columns) == ["country", "age", "cases", "py", "rate1e5"]
    assert result.country.unique().tolist() == list(ext.COUNTRIES)
    assert result.rate1e5.eq(40).all()
    for country, codes in ext.COUNTRIES.items():
        selected = result[result.country == country]
        assert selected.age.tolist() == list(ext.AGES)
        assert selected.cases.eq(40 * len(codes)).all()
        assert selected.py.eq(100_000 * len(codes)).all()


@pytest.mark.parametrize("key,value", [("cases", -1), ("cases", 0.5), ("py", 0)])
def test_bad_cells(cells, key, value):
    with pytest.raises(ValueError, match="Invalid count"):
        ext.aggregate(cells.assign(**{key: value}))
    with pytest.raises(ValueError, match="Incomplete or duplicate"):
        ext.aggregate(cells.iloc[:-1])
    with pytest.raises(ValueError, match="Incomplete or duplicate"):
        ext.aggregate(pd.concat([cells, cells.iloc[:1]]))


def test_pinned_replay_and_drift(cells, tmp_path, monkeypatch):
    path = tmp_path / ext.ARCHIVE
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data.csv", cells.to_csv(index=False))
        ids = pd.DataFrame(
            {
                "id_code": ext.MAPPING.keys(),
                "ethnic_code": 99,
                "id_label": ext.MAPPING.values(),
            }
        )
        archive.writestr("id_dict.csv", ids.to_csv(index=False))
        archive.writestr("cancer_dict.csv", "cancer_code,icd10\n1,C00-96/C44\n")
        archive.writestr("info.json", json.dumps({"database": {"version": "2024 1.1"}}))
    with pytest.raises(ValueError, match="Changed CI5plus source"):
        ext.prepare(tmp_path)
    monkeypatch.setattr(ext, "DIGEST", ext.sha(path))
    manifest = ext.prepare(tmp_path)
    panel = tmp_path / "panel.tsv"
    assert manifest["sha256"]["panel.tsv"] == ext.sha(panel)
    assert ext.prepare(tmp_path) == manifest
    panel.unlink()
    assert ext.prepare(tmp_path) == manifest
    assert ext.sha(panel) == manifest["sha256"]["panel.tsv"]
    panel.write_text("invalid")
    with pytest.raises(ValueError, match="Changed external panel"):
        ext.prepare(tmp_path)
