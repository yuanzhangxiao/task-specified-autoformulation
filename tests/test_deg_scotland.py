"""Check age coding, unit cross-checks and reproducible Scottish extraction."""

import numpy as np
import pandas as pd
import pytest

from scripts import deg_scotland as scot


@pytest.fixture
def source_rows():
    index = np.arange(1, 20)
    counts = np.array([index * 3, index, index * 2])
    py = np.array([index * 6, index * 2, index * 4]) * 1_000
    frame = pd.DataFrame(
        {
            "Country": "S92000003",
            "Year": "2020-2024",
            "CancerSite": "All cancer types",
            "CancerSiteICD10Code": scot.DEFINITION,
            "Sex": scot.SEXES,
            "IncidencesAllAges": counts.sum(1),
            "CrudeRate": 100_000 * counts.sum(1) / py.sum(1),
        }
    )
    for i, group in enumerate(scot.GROUPS):
        frame[f"IncidencesAge{group}"] = counts[:, i]
        frame[f"IncidenceRateAge{group}"] = 100_000 * counts[:, i] / py[:, i]
    return frame


def test_groups(source_rows):
    frame = pd.concat([source_rows.assign(CancerSite="Other"), source_rows.iloc[::-1]])
    data = scot.panel(frame)
    assert data.age.tolist() == list(range(6, 20))
    assert data.rate1e5.eq(50).all()
    assert data.cases.tolist()[-2:] == [54, 57]
    assert data.py.tolist()[-2:] == [108000, 114000]


@pytest.mark.parametrize(
    "column,new_value",
    [
        ("Year", "2015-2019"),
        ("CancerSiteICD10Code", "C00-C44"),
        ("IncidenceRateAge90AndOver", 0.0),
        ("IncidencesAge85To89", 1),
        ("IncidenceRateAge90AndOver", 25.0),
        ("CrudeRate", 5.0),
    ],
)
def test_invalid_group(source_rows, column, new_value):
    source_rows.loc[0, column] = new_value
    with pytest.raises(ValueError):
        scot.panel(source_rows)


def test_repeat_and_refuse_drift(source_rows, tmp_path, monkeypatch):
    path = tmp_path / "scotland.csv"
    source_rows.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Changed Scottish source"):
        scot.prepare(tmp_path)
    monkeypatch.setattr(scot, "DIGEST", scot.sha(path))
    manifest = scot.prepare(tmp_path)
    assert scot.prepare(tmp_path) == manifest
    table = tmp_path / "scotland.tsv"
    assert manifest["sha256"][table.name] == scot.sha(table)
    table.write_text("changed")
    with pytest.raises(ValueError, match="Changed Scottish panel"):
        scot.prepare(tmp_path)
