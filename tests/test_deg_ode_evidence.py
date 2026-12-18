"""Synthetic controls for the prediagnostic, case-enriched blood series."""

import json

import pytest

from scripts import deg_ode_evidence as data


def fixture():
    people = [
        {"A": "a", "B": "CASE", "C": "75", "J": "b"},
        {"A": "b", "B": "CONTROL", "J": "a"},
        {"A": "c", "B": "CASE", "C": "67", "J": "missing"},
    ]
    clones = [
        {"A": "a", "C": "A_v, B_v, C_v, X, chrX_GAIN"},
        {"A": "a", "C": "D_v, Z"},
        {"A": "b", "C": "B_v"},
    ]
    calls = [
        {
            "A": f"a_s{idx}",
            "B": age,
            "C": lead,
            "D": "75",
            "K": "100",
            "L": "1" if marker == "A" else "6",
            "P": marker,
            "T": "v",
        }
        for idx, age, lead, markers in [(1, "70", "60", "AB"), (2, "74", "8", "BCD")]
        for marker in markers
    ]
    calls.append({"A": "b_s1", "B": "75", "K": "70", "L": "4", "P": "B", "T": "v"})
    return calls, clones, people


def test_donor_denominator_placeholders_and_cooccurrence():
    result = data.aggregate(*fixture())
    cases = result["CASE"]
    assert cases["n"] == 2 and cases["paired"] == 1
    assert cases["inferred"] == [1, 1, 1, 1]
    assert cases["named"] == [1, 1, 1, 1]
    assert cases["any_draw"]["3"]["same_draw"] == [1, 1, 1, 0]
    key = "same_draw_and_inferred_clone"
    assert cases["any_draw"]["3"][key] == [1, 1, 0, 0]
    early = cases["minimum_months_before_diagnosis"]
    assert early["1"]["60"][key] == [1, 1, 0, 0]
    assert early["3"]["60"][key] == [1, 0, 0, 0]
    assert not result["CONTROL"]["minimum_months_before_diagnosis"]
    assert result["CONTROL"]["any_draw"]["5"][key] == [0, 0, 0, 0]
    calls, clones, people = fixture()
    clones[0]["C"] = "A_v, B_v, C_v, Z"
    cases = data.aggregate(calls, clones, people)["CASE"]
    assert cases["inferred"] == [1, 1, 1, 1]
    assert cases["named"] == [1, 1, 1, 0]


@pytest.mark.parametrize(
    ("index", "key", "value", "reason"),
    [
        (0, "L", "101", "invalid reads"),
        (0, "C", "2", "timing"),
        (0, "P", "E", "Unmatched"),
        (1, "C", "A_v,A_v", "Invalid events"),
        (2, "J", "a", "Inconsistent match"),
    ],
)
def test_invalid_rows_fail(index, key, value, reason):
    tables = fixture()
    tables[index][0][key] = value
    with pytest.raises(ValueError, match=reason):
        data.aggregate(*tables)


def test_wrong_source_digest(tmp_path):
    (tmp_path / data.FILE).write_bytes(b"unrecognized supplement")
    with pytest.raises(ValueError, match="Changed Watson"):
        data.prepare(tmp_path)


def test_atomic_replay_and_conflict(monkeypatch, tmp_path):
    x = tmp_path / data.FILE
    x.write_bytes(b"test supplement")
    monkeypatch.setattr(data, "DIGEST", data.sha(x))
    monkeypatch.setattr(data, "read", lambda path: fixture())
    values = {
        "CASE": {"paired": 46, "n": 47, "inferred": [42, 29, 17, 8]},
        "CONTROL": {"paired": 46, "n": 46},
    }
    monkeypatch.setattr(data, "aggregate", lambda *_: values)
    assert data.prepare(tmp_path) == data.prepare(tmp_path)
    assert json.loads((tmp_path / "aggregate.json").read_text()) == values
    (tmp_path / "aggregate.json").write_text("{}")
    with pytest.raises(ValueError, match="Conflicting run"):
        data.prepare(tmp_path)
