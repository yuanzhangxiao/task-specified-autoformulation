"""Check isolation, restricted parsing and replay of fresh adult equations."""

import json

import pytest

from scripts import deg_construct as study


@pytest.fixture
def table(tmp_path):
    data = tmp_path / "data.tsv"
    data.write_text(
        "age\tcases\tpy\n" + "".join(f"{i}\t{i**2}\t100000\n" for i in range(1, 19))
    )
    return data


def candidate():
    return {
        "interpretation": "Carrier fraction",
        "hypothesis": "Competition",
        "states": [
            {"name": "x", "meaning": "others", "initial": "0.99", "rhs": "-a*x*y"},
            {"name": "y", "meaning": "carriers", "initial": "0.01", "rhs": "a*x*y"},
        ],
        "output": "y",
        "coefficients": "a is selection",
        "prediction": "Increasing",
    }


def test_prompts(table):
    a, b, c = (study.request(i, table)["task"] for i in "ABC")
    assert study.CUE not in a and b == a.replace(" Assume", study.CUE + " Assume")
    assert "decline" in c and "decline" not in b
    for task in (a, b, c):
        assert task.splitlines()[2].startswith("25-29 36 ")
        assert task.splitlines()[-1].startswith("85+ 324 ")
        assert len(task.splitlines()) == 15
    with pytest.raises(ValueError):
        study.request("AB", table)


def test_validation_fit_and_resume(table, tmp_path, monkeypatch):
    study.run(tmp_path, table, False)
    replies = (candidate(), {}, candidate() | {"output": "unknown(y)"})
    for name, reply in zip("ABC", replies, strict=True):
        (tmp_path / f"{name}-response.json").write_text(json.dumps(reply))
    study.run(tmp_path, table, True)
    result = json.loads((tmp_path / "A-fit.json").read_text())
    assert not result["peak_and_decline"]
    assert len(result["result"]["predicted"]) == 13
    for name in "BC":
        assert "failure" in json.loads((tmp_path / f"{name}-fit.json").read_text())
    monkeypatch.setattr(study, "fit", lambda *args: pytest.fail("Refit on resume"))
    study.run(tmp_path, table, True)
    (tmp_path / "A-response.json").write_text("{}")
    with pytest.raises(ValueError, match="Conflicting run"):
        study.run(tmp_path, table, True)


def test_recover_cumulative_state(table):
    from scripts import deg_equivalence as check

    reply = candidate() | {
        "states": [
            {
                "name": "x",
                "meaning": "normal",
                "initial": "1",
                "rhs": "-a*x-b*t*x*y/(1+d*t)",
            },
            {
                "name": "y",
                "meaning": "mutant",
                "initial": "0",
                "rhs": "a*x+b*t*x*y/(1+d*t)-c*y",
            },
            {"name": "z", "meaning": "removed", "initial": "0", "rhs": "c*y"},
        ],
        "output": "c*y",
    }
    with pytest.raises(ValueError, match="cannot influence"):
        study.fit(reply, table)
    reduced = check.reviewed("C", reply)
    assert len(reply["states"]) == 3 and len(reduced["states"]) == 2
    result = study.fit(reduced, table)["result"]
    states = check.inspect("C", result)["predictions"]
    assert states["90"]["removed"] > states["80"]["removed"] > 0
    assert states["90"]["mutant_among_active"] > states["90"]["mutant"]
    with pytest.raises(ValueError, match="restricted"):
        check.reviewed("C", reply | {"output": "c*y+z"})
    reply["states"][0]["rhs"] += "+z"
    with pytest.raises(ValueError, match="restricted"):
        check.reviewed("C", reply)
