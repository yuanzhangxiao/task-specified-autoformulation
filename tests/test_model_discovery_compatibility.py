"""Ordering diagnostics cannot change an interpretation or choose a new witness."""

import json

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.mechanism_integration import orders
from scripts.model_discovery import cli, compatibility


def _report():
    def resolution(scale):
        return {
            "status": "ready",
            "coordinates": {"a": [0.0, 1.0, scale, 3.0], "b": [0.0, 3.0, 1.0, 4.0]},
            "sensors": {"w": {"assignment": {"eligible": ["a"], "status": "unique"}}},
        }

    return {
        "mapping": {"revision": {"forecast": "model"}},
        "events": ["first", "next"],
        "lengths": [2, 2],
        "observations": {"w": [0.0, 3.0, 1.0, 4.0]},
        "models": {
            "model": {"primary": resolution(2.0), "refined": resolution(2.00001)}
        },
    }


def test_excluded_but_exploratory_coordinate_possible(tmp_path, capsys):
    pin = ids.write(tmp_path / "sensors.json", _report())[ids.DIGEST]
    cli.main(["order", str(tmp_path), pin])
    tag = json.loads(capsys.readouterr().out)["compatibility"]
    result = ids.read(tmp_path / "compatibility.json", tag)
    w = result["models"]["model"]["sensors"]["w"]
    assert w["eligible"] == ["a"]
    assert not w["coordinates"]["b"]["relaxed"]["exact_link_excluded"]
    a = w["coordinates"]["a"]["relaxed"]
    assert a["error"] == 1 and a["exact_link_excluded"]
    pair = a["directions"]["increasing"]["pair"]
    assert [(x["event"], x["sample"]) for x in pair] == [("first", 1), ("next", 0)]
    assert compatibility.run(tmp_path, pin, verify=True) == tag
    with pytest.raises(ValueError):
        compatibility.run(tmp_path, "d" * 64)
    (tmp_path / "compatibility.json").write_text("{}")
    with pytest.raises(ValueError):
        compatibility.run(tmp_path, pin, verify=True)


def test_failed_refinement_and_misalignment_are_not_identity():
    d = _report()
    model = d["models"]["model"]
    d["lengths"] = [1, 2]
    with pytest.raises(ValueError, match="schedule"):
        compatibility.assess(d, model)
    model["refined"]["sensors"]["w"]["assignment"]["eligible"] = ["b"]
    with pytest.raises(ValueError, match="assignment"):
        compatibility.assess(d, model)
    del model["primary"]["coordinates"]["a"]
    with pytest.raises(ValueError, match="coverage"):
        compatibility.assess(d, model)
    model["refined"] = {"status": "numerical_failure"}
    assert compatibility.assess(d, model)["status"] == "unavailable"


def test_panel_boundary(tmp_path):
    folder = tmp_path / "physical"
    path = folder / "cases" / "arm" / "packet"
    path.mkdir(parents=True)
    (tmp_path / "training").mkdir()
    t = ids.write(
        tmp_path / "training/lock.json", {"cases": {"arm": {"packet": "model"}}}
    )
    r = ids.write(
        folder / "interpretations.json",
        {"selection": t[ids.DIGEST], "mapping": {"arm/packet": "roster"}},
    )
    audit = ids.write(
        path / "sensors.json",
        _report()
        | {"method": "method", "selection": "model", "interpretation": "roster"},
    )
    panel = {
        "selection": t[ids.DIGEST],
        "method": "method",
        "interpretations": r[ids.DIGEST],
        "mapping": {"arm/packet": audit[ids.DIGEST]},
    }
    stamp = ids.write(folder / "manifest.json", panel)[ids.DIGEST]
    assert orders.run(tmp_path, stamp) == orders.run(tmp_path, stamp, verify=True)
    (folder / "manifest.json").unlink()
    new = ids.write(folder / "manifest.json", panel | {"mapping": {}})[ids.DIGEST]
    with pytest.raises(ValueError, match="roster"):
        orders.run(tmp_path, new, verify=True)
