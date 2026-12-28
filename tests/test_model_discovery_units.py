"""Independent role assignment and replay cases for the units-only claim."""

import json
from copy import deepcopy

import pytest

from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import cli, sensors, units


def panel():
    link = {"citation": "line 5", "claim": {"role": "required"}}
    assignments = {
        "alpha": {
            "roles": [{"binding": link, "status": "consistent", "eligible": ["a"]}],
            "eligible": ["a"],
        },
        "beta": {"roles": [], "eligible": []},
    }
    measured = [1, 3, 2, 5]
    state = {
        "status": "ready",
        "coordinates": {"a": [1, 3, 2, 3], "b": measured},
        "sensors": {k: {"assignment": v} for k, v in assignments.items()},
    }
    return {
        "events": ["s", "p"],
        "lengths": [2, 2],
        "observations": {"alpha": measured, "beta": measured},
        "method": sensors.sources(),
        "selection": "the-model",
        "mapping": {"revision": {"forecast": "g"}},
        "models": {"g": {"primary": state, "refined": deepcopy(state)}},
        "references": {"alpha": {"links": [link]}, "beta": {"links": []}},
    }


def test_units_cli_never_takes_an_unrelated_coordinate(tmp_path, capsys):
    src = tmp_path / "readings"
    dest = tmp_path / "bounds"
    v = panel()
    tag = ids.write(src / "sensors.json", v)[ids.DIGEST]
    args = ["units", str(src), tag, str(dest)]
    cli.main(args)
    record = json.loads(capsys.readouterr().out)
    row = ids.read(dest / "units.json", record["units"])["models"]["g"]["sensors"]
    assert row["alpha"]["conditional"] == "no_declared_error"
    assert row["alpha"]["coordinates"].keys() == {"a"}
    fixed = row["alpha"]["coordinates"]["a"]["fixed"]
    assert fixed["error"]["value"] == 1 and {w["event"] for w in fixed["witness"]} == {
        "s",
        "p",
    }
    assert row["beta"]["conditional"] == "no_independent_link"
    assert units.run(src, tag, dest, verify=True)[ids.DIGEST] == record["units"]
    assert ids.read(src / "sensors.json", tag)["selection"] == "the-model"
    query = tmp_path / "limit.json"
    req = {"version": 1, "sensors": tag, "absolute_error": {"alpha": 0.4}}
    query.write_text(json.dumps(req))
    out = units.run(src, tag, tmp_path / "limits", limits=query)
    assert out["physical_identity"] == "unestablished"
    assert (
        out["models"]["g"]["sensors"]["alpha"]["conditional"]
        == "all_incompatible_under_bands"
    )
    with pytest.raises(ValueError):
        units.run(src, tag, dest, limits=query, verify=True)
    with pytest.raises(ValueError, match="dedicated"):
        units.run(src, tag, src)
    query.write_text(json.dumps(req | {"sensors": "another"}))
    with pytest.raises(ValueError, match="Different"):
        units.allowances(query, tag, set(v["observations"]))


def test_constant_and_sensitivity():
    def outcome(other, y, lim):
        return units.coordinate([1, 2], other, y, ["s"], [2], lim)["status"]

    assert outcome([1, 2], [2, 4], 0) == "compatible_at_fixed_samples"
    assert outcome([1, 2.2], [1, 2.1], 0) == "sensitive_to_resolution"
    assert outcome([1, 2], [1, 1], 0) == "constant_sensor"
    with pytest.raises(ValueError, match="schedule"):
        units.coordinate([1, 2], [1, 2], [2, 4], ["one", "one"], [1, 1], 0.01)


def test_role_conflicts_are_not_quietly_resolved():
    v = panel()
    item = v["models"]["g"]
    item["refined"]["sensors"]["alpha"]["assignment"]["eligible"] = ["b"]
    with pytest.raises(ValueError, match="across resolutions"):
        units.assess(v, item, {})
    item["primary"] = deepcopy(item["refined"])
    with pytest.raises(ValueError, match="Changed participant"):
        units.assess(v, item, {})
    v = panel()
    item = v["models"]["g"]
    for resolution in item.values():
        r = resolution["sensors"]["alpha"]["assignment"]
        r["eligible"] = []
        r["roles"][0]["eligible"] = []
    assert (
        units.assess(v, item, {})["sensors"]["alpha"]["conditional"]
        == "no_common_participant"
    )
    item["refined"]["status"] = "incomplete"
    assert units.assess(v, item, {})["status"] == "unavailable"
