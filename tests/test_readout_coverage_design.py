"""Public trigger, non-selection and next-form ordering on synthetic records."""

from copy import deepcopy
from dataclasses import replace

import pytest

from scripts.process_evidence import study
from scripts.process_evidence.coordinates import Link
from scripts.readout_coverage import design
from tests.test_stationary_control_fitting import fixture


def case():
    b, rows, d, _, _, claims = fixture()
    return study.Case("opaque", b, d, rows, {}, {}, claims, "binding")


def test_invitation_requires_more_than_dimension():
    c = case()
    role = design.inventory(c)["roles"]["u1-y1"]
    assert not role["reasons"] and role["compatible"]
    bad = replace(c, bound={"process": [], "strict": []})
    assert design.inventory(bad)["roles"]["u1-y1"]["reasons"] == ["no_bound_adaptation"]
    prohibited = replace(
        c,
        bound=c.bound
        | {"strict": [{**c.bound["strict"][0], "kind": "exclusive_relay"}]},
    )
    found = design.inventory(prohibited)["roles"]["u1-y1"]
    assert found["compatible"] and found["reasons"] == ["exclusive_relay"]
    with pytest.raises(ValueError, match="Ineligible"):
        design.screen(prohibited, found, {})


def test_distinct_forms_both_orders_and_nominee_parity(monkeypatch):
    c = case()
    inventory = design.inventory(c)
    law = Link("linear", "level", "linear", 1.0, "u1", "y1")
    seeds = [[1.0, 2.0, 3.0], [0.6, 1.2, 1.8]]
    rows = [
        (0.02, law, seeds),
        (0.5, replace(law, link="log"), seeds),
        (0.04, replace(law, feedback="cubic"), seeds),
    ]
    history = []

    def stub(*args):
        history.append(1)
        return rows, 30

    monkeypatch.setattr(design.balance, "shortlist", stub)
    records = design.screen(c, inventory["roles"]["u1-y1"], inventory["controls"])
    assert len(history) == 1 and records["regressions"] == 30
    forms = records["forms"]
    assert [f["raw_rank"] for f in forms] == [1, 3, 2]
    assert [f["within_link"] for f in forms] == [1, 1, 2]
    opts = {"a": design.option(forms[0], 0), "b": design.option(forms[0], 1)}
    opts["contrast"] = opts["b"] | {"focus": True}
    assert design.nominations({"r": records}, {"options": opts}) == {
        forms[0]["key"]: ["a", "b"]
    }
    changed = deepcopy(opts)
    changed["a"]["initial"][0] = 0.56
    with pytest.raises(ValueError, match="changed"):
        design.nominations({"r": records}, {"options": changed})
    with pytest.raises(ValueError, match="Incomplete"):
        design.nominations({"r": records}, {"options": {"a": opts["a"]}})
    rows.append(rows[0])
    with pytest.raises(ValueError, match="Invalid returned"):
        design.screen(c, inventory["roles"]["u1-y1"], inventory["controls"])


def test_real_unchanged_screen_on_synthetic_rows():
    c = case()
    inv = design.inventory(c)
    r = design.screen(c, inv["roles"]["u1-y1"], inv["controls"])
    assert r["regressions"] > 0 and len(r["forms"]) > 1
    assert all(v["restriction"] == "eligible" for v in r["forms"])


def test_role_scan_ignores_names_and_refuses_unsupported_joint_graphs():
    from scripts.feedback_paths.integrate import Data
    from tests.test_rivals_grammar import problem

    c = case()
    fields = c.brief.task.model_dump(mode="json")
    mapping = {"drive": "omega", "position": "alpha"}
    for channel in fields["channels"]:
        channel["name"] = mapping[channel["name"]]
    for mechanism in fields["mechanisms"]:
        for k in ("source", "target"):
            mechanism[k] = mapping[mechanism[k]]
    new = replace(
        c.brief, text="Renamed", task=type(c.brief.task).model_validate(fields)
    )
    rows = deepcopy(c.rows)
    for j, r in enumerate(rows):
        r["trajectory_id"] = f"train_{20 - j:03d}"
        for section in ("inputs", "targets"):
            r[section] = {mapping[k]: v for k, v in r[section].items()}
    adapted = replace(
        c, brief=new, rows=rows, data=Data.prepare(new, rows), key="changed"
    )
    assert design.inventory(adapted) == design.inventory(c)
    extra = replace(
        c.brief,
        task=problem(
            ["a", "b"],
            ["first", "second"],
            [
                {"kind": "delayed_path", "source": "a", "target": "first"},
                {"kind": "delayed_path", "source": "b", "target": "second"},
            ],
        ),
    )
    multi = replace(c, brief=extra, rows=[])
    roles = design.inventory(multi)["roles"]
    assert len(roles) == 4 and all(not p["compatible"] for p in roles.values())
