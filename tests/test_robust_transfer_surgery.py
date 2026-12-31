"""Graph edits have to preserve the original variable and coefficient bindings."""

from dataclasses import asdict, replace

import pytest

from scripts.feedback_paths.graph import Flow, Model
from scripts.protected_functions import diagnosis
from scripts.robust_transfer import models, surgery
from tests.test_function_revision_field import term
from tests.test_robust_transfer_models import one


def pair():
    g = Model(
        ("stock", "signed"),
        (
            Flow(("+y1",), "level", ("u1",), True),
            Flow(("-y1",), "level", ("y1",)),
            Flow(("-z1", "-y1"), "sat", ("z1", "y1")),
            Flow(("+z1",), "level", ()),
            Flow(("+z2",), "tanh", ("u1",), True),
            Flow(("+y1",), "level", ("z2",), True),
        ),
    )
    return surgery.Seed(
        asdict(g), [0.1, 0.2, 0.03, 0.04, 0.05, 0.06, 0.7, 0.8, 0.9, -0.11], None
    )


def test_removal_drops_joint_flux_and_renumbers_surviving_width_initial_and_link():
    p = one()
    s = pair()
    missing = diagnosis.audit(p.data, s.model, 0.001)
    d, _ = surgery.direct(p, s, missing)
    assert d.link == {"source": "u2", "target": "y1", "index": 6, "replaced": None}
    r = surgery.retarget(p, d, latent="z1")
    assert r.cut["keep"] == [0, 1, 4, 5, 6]
    assert r.model["hidden"] == ["signed"] and r.link["index"] == 4
    assert r.theta == [0.1, 0.2, 0.05, 0.06, 0.0, 0.8, -0.11]
    assert r.model["flows"][2]["effects"] == ["+z1"]
    assert r.model["flows"][3]["factors"] == ["z1"]
    assert models.floor(p.data, r.model)["y1"] == 0
    with pytest.raises(ValueError, match="new link"):
        surgery.retarget(p, r, drop=4)
    with pytest.raises(ValueError, match="missing input"):
        surgery.retarget(p, d, pair=("u2", "y1"))


def test_function_scope_renames_retained_argument_and_cannot_drop_it():
    p = one()
    a = term()
    a["axes"][1]["name"] = "z2"
    s = replace(pair(), addition=a, theta=[*pair().theta, 0.23])
    child = surgery.retarget(p, s, latent="z1")
    assert child.addition["axes"][1]["name"] == "z1" and child.theta[-1] == 0.23
    assert s.addition["axes"][1]["name"] == "z2"
    assert surgery.blend(p.data, child, 0).theta[-1] == 0.115
    with pytest.raises(ValueError, match="retained"):
        surgery.retarget(p, s, latent="z2")
    with pytest.raises(ValueError, match="Missing contribution of z2"):
        surgery.retarget(p, s, drop=5)


def test_inactive_hidden_first_and_cannot_reintroduce_an_information_gap():
    p, s = one(), pair()
    trial = {"edges": [{"source": "z2", "target": "y1", "active": True}]}
    picked, checks = surgery.smaller(p, s, trial)
    assert [r.cut["latent"] for r in picked] == ["z1", "z2"]
    assert len(checks) == 8
    d = surgery.retarget(p, s, pair=("u2", "y1"))
    inherited = replace(d, link=None)
    gone, raw = surgery.check(p, inherited, models.floor(p.data, d.model), drop=6)
    assert gone is None and raw["declined"] == "increased_structural_floor"
    assert not raw["rollout"]


def test_cap_drop_search_does_not_invent_a_thirteenth_process():
    p, s = one(), pair()
    more = tuple(
        Flow(("+y1",), shape, ("u1",), True)
        for shape in ("sat", "hill", "tanh", "log", "sin", "inhibit")
    )
    old = models.restore(p.data.brief, s.model)
    m = replace(old, flows=(*old.flows, *more))
    base = replace(
        s,
        model=asdict(m),
        theta=s.theta[:6] + [0.001] * 6 + [0.7, 0.8] + [1.0] * 6 + s.theta[-2:],
    )
    selected, info = surgery.direct(p, base, diagnosis.audit(p.data, base.model, 0.001))
    assert (
        len(info) == len(selected.model["flows"]) == 12 and selected.link["index"] == 11
    )
    j = selected.link["replaced"]
    assert info[j]["loss"] == min(v["loss"] for v in info if v["loss"] is not None)
