"""Generic signed graphs on artificial inputs, requirements and observations."""

from dataclasses import replace

from scripts.feedback_paths.graph import Flow, Model
from scripts.joint_construction import bounds, compose, search
from tests.test_feedback_paths_campaign import brief
from tests.test_joint_construction_bounds import rows

DS = [
    {
        "y": "y1",
        "u": "u1",
        "extra": [],
        "pre": "sat",
        "self": "log",
        "post": "tanh",
        "product": "squared",
    }
]


def requirement(kind, u="u1", t="y1"):
    return {"kind": kind, "source": u, "target": t}


def test_joint_transfer_construction_and_repair_with_arbitrary_labels():
    b = brief()
    given = Model(
        ("stock",),
        (
            Flow(("-z1",), "level", ("u1", "z1")),
            Flow(("+y1",), "level", ("u1", "z1")),
            Flow(("-y1",), "level", ("y1",)),
        ),
    )
    obs = rows()
    for r in obs:
        r["inputs"]["drive"] = [1, 2, 1, 3]
    args = (
        b,
        DS,
        [
            requirement("exclusive_relay"),
            requirement("positive_relay"),
            requirement("limited_production"),
        ],
        {"opaque": given},
        obs,
    )
    slots, proof = search.nomination(*args, clean=False)
    assert len(slots) == 20 and len({o.model.key for o in slots.values()}) == 10
    assert proof["counts"]["joint"] >= 10
    assert all(not proof["ideas"][o.model.key]["missing"] for o in slots.values())
    assert any(o.origin == "qwen_edit" and len(o.model.z) == 2 for o in slots.values())
    changed = replace(b, text="Entirely new setting")
    assert search.nomination(changed, *args[1:], clean=False) == (slots, proof)
    assert given.flows[0].effects == ("-z1",)


def test_no_silent_coalescing_and_no_claim_of_sufficient_feedback():
    cells = [Flow((a,), "level", ("y1", "z1")) for a in ("-y1", "+z1", "+z2")]
    assert len(compose.tie(cells)) == 3
    assert len(compose.tie(cells[:2])) == 1
    assert len(compose.tie([cells[0], replace(cells[1], free=True)])) == 2
    m = Model(
        ("stock",), (Flow(("-z1",), "level", ()), Flow(("+y1",), "level", ("z1",)))
    )
    edited = compose.closure(m, DS, bounds.observe(brief(), rows(), clean=True))
    assert all(f.factors for f in edited.flows)
    assert any("-y1" in f.effects for f in edited.flows)
    assert not bounds.screen(edited, bounds.observe(brief(), rows(), clean=False))[
        "excluded"
    ]


def test_reversal_steers_toward_a_coupled_model():
    slots, info = search.nomination(
        brief(), DS, [requirement("increases_rate")], {}, rows(), clean=True
    )
    assert info["reversals"]
    assert all(o.model.coupled for o in slots.values())
    assert len(slots) == 20


def test_grouped_dual_requirements_and_renaming():
    from tests.test_feedback_paths_nominate import pair

    assignments = []
    for u, v, x, y in [("rise", "fall", "hot", "cold"), ("a", "b", "p", "q")]:
        b = pair(u, v, x, y)
        obs = [
            {
                "inputs": {u: [1, 1, 2, 3], v: [1] * 4},
                "auxiliaries": {},
                "targets": {x: [1.0, 1.1, 1.2, 1.3], y: [1.0, 1.1, 1.0, 0.99]},
                "time": [0.0, 1.0, 2.0, 3.0],
                "covariates": {},
            }
        ]
        ds = [DS[0], dict(DS[0], u="u2", y="y2")]
        claims = []
        for i, j in [(1, 2), (2, 1)]:
            claims.extend(
                [
                    requirement("increases_rate", f"u{i}", f"y{i}"),
                    requirement("negative_loop", f"y{i}", f"y{i}"),
                    requirement("decreases_rate", f"y{i}", f"y{j}"),
                    requirement("negative_relay", f"u{i}", f"y{j}"),
                ]
            )
        slots, proof = search.nomination(b, ds, claims, {}, obs, clean=True)
        assert slots and all(
            not proof["ideas"][p.model.key]["missing"] for p in slots.values()
        )
        assignments.append(slots)
    assert assignments[0] == assignments[1]


def test_gating_is_an_explicit_optional_new_form():
    f = Flow(("-y1",), "sat", ("u1",))
    idea = compose.Idea("feedback", "sample", Model(("zero",), (f,)))
    o = bounds.Observations(frozenset({"u1", "y1"}), (), {}, True)
    [changed] = search.gate_sinks(idea, o)
    assert changed.model.flows[0].factors == ("u1", "y1")
    assert idea.model.flows == (f,)
    assert not list(search.gate_sinks(idea, replace(o, nonnegative=frozenset())))
