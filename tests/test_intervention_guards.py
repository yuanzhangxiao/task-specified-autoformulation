"""Separate a local gain assumption from a whole-trajectory intervention."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import intervention_guards as guard
from autoformalism.research.structural_span import Family
from scripts import audit_joint_response as control
from scripts import continue_guarded_response as release
from scripts.guarded_response import _engine
from tests.test_guarded_response import _case


def _example(sign=1):
    packet, spec, _ = _case(faster=False, gain=2.0)
    if sign == -1:
        # Reflect baseline and output together to reverse only the pulse effect.
        for row in packet["train"]:
            row["inputs"]["rain"] = [20 - v for v in row["inputs"]["rain"]]
            row["targets"]["flow"] = [20 - v for v in row["targets"]["flow"]]
        spec["formula"]["parameters"]["boost"] = -2.0
    contract = packet["contract"]
    contract["directions"] = [
        {
            "id": "pulse",
            "kind": "causal_response",
            "source": "lift",
            "driver": "lift",
            "target": "flow",
            "readout": "output",
            "expected_sign": sign,
            "public_requirement": "The input contributes to flow.",
            "interpretation": "Local",
            "sign_basis": f"Test a leading response of sign {sign}.",
        }
    ]
    contract["required_paths"] = [
        {"kind": "path", "requirement_id": "pulse", "source": "lift", "target": "flow"}
    ]
    e = _engine(contract, spec, packet["train"], 100, 8)
    ref = release._check(e, spec["formula"]["parameters"])
    assert not ref["reasons"] and ref["response_shape"]["status"] == "adequate"
    return e, ref


def test_bounds_only_apply_to_an_exclusive_leading_term():
    e, ref = _example()
    params = ref["fit"]["parameters"]
    limit = guard.bounds(e, ref)
    assert set(limit) == {"boost"}
    edge = limit["boost"]["minimum"]
    assert 0 < edge < params["boost"]
    p = release._Preserve(e, ref, [], 10, "directions")
    index = p.names.index("boost")
    assert p.decode(p.lo)[e.keys.index("boost")] == pytest.approx(edge)
    assert np.isposinf(p.hi[index])
    assert p.removals is None
    e.free[e.keys.index("boost")] = False
    assert guard.bounds(e, ref) == {}
    e.free[:] = True
    finding = ref["audit"]["features"]["direction_check"]["findings"][0]
    finding["witness"]["gain"] = 0.0
    with pytest.raises(ValueError, match="inconsistent"):
        guard.bounds(e, ref)
    finding["status"] = "unresolved"
    assert guard.bounds(e, ref) == {}


@pytest.mark.parametrize(
    "term,expected",
    [
        ("lift*boost", "boost"),
        ("boost*(lift-0.0)", "boost"),
        ("boost*(lift-1)", None),
        ("boost*lift+lift", None),
        ("boost*lift+boost*rain", None),
        ("abs(boost*lift)", None),
        ("-boost*lift", None),
        ("boost*(lift/3)", None),
    ],
)
def test_no_inference_from_ambiguous_or_scaled_occurrences(term, expected):
    e, _ = _example()
    spec = deepcopy(e.spec)
    spec["formula"]["equations"]["flow"] = "exp(baseRate)*(rain-flow)+" + term
    assert guard._direct(Family(spec, e.names), "lift", "flow") == expected


def test_reject_algebraic_shortcuts_and_reuse_in_initializer():
    e, _ = _example()
    spec = deepcopy(e.spec)
    graph, formula = spec["graph"], spec["formula"]
    graph["variable_types"]["alternate"] = "algebraic"
    graph["sources"]["alternate"] = ["lift"]
    graph["sources"]["flow"].append("alternate")
    formula["equations"].update(
        flow="exp(baseRate)*(rain-flow)+boost*lift+alternate", alternate="-lift"
    )
    assert guard._direct(Family(spec, e.names), "lift", "flow") is None
    graph["variable_types"]["alternate"] = "differential"
    graph["initializers"]["alternate"] = {"mode": "value", "scope": "shared_training"}
    formula["initializers"]["alternate"] = "boost"
    assert guard._direct(Family(spec, e.names), "lift", "flow") is None
    formula["initializers"]["alternate"] = "0"
    assert guard._direct(Family(spec, e.names), "lift", "flow") == "boost"


@pytest.mark.parametrize("sign", [1, -1])
def test_removal_is_a_guard_not_a_training_event_and_has_correct_tangent(sign):
    e, ref = _example(sign)
    before = deepcopy(e.train)
    plain = release._Preserve(e, ref, [], 30, "directions")
    paired = release._Preserve(e, ref, [], 30, "effects")
    assert len(paired.records) == len(plain.records) + 1
    (zero,) = paired.removals.rows
    assert (
        not any(zero.inputs["lift"]) and zero.inputs["rain"] == e.rows[1].inputs["rain"]
    )
    # Preserve phase and trajectory weights exactly. Only extra constraints vary.
    z = np.array([0.1, -sign * 0.22])
    a, f, mat = paired.evaluate(z, True)
    b, g, base = plain.evaluate(z, True)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(f, g)
    np.testing.assert_array_equal(mat[0], base[0])
    index = 1 + len(e.rows) + len(paired.records) * len(e.names)
    assert mat[index, 0] < 0
    assert sign * paired.decode(z)[1] > 0
    for j, step in enumerate(np.eye(2) * 1e-6):
        positive, negative = (
            paired.evaluate(point)[2][index, 0] for point in (z + step, z - step)
        )
        assert (positive - negative) / 2e-6 == pytest.approx(
            mat[index, 1 + j], abs=1e-8
        )
    assert e.train == before


def test_negative_response_holds_a_negative_upper_bound_and_the_trough():
    e, ref = _example(-1)
    p = release._Preserve(e, ref, [], 30, "effects")
    edge = p.bounds["boost"]["minimum"]
    assert p.bounds["boost"]["sign"] == -1 and edge > 0
    assert p.decode(p.hi)[e.keys.index("boost")] == pytest.approx(-edge)
    assert np.isneginf(p.lo[p.names.index("boost")])
    changed = deepcopy(ref)
    effect = changed["audit"]["features"]["remove_lift"]["train_1"]
    assert effect["minimum_delta"] < 0 and effect["peak_delta"] == 0
    effect["minimum_delta"] *= guard.KEEP
    assert not guard.losses(e, ref, changed)
    # A much larger positive rebound cannot rescue an inadequate drop.
    effect["peak_delta"] = 100
    for drop in (effect["minimum_delta"] * 0.99, 0.0, None, -np.inf):
        effect["minimum_delta"] = drop
        assert guard.losses(e, ref, changed) == ["removal/lift/flow/train_1"]
    with pytest.raises(ValueError, match="Unverified"):
        guard.Removals(e, changed)
    flipped = release._check(e, ref["fit"]["parameters"] | {"boost": 2.0})
    assert "unverified negative intervention effect" in flipped["reasons"]


def test_orientation_only_uses_isolated_and_reviewed_local_outputs():
    e, _ = _example(-1)
    rule = e.contract["directions"][0]
    formula = {
        "equations": {"flow": "a*other+b*lift"},
        "initializers": {},
        "parameters": {"a": 1, "b": 2},
    }

    def orient(rule):
        return control.coordinates(formula, "other", "flow", [rule])["orientation"]

    assert orient(rule) == {"b": -1}
    assert not orient(rule | {"kind": "delayed_action"})
    assert not orient(rule | {"readout": "balance_rate"})
    for change in ({"sign_basis": ""}, {"source": "other"}, {"expected_sign": True}):
        with pytest.raises(ValueError, match="local direction"):
            orient(rule | change)
    formula["equations"]["flow"] += "+lift"
    with pytest.raises(ValueError, match="Ambiguous"):
        orient(rule)


def test_signed_evidence_must_match_one_declared_direction():
    e, ref = _example()
    findings = ref["audit"]["features"]["direction_check"]["findings"]
    original = findings[0].copy()
    for change in ({"expected_sign": -1}, {"expected_sign": True}, {"target": "x"}):
        findings[0] = original | change
        with pytest.raises(ValueError, match="Unverified"):
            guard.Removals(e, ref)
    findings[0] = original
    e.contract["directions"][0]["sign_basis"] = findings[0]["sign_basis"] = " "
    with pytest.raises(ValueError, match="Unverified"):
        guard.bounds(e, ref)
    findings.clear()
    with pytest.raises(ValueError, match="Ambiguous"):
        guard.bounds(e, ref)


def test_independent_gate_checks_every_removal():
    e, ref = _example()
    assert not guard.losses(e, ref, ref)
    other = deepcopy(ref)
    saved = other["audit"]["features"]["remove_lift"]["train_1"]
    saved["peak_delta"] *= guard.KEEP
    assert not guard.losses(e, ref, other)
    saved["peak_delta"] *= 0.999
    assert guard.losses(e, ref, other) == ["removal/lift/flow/train_1"]
    saved["counterfactual_domain_passed"] = False
    with pytest.raises(ValueError, match="Unverified"):
        guard.Removals(e, other)
    del other["audit"]["features"]["remove_lift"]
    assert guard.losses(e, ref, other) == ["removal/lift/flow/train_1"]
    e.contract["directions"] *= 2
    with pytest.raises(ValueError, match="Ambiguous"):
        guard.Removals(e, ref)


@pytest.mark.parametrize("sign", [1, -1])
def test_two_starts_need_terminal_replay_and_budget(sign):
    e, ref = _example(sign)
    rows = []
    for i, x in enumerate(e.starts):
        start = dict(zip(e.keys, x.tolist(), strict=True))
        item = release._attempt(e, ref, [], 100, start, "effects")
        assert item["counterfactuals_per_call"] == 1
        assert 0 < item["shot"]["calls"] <= 100
        assert not item["violations"] and item["terminal_matches"]
        rows.append(item | {"start": i, "initial": start})
    assert release._summarize(rows)["agreement"]
    short = release._attempt(e, ref, [], 1, start, "effects")
    assert short["shot"]["stop"] == "budget"
    assert not short["terminal_matches"]
    assert not release._summarize([rows[0], rows[1] | short])["agreement"]
    with pytest.raises(ValueError, match="Unknown"):
        release._Preserve(e, ref, [], 1, "anything")


def test_parent_caps_cannot_compound_and_are_checked_on_independent_replay():
    e, ref = _example()
    old = deepcopy(ref)
    # Simulate two consecutive changes of the same event, each under 10%.
    for r, event_loss in ((old, 0.01), (ref, 0.0108)):
        for name, event in r["events"].items():
            event["flow"] = event_loss if name == "train_1" else 0.02
        r["nmse"] = r["per_target"]["flow"] = 0.02
    search = release._Preserve(e, ref, [], 30, "effects", old)
    before = release._Preserve(e, old, [], 30, "effects")
    assert search.caps[1] == before.caps[1]
    assert search.budgets[1] == before.budgets[1]
    trial = deepcopy(ref)
    trial["events"]["train_1"]["flow"] *= 1.08
    assert not release._losses(ref, trial)
    assert "train_1/flow" in release.fit_protection.violations(old, trial)
    assert search.caps[1] < trial["events"]["train_1"]["flow"]


def test_parent_binding_requires_original_choice_and_passing_arm(tmp_path, monkeypatch):
    source = tmp_path / "report/diagnostics/panel.json"
    joint = tmp_path / "joint"
    entry = {"id": "p00", "recovery": "declined"}
    task = "synthetic"
    decision = release.sealed_write(
        joint / task / "full/decision.json", {"branches": [{"parent": entry}]}
    )
    arm = {
        "name": "both",
        "passed": True,
        "spec": {"case": "revised"},
        "best": 0,
        "starts": [{"shot": {"parameters": {"x": 1.0}}}],
    }
    choice = release.sealed_write(
        source.parent.parent / task / "full/choice.json",
        {"joint": decision["artifact_sha256"], "trials": {"p00": {"arms": [arm]}}},
    )
    record = {
        "task": task,
        "origin": choice["artifact_sha256"],
        "spec": arm["spec"],
        "fit": {"parameters": {"x": 1.0}},
        "contract": {},
    }
    first = {"fit": {"identity": "original"}}
    spec = {"case": "original"}
    monkeypatch.setattr(
        release.audit_joint_domain,
        "load_parent",
        lambda *args: ({}, [], spec, first, {"fit": {"identity": "declined"}}),
    )
    key = "p00-both"
    assert release._parents(joint, source, {key: record}) == {key: (spec, first["fit"])}
    for change in [
        {"task": "../other"},
        {"origin": "other"},
        {"spec": spec},
        {"fit": {"parameters": {"x": 0}}},
        {"contract": {"other": 1}},
    ]:
        with pytest.raises(ValueError):
            release._parents(joint, source, {key: record | change})
    with pytest.raises(ValueError, match="one passing"):
        release._parents(joint, source, {"p00-alternate": record})


def test_seeded_run_refuses_to_reuse_another_protection(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from tests.test_continue_guarded_response import _row

    panel = tmp_path / "original/panel.json"
    root = tmp_path / "run"
    release.sealed_write(panel, {"candidates": {"case": {"fit": {"rk4_substeps": 4}}}})
    monkeypatch.setattr(release, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(release.training, "_identity", lambda: {"test": 1})

    def one(job, *, protection, parents):
        assert protection == "effects" and parents is None
        return _row(job[3])

    monkeypatch.setattr(release, "_one", one)
    ans = release.run(panel, root, 1, protection="effects")
    assert ans["results"]["case"]["status"] == "protected_agreement"
    assert ans == release.run(panel, root, 1, protection="effects")
    with pytest.raises(ValueError, match="frozen artifact differs"):
        release.run(panel, root, 1, protection="directions")
