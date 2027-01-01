"""Decision-level probes with interchangeable public roles and synthetic clocks."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from scripts.independent_verifier.training import Training
from scripts.information_revision.evidence import Evidence, Uncertainty
from tests.test_protected_functions_routes import matched_problem


def pair(first, second, targets, *, starts=(0.0, 0.0), noise=False):
    b = matched_problem()[0].data.brief
    entries = []
    for i, (schedule, output) in enumerate(zip([first, second], targets, strict=True)):
        entries.append(
            {
                "trajectory_id": f"train_{1 - i}",
                "time": list(range(len(output) + 1)),
                "inputs": {"drive": schedule[0]},
                "auxiliaries": {"load": schedule[1]},
                "covariates": {},
                "targets": {"position": [starts[i], *output]},
            }
        )
    return Training.prepare(b, entries, noisy=noise)


A = ([0.0] * 4, [1.0] * 4)
B = ([0.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 2.0])
TARGETS = [[1.0, 2.0, 3.0], [1.0, 2.5, 6.0]]


def test_prefix_has_to_include_both_endpoints_and_all_earlier_ramps():
    audit = Evidence(pair(A, B, TARGETS))
    (w,) = audit.pairs
    assert (w.first, w.stop, w.sources) == (2, 3, ("u1",))
    assert audit.disclose({("u1", "y1")})["floor"] == 0.0
    assert audit.disclose({("u2", "y1")})["floor"] > 0
    assert audit.lost({("u1", "y1")}, {("u2", "y1")}) == [("y1", 0, 1)]
    # Neither identical current values nor unequal starts force a common state.
    assert not Evidence(pair(A, B, TARGETS, starts=(0.1, 0))).pairs
    assert Evidence(pair(A, A, TARGETS)).impossible


def test_tied_group_and_hidden_carrier_do_not_require_every_signal():
    tied = (B[0], B[0])
    other = (A[0], A[0])
    a = Evidence(pair(other, tied, TARGETS))
    assert a.groups == {"y1": [("u1", "u2")]}
    for name in ("u1", "u2"):
        route = {(name, "z2"), ("z2", "z1"), ("z1", "y1"), ("y1", "z1")}
        assert not a.missing(route)
    assert a.missing({("u2", "z2")})
    with pytest.raises(ValueError, match="preparation"):
        Evidence(replace(a.t, measured=np.zeros_like(a.t.measured)))


def test_contradiction_activation_recheck_and_no_action_are_distinct():
    problem, _, p = matched_problem()
    h = Evidence(problem.data)
    assert h.bound(p)["decision"] == "review_structure"
    changed = deepcopy(p)
    changed["model"]["flows"] = [
        *p["model"]["flows"],
        {"effects": ["+y1"], "factors": ["u2"]},
    ]
    assert h.bound(changed)["decision"] == "review_activation"
    changed["result"]["edges"].append({"source": "u2", "target": "y1", "active": True})
    assert h.bound(changed)["decision"] == "no_information_edit"
    changed["result"]["issues"].append("mesh discrepancy")
    assert h.bound(changed)["decision"] == "numerical_recheck"
    with pytest.raises(ValueError, match="scalar dependency"):
        h.bound(p | {"addition": {"target": "y1", "axes": [{"name": "u2"}]}})


def test_same_full_history_incompatible_means_and_unknown_noise():
    p = pair(A, A, TARGETS, noise=True)
    with pytest.raises(ValueError, match="noise"):
        Evidence(p)
    assert not Evidence(p, Uncertainty("bounded", {"y1": 1.5})).impossible
    assert Evidence(p, Uncertainty("bounded", {"y1": 1.49})).impossible
    assert not Evidence(p, Uncertainty("gaussian", {"y1": 1.0})).impossible
    assert Evidence(p, Uncertainty("gaussian", {"y1": 0.1})).impossible
    with pytest.raises(ValueError):
        Evidence(p, Uncertainty("gaussian", {"y1": -1.0}))
    with pytest.raises(ValueError):
        Evidence(p, Uncertainty("gaussian", {"y1": 0.0}, 2))


def test_rare_local_contradiction_and_gaussian_serial_dependence():
    n = 160
    t = pair(
        ([0] * n, [0] * n),
        ([0] * n, [0] * (n - 1) + [1]),
        [list(range(1, n)), [*range(1, n - 1), n + 2]],
    )
    h = Evidence(t)
    assert h.pairs and 0 < h.disclose(set())["floor"] < 0.001
    assert not h.disclose(set())["over_old_mean"]
    # One predeclared simultaneous box works even with identical serial noise.
    z = Uncertainty("gaussian", {"y1": 1.0}).radii(t)["y1"]
    rng = np.random.default_rng(1981)
    iid = rng.normal(size=(3000, int(t.measured.sum())))
    for sample in (iid, np.repeat(iid[:, :1], 4, axis=1)):
        assert (np.max(abs(sample), axis=1) > z).mean() < 0.07
