"""Verify pathway commitments before and after fitting the effective equations."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import freeze_candidates as equations
from autoformalism.research import pathway_freeze_candidates as pathway
from autoformalism.research import public_signal_equations as scalar


def synthetic():
    rows = []
    for i in range(4):
        t = np.linspace(0, 2, 21)
        u = np.sin((i + 1) * t)
        v = (i + 1) * np.cos(t)
        rows.append(
            {
                "id": f"train_{i:03}",
                "time": t,
                "supplied": {"inlet": u, "forcing": v},
                "targets": {"mix": np.exp(-t) + 0.4 * v, "outlet": (i + 1) * t**2},
            }
        )
    contract = {
        "targets": ["mix", "outlet"],
        "external_inputs": ["inlet", "forcing"],
        "auxiliaries": [],
        "units": {"inlet": "u", "forcing": "v", "mix": "a", "outlet": "b"},
        "requirements": [
            {"id": "first", "text": "Inlet must affect mixture"},
            {"id": "second", "text": "Delayed mixture action must affect outlet"},
        ],
        "required_paths": [
            {
                "requirement_id": "first",
                "source": "inlet",
                "target": "mix",
                "kind": "path",
            },
            {
                "requirement_id": "second",
                "source": "mix",
                "target": "outlet",
                "kind": "delayed_path",
            },
        ],
    }
    return rows, contract


def test_rank_only_feasible_supports_and_recheck_effective_equations_after_fit():
    rows, contract = synthetic()
    pool = pathway.nominate(rows, contract, max_terms=2, finalists=2)
    assert len({c["id"] for c in pool}) == 2
    assert pool == pathway.nominate(rows, contract, max_terms=2, finalists=2)
    # Both scientifically distinct pathway wirings enter the bounded shortlist.
    assert {tuple(c["pathway_routes"][0]["path"]) for c in pool} == {
        ("inlet", "mix"),
        ("inlet", "outlet", "mix"),
    }
    for c in pool:
        assert c["pathway_routes"][1]["path"] == ["mix", "z", "outlet"]
        assert pathway.audit_routes(contract, c)["valid"]
        fitted = equations.fit_candidate(c, rows, max_nfev=1)
        assert pathway.audit_routes(contract, fitted)["valid"]
        assert set(
            equations.forecast(
                fitted, rows[0]["time"], {"mix": 1, "outlet": 0}, rows[0]["supplied"]
            )
        ) == {"mix", "outlet"}
        for term in fitted["terms"]["outlet"]:
            if "z" in term["channels"]:
                term["coefficient"] = 0
        failure = pathway.audit_routes(contract, fitted)
        assert not failure["valid"]
        assert "second: missing reserved edge z -> outlet" in failure["violations"]


def test_derivative_of_input_cannot_satisfy_reserved_rate_source():
    rng = np.random.default_rng(21)
    design = rng.normal(size=(25, 3))
    terms = [
        scalar.Term("level", ("a",)),
        scalar.Term("level", ("b",)),
        scalar.Term("increment", ("a",)),
    ]
    unrestricted, _ = scalar._shortlist(design, design[:, 2], terms, 1, 1)
    assert unrestricted[0]["terms"] == [terms[2]]
    restricted, _ = scalar._shortlist(
        design, design[:, 2], terms, 1, 1, required_sources={"a"}
    )
    assert restricted[0]["terms"] == [terms[0]]


def test_unresolvable_route_never_falls_back_to_unconstrained_equations():
    rows, contract = synthetic()
    for event in rows:
        event["supplied"]["inlet"] = np.zeros_like(event["time"])
    assert pathway.nominate(rows, contract, max_terms=1) == []
    unconstrained = deepcopy(contract)
    unconstrained["required_paths"] = []
    ordinary = equations.nominate(rows, contract["units"], max_terms=1)
    assert pathway.nominate(rows, unconstrained, max_terms=1) == ordinary
    assert pathway.audit_routes(unconstrained, ordinary[0])[
        "unbound_requirement_ids"
    ] == ["first", "second"]
    with pytest.raises(ValueError, match="inventories"):
        pathway.nominate(rows, contract | {"targets": ["unknown"]})
    with pytest.raises(ValueError, match="training"):
        pathway.nominate([rows[0] | {"id": "val_0"}], contract)


def test_zero_dynamic_edge_cannot_be_certified_by_remaining_instantaneous_shift():
    rows, contract = synthetic()
    pool = pathway.nominate(rows, contract, max_terms=2, finalists=2)
    direct = next(c for c in pool if c["pathway_routes"][0]["path"] == ["inlet", "mix"])
    for term in direct["terms"]["mix"]:
        if "inlet" in term["channels"]:
            term["coefficient"] = 0.0
    direct["terms"]["mix"].append(
        {"kind": "increment", "channels": ["inlet"], "coefficient": 1.0}
    )
    assert "inlet" in equations.describe(direct)["rhs_sources"]["mix"]
    assert not pathway.audit_routes(contract, direct)["valid"]


def test_plural_public_drivers_each_require_their_own_route():
    rows, contract = synthetic()
    rule = contract["required_paths"][0]
    contract["required_paths"] = [rule, rule | {"source": "forcing"}]
    pool = pathway.nominate(rows, contract, max_terms=2, finalists=1)
    assert pool and pathway.audit_routes(contract, pool[0])["valid"]
    partial = pool[0] | {"pathway_routes": pool[0]["pathway_routes"][:1]}
    assert not pathway.audit_routes(contract, partial)["valid"]
