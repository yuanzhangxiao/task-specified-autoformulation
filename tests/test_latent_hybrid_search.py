"""Audit nominations separately from numerical selection and genuine fallback."""

import pytest

from scripts.latent_hybrid import search
from scripts.latent_hybrid.graph import Link


def standard(measured=True):
    return {
        "mechanisms": [
            {"kind": "path", "source": "s", "target": "a"},
            {
                "kind": "delayed_removal",
                "source": "b",
                "stock": "a",
                "measured_rate": "t" if measured else None,
            },
        ]
    }


def nomination(driver="s", target="a", effect="raises"):
    return {
        "driver": driver,
        "target": target,
        "effect": effect,
        "basis": "required",
        "name": "memory",
        "prediction": "untrusted",
    }


def test_mapping_duplicates_and_claims():
    entries = [nomination(), nomination("b", "t"), nomination("s", "b"), nomination()]
    reply = {
        "document": "doc",
        "seed": 77,
        "mode": "guided",
        "status": "valid",
        "states": entries,
    }
    check = search.audit(reply, standard())
    assert (
        all(check["hit"])
        and check["extra_required"] == [2]
        and check["repeated_pairs"] == 1
    )
    assert search.audit({"states": [nomination("b", "a", "lowers")]}, standard(False))[
        "hit"
    ] == [False, True]
    names = {"s1": "s", "s2": "t", "s3": "a", "s4": "b"}
    nominations = search.proposals([reply, reply | {"mode": "plain"}], names, "doc")
    assert nominations[Link("s1", "s3", 1)] == [[77, 0], [77, 3]]
    with pytest.raises(ValueError):
        search.proposals([reply], names, "different")
    with pytest.raises(ValueError):
        search.proposals([reply], names | {"s1": "t"}, "doc")
    assert search.audit({"states": [nomination("b", "t", "lowers")]}, standard())[
        "pair"
    ] == [False, True]
    assert not any(
        search.audit({"states": [nomination("b", "t", "lowers")]}, standard())["hit"]
    )


def test_reserve_two_unique_feasible_pairs_and_never_multiply_by_votes():
    order = [Link(str(k), "y", 1) for k in range(10)]
    names = [search.label(k) for k in order]
    order.insert(5, Link("4", "y", -1))
    proposed = {"proposer": {k: [0, 1] for k in order[4:]}}
    panel = {"offers": [{"link": list(t)} for t in order]}
    result = search.shortlist(panel, proposed)
    assert result == {
        "algorithm": names[:4],
        "proposer_only": names[4:8],
        "proposer_hybrid": names[4:6] + names[:2],
    }
    assert search.shortlist(panel, {"proposer": {}})["proposer_hybrid"] == names[:4]
    with pytest.raises(ValueError):
        search.selection(panel, proposed, {})


def test_near_tie_requires_a_protected_checkpoint_and_a_real_nomination():
    ids = ["s", "q", "r"]

    def candidate(x, why=None, valid=True):
        return {"checks": [{"nmse": x, "executable": valid, "issues": why or []}]}

    res = {"s": candidate(1.0), "q": candidate(1.04), "r": candidate(0.8, ["new_miss"])}

    def chosen(protect=True):
        return search.choose(ids, res, {"q", "r"}, protect=protect)

    assert chosen()["id"] == "q" and chosen()["from_proposal"]
    assert chosen(False)["id"] == "r"
    res["q"] = candidate(1.06)
    assert chosen()["id"] == "s" and not chosen()["from_proposal"]
    res["s"] = candidate(1, ["miss"])
    res["q"] = candidate(0.05, ["unresolved"], False)
    assert chosen()["id"] is None and chosen(False)["id"] == "r"
    assert search.band(0.0002, 0.0003) == 1e-4
