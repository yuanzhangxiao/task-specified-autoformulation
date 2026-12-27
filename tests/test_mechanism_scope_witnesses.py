"""A missing ban and a missing physical explanation have different implications."""

import pytest

from scripts.mechanism_scope import witnesses as w


def test_parallel_paths_and_optional_vs_necessary_exclusivity():
    panel = w.cases()
    assert panel
    for premise, claim in (
        ("hidden_relay", "exclusive_relay"),
        ("negative_path", "positive_path"),
        ("inhibitory_return", "excitatory_return"),
        ("positive_loop", "negative_loop"),
    ):
        r = w.possibilities(panel, {premise}, set(), claim)
        assert r["role"] == "optional"
        for label, v in r["witness"].items():
            signs = tuple(v["values"])
            assert v["equations"] == w.system(signs)
            assert premise in w.verify(signs)
            assert (claim in w.verify(signs)) == (label == "with")
    assert (
        w.possibilities(
            panel,
            {"hidden_relay"},
            {"increases_rate", "decreases_rate"},
            "exclusive_relay",
        )["role"]
        == "required"
    )
    assert (
        w.possibilities(panel, {"exclusive_relay"}, set(), "decreases_rate")["role"]
        == "forbidden"
    )
    assert (
        w.possibilities(panel, {"exclusive_relay"}, {"hidden_relay"}, "negative_relay")[
            "role"
        ]
        == "inconsistent"
    )


def test_no_unknown_property_or_unused_coordinate():
    assert w.verify((0, 0, 1, 1)) is None
    assert w.verify((1, 1, 0, 0)) is None
    with pytest.raises(ValueError):
        w.possibilities([], set(), set(), "unsupported")
    with pytest.raises(ValueError):
        w.system((0, 0, 0, 0))
    with pytest.raises(ValueError):
        w.edges((1, 2))
    answer = w.check()
    assert sum(answer["status"].values()) == answer["properties"] * (
        answer["properties"] - 1
    )
