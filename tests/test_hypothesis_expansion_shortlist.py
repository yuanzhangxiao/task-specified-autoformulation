"""Library reuse across roles without score-based nominations."""

import pytest

from scripts.hypothesis_expansion import balance_models, certificate, shortlist

A = {"onset": "flat_tangent", "doubling": "less_than_twice", "after": "declining"}
B = certificate.prediction(certificate.compile_family(certificate.original()["single"]))


def test_mapping_uses_early_formulas_but_does_not_add_unpaid_alternatives():
    lib = {}
    offer = balance_models.check(
        A,
        {
            "status": "proposed",
            "row": {"drive": "v", "loss": "v**3", "readout": "v**2"},
        },
        lib,
    )
    loss = {"library": lib, "offers": [{"slot": 0, "checks": {"plain": offer}}]}
    db = {
        "roles": {"s": {"qwen": []}},
        "slots": [{"claim": A}],
        "mapping": {"fiber": "x"},
    }
    row = {
        "prior": False,
        "role": "x",
        "seed": 1,
        "mode": "primary",
        "arm": "independent",
        "pair": {"B": A},
    }
    which = shortlist.assign(
        db, loss, [row, row | {"prior": True}, row | {"pair": {"A": B, "B": B}}]
    )
    assert len(which["library"]) == 2
    q, det, t, v = which["groups"]["x"]
    assert q["slots"] == [None, offer["id"]]
    assert "balance_" in det["slots"][1] and det["slots"][1] != q["slots"][1]
    assert t["slots"] == v["slots"] == ["single", "single"]
    with pytest.raises(ValueError, match="Uncertified"):
        shortlist.assign(
            db | {"slots": [{"claim": A | {"doubling": "twice"}}]}, loss, [row]
        )


def test_first_fallback_and_incumbent_comparisons_are_distinct():
    def scores(value, warning=False):
        return {"nmse": value, "warnings": ["violation"] if warning else []}

    metrics = {k: scores(100.0) for k in certificate.original()}
    metrics.update(
        single=scores(1.0),
        a=scores(0.1, True),
        b=scores(1 - 1e-13),
        c=scores(0.2),
        d=scores(1.3),
    )
    rows = [
        {"source": "qwen", "arm": "two", "slots": v}
        for v in ([None, "d"], ["a", "b"], ["d", "c"], ["b", "c"], [None, None])
    ]
    choices = shortlist.select(rows, metrics, "single")
    assert [v["first"] for v in choices] == [None, None, "d", "b", None]
    assert [v["either"] for v in choices] == ["d", "b", "c", "c", None]
    assert [v["plus_one"] for v in choices] == ["single"] * 5
    assert [v["plus_two"] for v in choices] == ["single", "single", "c", "c", "single"]
    val = metrics | {"c": scores(2.0)}
    result = shortlist.summarize(
        {"g": {"extra": False, "choices": choices, "train": metrics, "val": val}}
    )
    entry = result["frozen"]["qwen"]["two"]
    assert (entry["n"], entry["first"], entry["either"]) == (5, 2, 4)
    assert entry["second"]["graphs"] == ["g"]
    assert entry["incumbent"]["val"]["counts"] == {"tie": 3, "higher": 2}
    assert entry["slots"]["train"]["counts"] == {"lower": 2}
    with pytest.raises(ValueError, match="Baseline"):
        shortlist.select(rows, metrics, "d")
