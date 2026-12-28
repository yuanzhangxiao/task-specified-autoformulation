"""Check that the examples do not turn diagnostics into scientific wins."""

from scripts.verification_feedback.casebook import best, diff


def example(loss, grade="supported", protect=True):
    return {
        "assessment": {"grade": grade, "loss": loss, "cost": [1, 1, 1]},
        "change": {"protected": protect},
    }


def test_diagnostic_requires_protected_pass_and_records_unsolved():
    rows = {"x": example(1, protect=False), "y": {"assessment": None}}
    assert best(rows) == ("none", None)
    rows["c"] = example(0.3, "unresolved")
    assert best(rows) == ("protected_only", "c")
    rows.update(a=example(1.1), b=example(0.6))
    assert best(rows) == ("supported", "b")


def test_process_diff_tracks_exact_term_coupling_and_signs():
    def group(*flows):
        return {"model": {"hidden": ["stock"], "flows": flows}}

    f = {
        "effects": ["-x", "+y"],
        "factors": ["z", "x"],
        "free": False,
        "shape": "level",
    }
    same = f | {"effects": ["+y", "-x"], "factors": ["x", "z"]}
    out = diff(
        group(f, f), group(same, f | {"effects": ["-x"]}, f | {"effects": ["+y"]})
    )
    assert out["kept"] == 1 and len(out["removed"]) == 1 and len(out["added"]) == 2
    assert diff(group(f), {"readout": {}}) == {"changed_representation": True}
