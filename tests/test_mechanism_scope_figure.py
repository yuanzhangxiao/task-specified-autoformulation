"""Plot selection is after scoring and independent of the name of a system."""

from scripts.mechanism_scope import figure


def system(name, kind, role, gain):
    info = {
        "scope": {
            "clauses": [
                {
                    "kind": kind,
                    "role": role,
                    "source": "u1",
                    "target": "y1",
                    "citation": "L2",
                }
            ]
        },
        "delta": {"origins": [["L2", "u1", "y1", kind]]},
    }
    return {
        "system": name,
        "targets": ["x"],
        "analysis": {"paired": info, "direct": info},
        "table": {figure.REF: {"validation": gain}, figure.PLUS: {"validation": 0}},
    }


def test_example_selection_uses_a_common_property():
    a = system("x", "adaptation", "required", 1)
    b = system("z", "adaptation", "optional", 0)
    c = system("v", "accumulation", "required", 100)
    assert figure.examples([a, c]) is None
    key, rows = figure.examples([a, c, b])
    assert key == "adaptation" and [x[0]["system"] for x in rows] == ["x", "z"]
    a["analysis"]["paired"]["delta"]["origins"].append(["L4", "u1", "y1", key])
    assert figure.examples([a, b]) is None
