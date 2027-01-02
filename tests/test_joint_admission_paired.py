"""Post-scoring checks on invented data. No constructor access to these answers."""

import pytest

from scripts.graph_completion import effects
from scripts.information_revision import comparison as c
from scripts.joint_admission import paired, policy, shape_audit


def example(k):
    values = {"v": [[0.0, float(i), 3.0] for i in range(4)]}
    rows = [{"targets": {"v": x}} for x in values["v"]]
    responses = {
        str(i): {
            "forecast": {
                "curve": {
                    "time": [0.0, 1.0, 2.0],
                    "targets": {"v": [0.0, float(i) * k, 3.0]},
                    "fallback": False,
                },
                "served": "model",
            }
        }
        for i in range(4)
    }
    metrics, peaks = shape_audit.measurements(rows, values, responses)
    metrics["decomposition"] = effects.decompose(
        responses, values, c.variances(rows), metrics
    )["decomposition"]
    metrics["peaks"] = effects.shape(
        responses, values, effects.radii(rows, c.variances(rows))
    )
    for item in metrics["events"].values():
        item.update(
            {"curve": "a" if k > 0 else "b", "route": "primary", "supported": True}
        )
    return metrics, peaks


def test_keep_repetitions_and_missing_responses():
    good, visible = example(1.0)
    bad, silent = example(0.0)
    cases = {
        s: {
            f"{arm}.{r}": good if arm == "joint" or r == 1 or s == "q" else bad
            for r in (0, 1)
            for arm in policy.ARMS
        }
        for s in ("p", "q")
    }
    f = {"p": "i", "q": "j"}
    result = paired.aggregate({"one": cases, "two": cases}, f)
    assert result["arm"]["guarded"]["nmse"] == pytest.approx(bad["nmse"] / 4)
    assert result["arm"]["joint"]["n_events"] == 32
    diff = result["comparisons"]["joint-guarded"]
    assert diff["fits"]["win"] == 1 and diff["nmse"]["win"] == 1
    assert diff["nmse"]["omit_system"]["p"] == 0.0
    assert diff["nmse"]["omit_system"]["q"] < 0.0
    table = [
        {"batch": "x", "job": "k", "arm": a, **z}
        for a in policy.ARMS
        for z in (visible if a == "joint" else silent)
    ]
    shapes = paired.shape_changes(table)["contrasts"]
    assert shapes["arm"]["joint"]["visible"] == 4
    assert shapes["arm"]["guarded"]["visible"] == 0
    assert shapes["comparisons"]["joint-guarded"]["absolute_steps"] is None
    assert shapes["comparisons"]["joint-guarded"]["label"] == {"absent->same": 4}
    with pytest.raises(ValueError, match="Unpaired"):
        paired.shape_changes(table[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        paired.shape_changes([*table, table[0]])
    cases["q"].pop("levels.1")
    with pytest.raises(ValueError, match="Incomplete"):
        paired.aggregate({"one": cases}, f)
