"""Keep the same reference on both sides. Separate post hoc summaries from fits."""

import pytest

from scripts.competing_hypotheses import paired, public, stress
from scripts.competing_hypotheses.grammar import compile_program
from scripts.competing_hypotheses.numerics import split
from tests.test_rivals_grammar import examples
from tests.test_rivals_routes import data


def test_compare_two_arm_results_with_only_one_reference(tmp_path):
    t = next(examples())
    p = compile_program(t)
    rows = data(t)
    result = public.task_result(tmp_path, "development", 2, t, rows)
    designs = [stress.study(p, split(t, rows, i), 2, i, 8) for i in range(2)]
    cfg = {"method": "public", "smoke": True}
    x = {
        "config": {**cfg, "name": "automatic_rivals_public_v1"},
        "tasks": {"a": result},
    }
    y = {
        "config": {**cfg, "name": "automatic_rivals_fixed_reference_v1"},
        "designs": {"a": designs},
    }
    answer = paired.paired(x, y)
    assert answer["totals"]["whole"]["count"] == 1
    c = answer["tasks"]["a"]["entire"]
    ref = result["scores"]["deletion"]["entire"]["rival"]["compliant"]
    assert c["mean"]["reference"] == pytest.approx(ref)
    assert c["mean"]["expanded"] == pytest.approx(
        result["scores"]["expanded"]["entire"]["rival"]["rival"]
    )
    tag = designs[0]["reference"]
    designs[0]["forecasts"][tag]["coefficients"]["extra"] = 1
    with pytest.raises(ValueError, match="law"):
        paired.paired(x, y)
    y["config"]["smoke"] = False
    with pytest.raises(ValueError, match="Incompatible"):
        paired.paired(x, y)


def test_preference_has_scale_aware_ties():
    assert paired.preference(1, 1.000000000001) == "tie"
    assert paired.preference(1e7, 1e7 + 0.00001) == "tie"
    assert paired.preference(0.15, 0.2) == "reference"
    with pytest.raises(ValueError):
        paired.preference(float("nan"), 0.5)
