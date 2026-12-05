"""Public fitting certificates determine the rate neighborhood and fit exclusions."""

from copy import deepcopy
from math import inf, nextafter

import pytest

from autoformalism.research.witness_rate_refinement import nominate_grid, skip_fit


def _source():
    pairs = [[-2.0, 1.0], [-0.1, 1.0], [-8.0, 0.25], [-2.0, 9.0]]
    return [
        {
            "term_index": j,
            "term": [s, s],
            "rate_index": i,
            "rates": p,
            "result": (
                {"status": "certified_upper", "upper_fraction": (j + 1) * 0.1}
                if i == 0
                else {"status": "unresolved"}
            ),
        }
        for j, s in enumerate(("u", "v"))
        for i, p in enumerate(pairs)
    ]


def test_fitting_nomination_preserves_exact_anchor_and_respects_local_budget():
    rows = _source()
    grid = nominate_grid(rows)
    assert grid == nominate_grid(rows[::-1])
    assert grid["term"] == ["v", "v"] and grid["anchor_rates"] == [-2.0, 1.0]
    assert len(grid["pairs"]) == 70 == len({tuple(p) for p in grid["pairs"]})
    i = grid["pairs"].index(grid["anchor_rates"])
    assert grid["old_pair_indices"] == {str(i): 0}
    assert grid["feedback_values"] == pytest.approx(
        sorted(-2 * 2 ** (i / 4) for i in (-4, -2, -1, 0, 1, 2, 4))
    )
    for d in (9**0.25, 9**0.5, 9**0.75):
        assert min(abs(x - d) for x in grid["decay_values"]) < 1e-12
    assert len(nominate_grid([rows[-4]])["pairs"]) == 1
    # Equal upper bounds retain a deterministic, data-independent tie break.
    rows[0]["result"]["upper_fraction"] = 0.2
    assert nominate_grid(rows)["term_index"] == 0


def test_zero_feedback_and_absent_positive_ceiling():
    rows = _source()[:3]
    rows[0]["rates"] = [0, 1.0]
    rows[1]["rates"] = [2, 1.0]
    result = nominate_grid(rows)
    assert result["feedback_values"] == [-8.0, -4.0, -2.0, 0.0, 0.5, 1.0, 2.0]
    assert result["bridge_to_decay"] is None
    rows[0]["result"]["upper_fraction"] = -0.25
    assert nominate_grid(rows) is None and nominate_grid([]) is None


def test_malformed_provenance_and_unknown_proofs():
    rows = _source()
    wrong = deepcopy(rows)
    wrong[4]["rates"] = [-2.0, 3.0]
    with pytest.raises(ValueError, match="identity"):
        nominate_grid(wrong)
    with pytest.raises(ValueError, match="distinct"):
        nominate_grid([*rows, rows[0]])
    with pytest.raises(ValueError, match="finite"):
        nominate_grid([rows[0] | {"rates": [0, inf]}])
    with pytest.raises(ValueError, match="finite"):
        nominate_grid(
            [rows[0] | {"result": {"status": "certified_upper", "upper_fraction": inf}}]
        )


def test_certificate_gate_is_strict_and_respects_unsigned_controls():
    def proof(bound):
        return {"status": "certified_upper", "upper_fraction": bound}

    assert skip_fit(proof(0.125), 0.125) is None
    assert skip_fit(proof(0.125), nextafter(0.125, inf)) == "certified_upper"
    assert skip_fit(proof(-0.1), 0.0) is None
    assert skip_fit(proof(-0.1), 0.125) == "certified_upper"
    assert skip_fit({"status": "certified_infeasible"}, 0.0) == "certified_infeasible"
    assert skip_fit({"status": "unresolved"}, 1.0) is None
    with pytest.raises(ValueError, match="Unknown"):
        skip_fit({"status": "numerically_infeasible"}, 0.5)
    with pytest.raises(ValueError, match="finite"):
        skip_fit(proof(0.5), float("nan"))
