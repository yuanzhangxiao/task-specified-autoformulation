"""Four-family calibration, checked against the exact finite population."""

import pytest

from scripts.check_multifamily_guarantee import MARGINS, choose, finite_population, run


def test_choice_observes_only_requested_scores_and_exhausts_on_no_match():
    assert choose([0.1, 0.0, 0.01, 0.0], "stop_on_match") == (1, 2)
    assert choose([0.1, 0.0, 0.01, 0.0], "fit_all") == (1, 4)
    assert choose([0.2, 0.3, 0.1, 0.4], "stop_on_match") == (2, 4)
    assert choose([0.2, 0.3, 0.1, 0.4], "first_fit") == (0, 1)
    with pytest.raises(ValueError, match="incomplete"):
        choose([0.0], "fit_all")


def test_population_includes_out_of_menu_truth_and_all_four_fit_decisions():
    population = finite_population()
    assert len(population) == 15
    assert {r["outcomes"]["stop_on_match"]["fits"] for r in population} == {1, 2, 3, 4}
    for row in population:
        stop = row["outcomes"]["stop_on_match"]
        assert stop["power"] == row["outcomes"]["fit_all"]["power"]
        if row["truth"] == 1.75:
            assert stop["fits"] == 4
            assert stop["nmse"] > 0


def test_calibration_bounds_both_population_errors_and_costs():
    result = run()
    assert result["selected"] == "stop_on_match"
    for metric, comparisons in result["comparisons"].items():
        for row in comparisons.values():
            assert row["upper_excess"] >= row["exact_excess"]
            assert row["lower_fits_saved"] <= row["exact_savings"]
        assert comparisons["first_fit"]["exact_excess"] > MARGINS[metric]
        assert comparisons["stop_on_match"]["upper_excess"] <= MARGINS[metric]
        assert comparisons["stop_on_match"]["exact_savings"] == pytest.approx(1.2)
    assert run(1)["selected"] == "fit_all"
    with pytest.raises(ValueError, match="positive"):
        run(0)
