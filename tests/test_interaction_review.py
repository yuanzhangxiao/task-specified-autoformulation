"""Cross-check the optional reassignment diagnostic by direct enumeration."""

import csv
from itertools import permutations

import numpy as np
import pytest

from scripts.curve_families import positive
from scripts.interaction_evidence import curves, pages, report, specificity


def test_exact_finite_permutation_mean_and_sd():
    z = np.random.default_rng(22).normal(size=(5, 5))
    costs = [z[np.arange(5), p].mean() for p in permutations(range(5))]
    r = specificity.assignment(z)
    assert r["random_mean"] == pytest.approx(np.mean(costs))
    assert r["random_sd"] == pytest.approx(np.std(costs))
    assert r["delta"] == pytest.approx(1.25 * (costs[0] - np.mean(costs)))
    with pytest.raises(ValueError):
        specificity.assignment(z[:-1])


def test_untrusted_message_is_text_only():
    assert "<script>" not in pages.names(["<script>alert()</script>"])
    assert "<style>" not in pages.code({"first": "</pre><style>"})
    assert "good" in pages.signed(-0.002)
    assert "bad" in pages.signed(0.002)
    assert "neutral" in pages.signed(1e-12)
    with pytest.raises(ValueError):
        pages.table(["a", "b"], [["a"]])


def test_report_assignment_export_and_header(tmp_path):
    values = np.arange(4, dtype=float).reshape(2, 2)
    data = {
        "rows": {
            f"{arm}_{kind}": specificity.assignment(values)
            for arm in ("catalog", "surface", "difference")
            for kind in ("combined", "proposed")
        }
    }
    assert report.reassignment_report(data).count("<tr>") == 7
    path = tmp_path / "rows.csv"
    facts = {"cases": [{"truth": "x"}, {"truth": "y"}]}
    report.write_assignments(path, facts, data)
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 24
    assert sum(v["same"] == "True" for v in rows) == 12
    with pytest.raises(ValueError):
        report.write_assignments(path, {"cases": facts["cases"][:1]}, data)


def test_figure_replays_first_observation_only(tmp_path):
    spec = positive.make("linear")["case"]["spec"]
    events, _ = positive.simulate("product", 40, 2)

    def replay():
        return curves.replay(spec, events, 1, positive.score(spec, events, 1))

    original = replay()
    events[0]["targets"]["y"][1:] = [10] * (len(original) - 1)
    np.testing.assert_array_equal(replay(), original)
    with pytest.raises(ValueError, match="masked replay"):
        curves.replay(spec, events, 1, 0.01)
    path = tmp_path / "forecasts.csv"
    traces = {"time": events[0]["time"], "observed": events[0]["targets"]["y"]}
    traces.update(dict.fromkeys(curves.CHOICES, original))
    curves.write(path, [{"law": "linear", "seed": 1, "traces": traces}])
    assert len(path.read_text().splitlines()) == len(original) + 1


def test_equal_scores_do_not_imply_equal_predictions():
    def fit(x):
        event = {
            "time": [0, 1, 2],
            "trajectory_id": "event",
            "observed": {"out": [0, 1, 1]},
            "predicted": {"out": [0, x, x]},
        }
        return {"curves": [event], "selected": x, "scores": {"nmse": 1}}

    result = curves.pair(fit(0), fit(2), "out", 1)
    assert not result["identical"] and result["rms"] == 2
    assert result["relative"] == 2
    wrong = fit(2)
    wrong["curves"][0]["time"][-1] = 5
    with pytest.raises(ValueError, match="Different observations"):
        curves.pair(fit(0), wrong, "out", 1)
    with pytest.raises(ValueError, match="NMSE"):
        curves.pair(fit(0), fit(8), "out", 1)
