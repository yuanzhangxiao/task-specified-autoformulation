"""Cross-check the optional reassignment diagnostic by direct enumeration."""

import csv
from itertools import permutations

import numpy as np
import pytest

from scripts.curve_families import positive
from scripts.interaction_evidence import (
    curves,
    figures,
    pages,
    report,
    specificity,
    supplement,
)


def test_usage_distinguishes_new_offers_from_selected_proportional_terms():
    slots = {key: {"text": key} for key in ("a", "b")}
    same = {"arguments": ["a"], "family": "2*X", "scale": 1}
    distinct = {"arguments": ["a", "b"], "family": "sin(X+Y)", "scale": 1}
    ideas = [same["family"], distinct["family"]]
    assert supplement.adoption(slots, ideas, [same]) == (True, False)
    assert supplement.adoption(slots, ideas, [distinct]) == (True, True)
    assert supplement.adoption(slots, [same["family"]], [same]) == (False, False)
    with pytest.raises(ValueError, match="outside the offered choices"):
        supplement.adoption(slots, [], [distinct])


def test_missing_reply_sensitivity_uses_wide_only_for_empty_answers():
    present = {"forms": ["sin(X*Y)"]}
    missing = {"forms": []}

    def entry(guided):
        return (
            "scalar",
            "id",
            "<name>",
            {"wide": 0.2, "guided": 0.7, "plain": 0.3},
            {"answers": {"guided": guided, "plain": present}},
        )

    assert not supplement.reply_comparison([entry(present)])
    text = supplement.reply_comparison([entry(missing), entry(present)])
    assert "Both usable" in text and "Wide fallback" in text
    assert "<name>" not in text
    assert "0.45" in text


def test_compact_examples_preserve_both_directions_and_ignore_ties(tmp_path):
    def record(name, loss):
        methods = ["plain", "guided"]
        case = {
            "clue": {"separate_curves": -0.8, "one_direction": 0.6, "joint": 0.9},
            "answers": {s: {"forms": ["<unsafe>"]} for s in methods},
            "arms": {
                s + "_combined": {
                    "exhaustive": {
                        "terms": [{"family": "sin(X)", "arguments": ["u"], "scale": 1}]
                    }
                }
                for s in methods
            },
        }
        return "random", "id", name, {"plain": 0.2, "guided": loss}, case

    rows = [record("A", 0.1), record("B", 0.3), record("C", 0.2)]
    html = supplement.examples(rows)
    assert html.count("Largest decrease") == html.count("Largest increase") == 2
    assert "<unsafe>" not in html and "&lt;unsafe&gt;" in html
    assert "sin(X) on u, scale 1" in html
    assert supplement.examples(rows[-1:]) == ""
    path = tmp_path / "clues.png"
    figures.compact_panel(rows, path)
    assert path.read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match="one simulation"):
        figures.compact_panel([*rows, ("scalar",)], path)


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
