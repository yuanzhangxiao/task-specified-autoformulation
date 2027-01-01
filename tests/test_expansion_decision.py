"""The rule that decides whether the pipeline is called better than a baseline."""

from math import inf

import numpy as np
import pytest

from autoformalism.benchmarks.expansion import accuracy
from autoformalism.benchmarks.expansion.submission import Forecast
from autoformalism.benchmarks.expansion.systems import SYSTEMS
from scripts.benchmark_expansion import agreement, decision, evaluate
from tests.expansion_final import run

FAMILIES = {k: s.family for k, s in SYSTEMS.items()}
OURS, OTHER = "orion_static.gpt-oss-120b", "d3.gpt-oss-120b"
BOTH = decision.BUDGETS


def _tables(changes=(), runs=3):
    """The pipeline has the error 1 everywhere and every baseline 2, but for changes.

    ``changes`` gives the errors of some repetitions, by method and system.
    """
    changes, scores = dict(changes), {}
    for name in decision.missing([]):
        for i in range(runs):
            base = 1.0 if name.startswith(decision.PIPELINE) else 2.0
            errors = {k: changes.get((name, k), [base] * runs)[i] for k in FAMILIES}
            scores[run(name, i)] = {
                "systems": {k: {"all": {"nmse": v}} for k, v in errors.items()},
                "suite": {"all": {"nmse": None}},
            }
    return decision.tables(evaluate.repetition_table(scores), FAMILIES)


def _row(rows, budget, baseline=OTHER):
    """A baseline without a language model stands beside all three pipelines."""
    wanted = ("gpt-oss-120b", baseline, budget)
    names = ("language_model", "baseline", "budget")
    (found,) = (r for r in rows if tuple(r[k] for k in names) == wanted)
    return found


def test_the_rule_names_the_pipeline_ten_baselines_and_both_budgets():
    rule = decision.rule()
    assert rule["pipeline"] == OURS and rule["budgets"] == ["common", "published"]
    assert rule["baselines"] == [
        "d3.gpt-oss-120b",
        "hdtwingen.gpt-oss-120b",
        "llm_ode.gpt-oss-120b",
        "llm_ode_published_prompt.gpt-oss-120b",
        "llm_sr.gpt-oss-120b",
        "llm_sr_expression.gpt-oss-120b",
        "pysr",
        "sindy",
        "sindy_autoencoder",
        "spec_sindy.gpt-oss-120b",
    ]
    assert "at least 8 of the nine systems" in rule["better_than"]
    needed = decision.missing([])
    assert len(needed) == len(set(needed)) == 2 * (3 + 3 * 7 + 3)
    assert decision.missing([run(n) for n in needed]) == []
    assert decision.missing([run(n) for n in needed[1:]]) == [f"{OURS}.common"]


def test_every_language_model_is_compared_with_itself():
    worse = {(f"d3.gemma-4-31b-it.{b}", "A1"): [0.5] * 3 for b in BOTH}
    rows, details = _tables(worse)
    assert (len(rows), len(details)) == (3 * 10 * 2, 3 * 10 * 2 * 9)
    assert all(r["better_than_baseline"] for r in rows)
    lost = [r for r in details if r["lower"] != "pipeline"]
    assert [(r["language_model"], r["baseline"], r["system"]) for r in lost] == [
        ("gemma-4-31b-it", "d3.gemma-4-31b-it", "A1")
    ] * 2
    first = [r["baseline"] for r in rows if r["language_model"] == "gpt-oss-120b"]
    assert list(dict.fromkeys(first)) == decision.rule()["baselines"]


def test_better_needs_both_budgets():
    for lost, holds in ((["A1"], True), (["A1", "A3"], False)):
        rows, _ = _tables({(f"{OTHER}.published", k): [0.5] * 3 for k in lost})
        common, published = (_row(rows, b) for b in BOTH)
        assert common["holds"] and (common["pipeline_lower"], common["systems"]) == (
            9,
            9,
        )
        assert published["holds"] == holds
        assert (published["pipeline_lower"], published["baseline_lower"]) == (
            9 - len(lost),
            len(lost),
        )
        assert common["better_than_baseline"] == published["better_than_baseline"]
        assert common["better_than_baseline"] == holds
        assert _row(rows, "common", "pysr")["better_than_baseline"]


@pytest.mark.parametrize(
    ("sixth", "middle", "holds"),
    [(8.0, 5.0, False), (1.0, 1.0, False), (0.9, 0.9, True)],
)
def test_eight_systems_are_not_enough_without_the_lower_median(sixth, middle, holds):
    """Five systems are easy for both, and the pipeline fails on the fifth of them."""
    changes = {}
    for budget in BOTH:
        for i, k in enumerate(FAMILIES):
            theirs = 1.0 if i < 5 else 9.0
            ours = {4: 5.0, 5: sixth}.get(i, 0.9 * theirs)
            changes[f"{OTHER}.{budget}", k] = [theirs] * 3
            changes[f"{OURS}.{budget}", k] = [ours] * 3
    rows, _ = _tables(changes)
    row = _row(rows, "common")
    assert row["pipeline_lower"] == 8 and row["holds"] == holds
    assert row["pipeline_median_system_nmse"] == middle
    assert row["baseline_median_system_nmse"] == 1.0
    assert row["better_than_baseline"] == holds


def test_a_failure_loses_the_system_and_stays_in_the_counts():
    changes = {
        (f"{OURS}.common", "A1"): [None, None, 0.1],  # lost
        (f"{OURS}.common", "A2"): [None, 0.1, 0.2],  # the median is still there
        (f"{OURS}.common", "A3"): [None] * 3,
        (f"{OTHER}.common", "A3"): [None] * 3,  # nobody
        (f"{OTHER}.common", "A4"): [0.1, None, None],  # won
    }
    rows, details = _tables(changes)
    row = _row(rows, "common")
    assert (row["pipeline_scores"], row["pipeline_complete"]) == (27, 21)
    assert (row["baseline_scores"], row["baseline_complete"]) == (27, 22)
    assert (row["pipeline_lower"], row["baseline_lower"], row["systems"]) == (7, 1, 9)
    assert not row["holds"] and _row(rows, "published")["holds"]
    chosen = {
        r["system"]: r
        for r in details
        if (r["baseline"], r["budget"]) == (OTHER, "common")
    }
    assert (chosen["A1"]["lower"], chosen["A1"]["pipeline_nmse"]) == ("baseline", inf)
    assert chosen["A1"]["root_difference_sd"] == -inf and chosen["A1"]["clear"]
    assert (chosen["A2"]["lower"], chosen["A2"]["pipeline_nmse"]) == ("pipeline", 0.2)
    assert (chosen["A3"]["lower"], chosen["A3"]["root_difference_sd"]) == ("neither", 0)
    assert not chosen["A3"]["clear"] and chosen["A4"]["lower"] == "pipeline"


@pytest.mark.parametrize(
    ("theirs", "lower", "clear"),
    [
        (0.1015**2, "pipeline", False),
        (0.1025**2, "pipeline", True),
        (0.0985**2, "baseline", False),
        (0.0975**2, "baseline", True),
        (0.1**2, "neither", False),
        (0.1**2 * (1 + 1e-14), "neither", False),  # the last digits win nothing
        (0.1**2 * (1 + 1e-5), "pipeline", False),
    ],
)
def test_a_difference_within_the_accuracy_of_a_solver_is_not_clear(
    theirs, lower, clear
):
    changes = {(f"{OURS}.common", "A6"): [0.1**2] * 3}
    changes |= {(f"{OTHER}.common", "A6"): [theirs] * 3}
    rows, details = _tables(changes)
    (found,) = (
        r
        for r in details
        if (r["baseline"], r["budget"], r["system"]) == (OTHER, "common", "A6")
    )
    assert (found["lower"], found["clear"]) == (lower, clear)
    assert found["root_difference_sd"] == pytest.approx(theirs**0.5 - 0.1, abs=1e-6)
    row = _row(rows, "common")
    assert row["pipeline_lower"] == 8 + (lower == "pipeline")
    assert row["pipeline_clearly_lower"] == 8 + (lower == "pipeline" and clear)
    assert row["baseline_clearly_lower"] == (lower == "baseline" and clear)


def test_the_root_of_an_error_moves_by_the_accuracy_at_most():
    """So two methods whose roots differ by more than twice of it keep their order."""
    rng, scales = np.random.default_rng(7), {"a": 3.0, "b": 0.02}
    for size in (1e-4, 1e-2, 1.0):
        roots = []
        gaps = {k: size * s * rng.normal(size=40) for k, s in scales.items()}
        for shift in (0.0, decision.SOLVER, -decision.SOLVER):
            moved = {
                k: g + shift * scales[k] * np.sign(g + (g == 0))
                for k, g in gaps.items()
            }
            truth = {k: np.zeros(40) for k in scales}
            forecast = Forecast("valid", targets=moved)
            found = accuracy.errors(truth, forecast, scales)
            roots.append(np.sqrt(np.mean(list(found.values()))))
        assert 0 < roots[1] - roots[0] <= decision.SOLVER * (1 + 1e-9)
        assert abs(roots[2] - roots[0]) <= decision.SOLVER * (1 + 1e-9)


def test_related_systems_count_as_one_family():
    """A1 and A5 have the same kind of equations, and so have A2 and A4."""
    assert len(set(FAMILIES.values())) == 7
    assert FAMILIES["A1"] == FAMILIES["A5"] and FAMILIES["A2"] == FAMILIES["A4"]
    for lost, ours, theirs in (
        ([], 7, 0),
        (["A5"], 6, 0),  # divided
        (["A1", "A5"], 6, 1),
        (["A7"], 6, 1),
    ):
        rows, _ = _tables({(f"{OTHER}.common", k): [0.5] * 3 for k in lost})
        row = _row(rows, "common")
        assert row["families"] == 7
        assert row["pipeline_lower_families"] == ours
        assert row["baseline_lower_families"] == theirs


def test_a_study_without_the_methods_decides_nothing():
    names = decision.missing([])
    scores = {
        run(n): {
            "systems": {"A1": {"all": {"nmse": 1.0}}},
            "suite": {"all": {"nmse": 1.0}},
        }
        for n in names
        if n not in (f"{OURS}.common", "pysr.published", "d3.qwen4-35b-a3b.common")
    }
    rows, _ = decision.tables(evaluate.repetition_table(scores), FAMILIES)
    models = {r["language_model"] for r in rows}
    assert models == {"gemma-4-31b-it", "qwen4-35b-a3b"}  # and not without a budget
    named = {(r["language_model"], r["baseline"]) for r in rows}
    assert not any(b == "pysr" for _, b in named)
    assert ("qwen4-35b-a3b", "d3.qwen4-35b-a3b") not in named and len(named) == 17
    assert not any(r["better_than_baseline"] for r in rows)  # one system of nine
    assert decision.tables(
        evaluate.repetition_table({"m": scores["pysr.s0.common"]}), FAMILIES
    ) == ([], [])


def test_another_computer_finds_the_same_tables():
    """The errors differ there in their last digits, and near ties are full of them."""
    rng, sizes = np.random.default_rng(3), (1e-12, 1e-9, 3e-7, 2e-6, 1e-4, 0.0)

    def noisy(value):
        return value * (1 + 2e-15 * rng.uniform(-1, 1))

    near = {
        (f"{n}.{b}", k): 0.04 * (1 + sizes[(i + j) % len(sizes)] * (-1) ** j)
        for b in BOTH
        for i, n in enumerate((OURS, OTHER, "pysr"))
        for j, k in enumerate(FAMILIES)
    }
    here, there = (
        _tables({k: [change(v) for _ in range(3)] for k, v in near.items()})
        for change in (float, noisy)
    )
    assert here != there
    for ours, theirs in zip(here, there, strict=True):
        assert agreement.compare(ours, theirs, floor=agreement.SMALL)[1] == []


def test_the_command_says_what_the_rule_says():
    rows, _ = _tables({(f"{OTHER}.common", k): [0.5] * 3 for k in ("A1", "A3")})
    said = decision.sentences(rows)
    assert len(said) == 10
    assert said[0] == (
        "not called better than d3.gpt-oss-120b: lower on 7 of 9 (common) and "
        "9 of 9 (published) systems"
    )
    assert said[-1].startswith("better than spec_sindy.gpt-oss-120b: lower on 9 of 9")
    as_text = [{k: str(v) for k, v in r.items()} for r in rows]
    assert decision.sentences(as_text) == said and decision.sentences([]) == []
