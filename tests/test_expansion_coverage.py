"""End-to-end membership and schedule checks without relying on stored scores."""

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.staged_topology import content_hash
from scripts.equal_expansion import (
    assess,
    breadth_check,
    coverage_controls,
    coverage_figure,
    coverage_join,
    coverage_pilot,
    coverage_replay,
    coverage_report,
    coverage_sources,
    coverage_stats,
    fit,
    menus,
    panel,
)
from scripts.equal_expansion.membership import Term

pytest.importorskip("mpmath")


def test_rate_accuracy_uses_inclusive_threshold_and_labels_from_the_law():
    trials = [
        {
            "id": i,
            "budget": b,
            "method": m,
            "rate_relative_error": e,
        }
        for i, e in ((1, 0.05), (2, 0.05001))
        for b in ("primary", "wider")
        for m in menus.METHODS
    ]
    labels = [{"id": 1, "catalogue": True}, {"id": 2, "catalogue": False}]
    rows = coverage_report.rate_counts(labels, trials)
    assert len(rows) == 12
    assert all(r["fits"] == 1 and r["within_5pct"] == int(r["catalogue"]) for r in rows)


def test_pilot_includes_short_identity_and_excludes_other_function():
    terms = (
        Term("X*Y", 1, (0, 1)),
        Term("Y*X**2*Y", 1, (0, 0)),
        Term("Y*X**2*Y", 1, (0, 1)),
        Term("Y*X**2*Y", 1, (1, 1)),
    )
    records = coverage_pilot.verify(
        [
            {"terms": terms, "shape": "(X**2-Y**2)**2"},
            {"terms": terms, "shape": "tanh(X-Y)"},
        ],
        19,
    )
    assert len(records[0]["identity"]) == 3 and records[0]["offered"]
    assert records[1] == {"identity": [], "offered": False}


def test_report_escapes_expressions_and_separates_overlapping_counts():
    value = {"equation": "</script><script>alert(1)</script> &"}
    html = coverage_report.html(value, [], {}, b"test")
    assert "<!--DATA-->" not in html and "<!--FIGURE-->" not in html
    assert value["equation"] not in html
    raw = html.split('id="data">')[1].split("</script>")[0]
    assert json.loads(raw)["info"] == value
    gap = {
        "sum": 100,
        "largest_id": 24,
        "largest_contribution": 60,
        "by_group": {"catalogue": 87, "offered": 12},
    }
    assert coverage_figure.contribution({"gap": {"20b": gap}}) == [
        0.6,
        0.12,
        0.15,
        0.13,
    ]
    gap["sum"] = 0
    with pytest.raises(ValueError, match="archived"):
        coverage_figure.contribution({"gap": {"20b": gap}})


def test_all_bindings_before_truncating_and_normalizing_logistic(monkeypatch):
    law = panel.Law("direction", 3, "sigmoid", op="+")
    monkeypatch.setattr(panel, "draw", lambda: (law,))
    slots = {"u": {"text": "x0"}, "v": {"text": "x1"}}
    columns = coverage_controls.expanded(slots, ["1/(1+exp(-(X+Y)))"])
    assert {t.scale for t in columns} == {1, 3}
    assert all(t.family.startswith("sigmoid(") for t in columns)
    assert any(t.arguments == (0, 0) for t in columns)
    narrow = tuple(t for t in columns if t.scale == 1)
    records = coverage_controls._audit(
        (),
        [
            {"id": 1, "draw": str(i), "block": b}
            for i, b in enumerate((columns, narrow))
        ],
        488,
    )["records"]
    assert [r["represented"] for r in records] == [True, False]
    other = Term("1/(1+exp(X+Y))", 1, (0, 1))
    assert coverage_controls._normalize(other) == other
    with pytest.raises(ValueError):
        coverage_controls.expanded(slots, ["unknown(X)"])


def test_paired_means_require_the_same_draws_and_preserve_schedule_order():
    law = {
        "id": 7,
        "case": "a",
        "catalogue": False,
        "literal": True,
        "group": "direction",
        "primary": {"possible": False, "offered": False},
        "wider": {"possible": False, "offered": False},
    }
    base = {
        "id": 7,
        "case": "a",
        "offered": False,
        "selected_identity": False,
        "used_20b": False,
    }
    records = [
        dict(base, draw=str(i), seed=i, budget=b, method=m, fresh=float(i + j))
        for j, b in enumerate(("primary", "wider"))
        for m in menus.METHODS
        for i in range(3)
    ]
    joined = {"laws": [law], "trials": records}
    replay = {
        "trials": [
            x | {"events": [[x["seed"]] * 24, [x["seed"] + 1] * 24]} for x in records
        ]
    }
    source = {"outside": [], "choices": []}
    laws, _ = coverage_stats.combine(joined, replay, source)
    assert laws[0]["template"] and not laws[0]["catalogue"]
    assert laws[0]["primary"]["methods"]["20b"]["original"] == 1
    assert laws[0]["wider"]["methods"]["combined"]["both"] == 1.5
    stats = coverage_stats.stratify(laws, "wider", "both")
    assert stats["template"]["inside"]["n"] == 1
    assert (
        stats["catalogue"]["outside"]["methods"]["combined"]["vs_deterministic"][
            "most_helpful"
        ]
        == 7
    )
    records[0]["seed"] = 9
    with pytest.raises(ValueError, match="Mismatched"):
        coverage_stats.combine(joined, replay, source)
    records[0]["seed"] = 0
    replay["trials"][0]["events"][0][0] += 0.1
    with pytest.raises(ValueError, match="Unmatched"):
        coverage_stats.combine(joined, replay, source)
    replay["trials"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        coverage_stats.combine(joined, replay, source)


def test_equivalent_functions_and_products():
    basis = (
        Term("exp(-(X)**2)*exp(-(Y)**2)", 1, (0, 1)),
        Term("X", 1, (0,)),
        Term("X*tanh(Y)", 1, (0, 1)),
    )
    answers = coverage_sources.identities(
        basis,
        [
            Term("exp(-(X**2+Y**2))", 1, (0, 1)),
            Term("X*sigmoid(2*Y)", 1, (0, 1)),
            Term("X*sigmoid(X+Y)", 1, (0, 1)),
        ],
    )
    assert list(answers) == [0, 1]
    assert answers[0][0]["coefficient"] == "1"
    assert [v["coefficient"] for v in answers[1]] == ["1/2", "1/2"]


def test_crosscheck_requires_distinct_probes_and_disjoint_exhaustive_groups(
    monkeypatch,
):
    monkeypatch.setattr(panel, "N", 2)
    first = (
        {"seed": 122, "laws": ["a", "b"]},
        {"common": [1, 2], "blocks": [5]},
        {"columns": 3, "included": {"0": 2}, "excluded": {"1": 7}},
    )
    second = deepcopy(first)
    with pytest.raises(ValueError, match="incompatible"):
        coverage_join._crosscheck(first, second)
    second[0]["seed"] += 1
    second[2]["excluded"]["1"] = 8
    coverage_join._crosscheck(first, second)
    for key in ("included", "excluded"):
        b = deepcopy(second)
        b[2][key] = {}
        with pytest.raises(ValueError, match="incompatible"):
            coverage_join._crosscheck(first, b)


def test_two_panel_replay_confirms_preexisting_errors_and_rejects_tampering(
    monkeypatch,
):
    law = panel.Law("composition", 1, "sin", op="-")
    monkeypatch.setattr(panel, "draw", lambda: (law,))
    monkeypatch.setattr(assess, "EVENTS", 3)
    monkeypatch.setattr(breadth_check, "EVENTS", 3)
    model = panel.positive.make("linear")["case"]["spec"]
    records = []
    for seed, name, order in (
        (panel.FRESH, "event_nmse", 32),
        (breadth_check.NEW, "events", 48),
    ):
        data = panel.simulate(law, seed, 3, order=order)
        _, curve = fit.rollout(model, data, 1.0)
        truth = np.array([r["targets"]["y"] for r in data])
        loss = np.mean((curve[:, 1:] - truth[:, 1:]) ** 2, axis=1)
        scores = {
            key: {"formula": model["formula"], name: loss.tolist()}
            for key in menus.METHODS
        }
        records.append(
            {
                "scale": 1.0,
                "schedules": content_hash(data),
                "draws": {"0": {"scores": scores}},
            }
        )

    out = coverage_replay.replay(0, *records, model)
    assert len(out["trials"]) == 6
    assert all(np.array(t["events"]).shape == (2, 3) for t in out["trials"])
    with pytest.raises(ValueError, match="Different or repeated"):
        coverage_replay.replay(0, records[0], records[0], model)
    records[0]["draws"]["0"]["scores"]["combined"]["event_nmse"][0] += 0.5
    with pytest.raises(AssertionError):
        coverage_replay.replay(0, *records, model)
