"""Checks for matching labels, numerical observations and escaped export."""

import csv
import io

import pytest

from scripts.graph_supplement import __main__ as display
from scripts.graph_supplement import data


def test_error_matches_after_initial_sample():
    r = {"targets": {"a": [1.0, 0.2, 0.0], "b": [0.5, 2.0, 3.0]}}
    y = {"a": [1.0, 0.2, 2.0], "b": [0.5, 2.0, 4.0]}
    sd = {"a": 2.0, "b": 1.0}
    data.verify(r, y, sd, 0.5)
    with pytest.raises(ValueError, match="disagrees"):
        data.verify(r, y, sd, 0.24)
    with pytest.raises(ValueError, match="labels"):
        data.verify(r, {"a": y["a"]}, sd, 0.5)
    y["a"][0] = 0.0
    with pytest.raises(ValueError, match="disagrees"):
        data.verify(r, y, sd, 0.5)


def test_cannot_pool_twice():
    row = {"packet": "a", "event": "e"}
    with pytest.raises(ValueError, match="Repeated"):
        data.table([row, row])


def test_export_handles_external_identifiers():
    label = "=x,</script><script>bad"
    record = {
        "method": "original",
        "fold": "f",
        "original": 0.95,
        "after": 0.9,
        "final": 0.9,
        "after_method": "plain",
    }
    item = {"by": {label: {"e": {"event": record, "command": record}}}}
    page = display.render(item)
    assert label not in page and "@@DATA@@" not in page and "display.js" not in page
    rows = list(csv.reader(io.StringIO(display.table(item))))
    assert len(rows) == 3 and rows[1][0] == "'" + label and rows[2][2] == "command"


def test_exact_best_fixed_model_and_mixture_by_fold():
    from scripts.graph_supplement import regret

    def case(fold, a, b, d):
        return {
            "fold": fold,
            "nmse": {"v3": a, "v4": b, "risk": a, "nested": b},
            "distance": d,
            "choices": {"risk": "v3", "nested": "v4"},
        }

    view = {"a": case("1", 1, 0, 1), "b": case("1", 0, 1, 1), "c": case("2", 4, 4, 0)}
    means = regret.audit(view)["mean"]
    assert means["fold_fixed"] == pytest.approx(5 / 3)
    assert means["fold_segment"] == means["mid"] == 1.5
    assert means["event_segment"] == means["event_fixed"] == pytest.approx(4 / 3)
    assert regret.best(4.0, 1.0, 1.0)["weight"] == 1
    assert regret.best(0.0, 0.0, 0.0)["segment"] == 0.0
    assert regret.distance({"a": [1.0, -1.0]}, {"a": [1.0, 3.0]}, {"a": 2.0}) == 4.0
    with pytest.raises(ValueError, match="cannot arise"):
        regret.best(2.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="finite"):
        regret.best(1.0, 1.0, float("nan"))
    view["b"]["choices"]["nested"] = "v3"
    with pytest.raises(ValueError, match="Wrong selection"):
        regret.audit(view)


def test_peak_plate_retains_misses_and_rejects_different_resume(tmp_path):
    from scripts.graph_supplement import peaks

    times = list(range(6))
    truth = [0, 1, 0, 1, 0, 0]
    two = [{"time": 1, "value": 1}, {"time": 3, "value": 1}]
    single = {
        "observed": two,
        "informative": True,
        "predicted": two[:1],
        "timing_ok": False,
    }
    report = {
        "peaks": {"selected": {"a": single, "b": single}},
        "curves": {"plain": {"a": truth, "b": truth}},
        "methods": {"selected": "plain", "prior": "plain"},
        "fold": "1",
    }
    row = {
        "t": times,
        "out": {"a": truth, "b": truth},
        "events": report,
        "full": report,
    }
    records = {"id": row}
    assert peaks.pairs(records, "b") == [("id", row)]
    with pytest.raises(ValueError, match="No observed"):
        peaks.pairs(records, "other")
    with peaks.mpl.rc_context(peaks.STYLE):
        fig = peaks.chart(
            records, "a", "b", ["A", "B"], {"a": "m", "b": "L"}, "s", "Example"
        )
        assert len(fig.axes) == 3
        dest = tmp_path / "charts"
        record = peaks.save(fig, dest, "test")
        assert peaks.save(fig, dest, "test") == record
        (dest / "peaks.pdf").write_bytes(b"different")
        with pytest.raises(ValueError, match="new figure"):
            peaks.save(fig, dest, "test")


def test_timing_tables_share_the_score_and_cannot_rule_out_a_smaller_window():
    from scripts.graph_supplement.timing import check

    sample = {
        "0.05": {"original": 1, "lower": 0.31, "upper": 0.32},
        "1.0": {"original": 1, "lower": 0.10, "upper": 0.12},
    }
    check(sample, 1.0)
    with pytest.raises(ValueError, match="disagrees"):
        check(sample, 0.5)
    sample["1.0"].update(lower=0.4, upper=0.45)
    with pytest.raises(ValueError, match="Inconsistent"):
        check(sample, 1.0)
