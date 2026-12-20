"""Offline study, summaries and consistency against the earlier paired choices."""

from __future__ import annotations

import csv
import io
import json
from zipfile import ZipFile

import pytest

from scripts.graph_family import brief


def panel():
    return {
        "group": {
            "trial-1": {
                "part": "group-0",
                "nmse": {"parent": 0.07, "broad": 0.03},
                "scale": 1.0,
            },
            "trial-2": {
                "part": "group-1",
                "nmse": {"parent": 0.05, "broad": 0.3},
                "scale": 1.5,
            },
        }
    }


def test_every_event_matters():
    counts = brief.summarize(panel())["group"]
    assert set(counts) == {"parent", "broad"}
    assert counts["broad"]["mean"] == pytest.approx(0.165)
    assert counts["broad"]["max"] == 0.3
    assert counts["broad"]["wins"] == 1
    broken = panel()
    del broken["group"]["trial-2"]["nmse"]["broad"]
    with pytest.raises(KeyError):
        brief.summarize(broken)


def test_offline_archive_is_self_contained_reproducible_and_escaped(tmp_path):
    payload = {
        "panels": panel(),
        "models": {"parent": {"target": "</script><script>BAD</script>"}},
        "observations": {"extra": 123},
        "controls": {"trial": None},
    }
    complete = brief.files(payload)
    assert "%%EVIDENCE%%" not in complete["index.html"]
    assert "<script>BAD" not in complete["index.html"]
    data = complete["index.html"].split('id="evidence">', 1)[1].split("</script>", 1)[0]
    assert json.loads(data) == payload
    assert "observations" not in json.loads(complete["evidence.json"])
    scores = list(csv.DictReader(io.StringIO(complete["event-nmse.csv"])))
    assert len(scores) == 2 and scores[1]["fit"] == "group-1"
    assert scores[1]["broad"] == "0.3" and not scores[0]["fixed"]
    assert "new-command-nmse.csv" not in complete
    payload["controls"]["trial"] = {
        "rows": [{"shape": "pulse", "nmse": {"parent": 1.0}}],
        "choices": {"comparison": "parent"},
    }
    result = brief.files(payload)
    for name in ("a", "b"):
        brief.write(tmp_path / name, result)
    assert (tmp_path / "a.zip").read_bytes() == (tmp_path / "b.zip").read_bytes()
    with ZipFile(tmp_path / "a.zip") as bundle:
        assert bundle.testzip() is None
        assert set(bundle.namelist()) == set(result)
        assert b"pulse" in bundle.read("new-command-nmse.csv")
        assert json.loads(bundle.read("evidence.json"))["controls"]["trial"] == {
            "choices": {"comparison": "parent"}
        }


def test_mismatched_event_scores_or_assignments_rejected(tmp_path):
    source = tmp_path / "ledger.csv"
    rows = [
        {
            "packet": "case",
            "event": key,
            "group": value["part"],
            "v4": value["nmse"]["parent"],
            "including_segments": 1,
            "final": 2,
            "v3": 3,
        }
        for key, value in panel()["group"].items()
    ]
    both = panel()
    both["fold"] = {
        name: rec | {"part": rec["part"].replace("group", "fold")}
        for name, rec in panel()["group"].items()
    }
    source.write_text(brief.csv_text(rows))
    with pytest.raises(ValueError, match="Incomplete"):
        brief.archive(source, "case", both)
    rows += [r | {"group": r["group"].replace("group", "fold")} for r in rows]
    source.write_text(brief.csv_text(rows))
    assert brief.archive(source, "case", both)["fold"]["trial-1"]["v3"] == 3
    rows[-1]["v4"] = 0.25
    source.write_text(brief.csv_text(rows))
    with pytest.raises(ValueError, match="differs"):
        brief.archive(source, "case", both)


def test_hindsight_kept_separate_and_common_coverage_checked():
    from scripts.orion_support.panel import paired

    rows = [{"event": 0}]
    cases = {
        "trial": {
            k: {"nmse": e, "terms": [], "review": False}
            for k, e in zip(
                ("parent", "broad", "clean", "hindsight"),
                (1.0, 0.7, 0.75, 0.5),
                strict=True,
            )
        }
    }
    primary = {
        "truth": brief.content_hash(rows),
        "artifact_sha256": "first",
        "cases": cases,
        "paired": paired(cases),
    }
    finer = primary | {
        "primary": "first",
        "sensitivity_only": True,
        "artifact_sha256": "second",
    }
    reference = {"trial": {"nmse": {"parent": 1.0, "broad": 0.7}}}
    result = brief.compare_support(primary, finer, reference, rows)
    assert result["original"]["term_change"] == 0.25
    assert result["finer"]["path_change"] == pytest.approx(0.05)
    with pytest.raises(ValueError, match="Unrelated"):
        brief.compare_support(primary, finer | {"primary": "wrong"}, reference, rows)
    reference["trial"]["nmse"]["broad"] = 0.1
    with pytest.raises(ValueError, match="Different support reference"):
        brief.compare_support(primary, finer, reference, rows)


def test_account_for_parent_once_and_check_terms(tmp_path):
    from autoformalism.rebuttal.prefit_replay import sealed_write

    root = tmp_path / "series"
    item = sealed_write(root / "parent.json", {"parent": {"evaluations": 11}})
    ledger = {"parent": item["artifact_sha256"]}
    for arm, n in zip(brief.search.ARMS, [2, 3, 4], strict=True):
        old = sealed_write(
            root / arm / "choice.json", {"choice": {"counts": {"calls": n}}}
        )
        ledger[arm] = old["artifact_sha256"]
    sealed_write(tmp_path / "training.json", {"results": {"series": ledger}})
    result = brief.optimization_cost(tmp_path)
    assert result["total"] == 20 and result["parts"] == 1
    (root / "parent.json").unlink()
    sealed_write(root / "parent.json", {"parent": {"evaluations": 9}})
    with pytest.raises(ValueError, match="Wrong parent"):
        brief.optimization_cost(tmp_path)
