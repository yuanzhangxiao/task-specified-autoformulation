"""No unscored events, invented model coverage or unverified portable files."""

import csv
from copy import deepcopy
from zipfile import ZipFile

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.protected_rehearsal import audit, deliver, detached, effects, tables, tally
from tests.test_protected_rehearsal_audit import solved


def test_archive_verification_is_closed_and_idempotent(tmp_path):
    tag = "a" * 64
    model = {"public": tag, "order": ["first", "last"]}
    manifest = sealed_write(tmp_path / "manifest.json", {"tasks": {"example": model}})
    sealed_write(tmp_path / tag / "selection.json", {})
    for f in deliver.portable._names(model):
        sealed_write(tmp_path / tag / "base" / f, {"example": f})
    src = deliver.archive(tmp_path, manifest)
    path = tmp_path / "check"
    detached.unpack(src, path, manifest)
    detached.unpack(src, path, manifest)
    (path / tag / "selection.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="differs from archive"):
        detached.unpack(src, path, manifest)
    with ZipFile(src, "a") as out:
        out.writestr("../other.txt", b"anything")
    with pytest.raises(ValueError, match="Unexpected archive"):
        detached.unpack(src, path, manifest)
    with pytest.raises(ValueError, match="Incorrect archive key"):
        detached.unpack(src, path, {"tasks": {"a": dict(model, public="../abc")}})


def test_report_aggregates_by_variant_group_and_event(tmp_path, monkeypatch):
    args = solved(tmp_path, monkeypatch, "lag")
    row = audit.assess(*args)
    panel = tally.summarize({"left": row, "right": deepcopy(row)})
    assert panel["events"] == 2 * len(row["events"])
    assert panel["groups"] == 1
    assert panel["variants"] == panel["assessed"] == 2
    assert panel["stages"]["parent"]["mean"] > panel["stages"]["final"]["mean"]
    assert panel["stages"]["final"]["added_states"] == 2
    assert panel["attempts"]["graph_referrals"] == 2
    assert panel["attempts"]["calls"] == 2 * sum(s["calls"] for s in row["slots"])
    assert panel["verification"]["fallbacks"] == 0
    assert panel["outcomes"] == {"graph_repaired": 2}
    assert panel["choices"]["left"]["nominated"]["after"]["adequate"]
    with pytest.raises(ValueError, match="Empty"):
        tally.summarize({})


def export(tmp_path, monkeypatch):
    args = solved(tmp_path, monkeypatch, "lag")
    row = audit.assess(*args)
    name = "=SUM(1,2)"
    table = {name: row}
    metrics = tally.summarize(table)
    probes = effects.evaluate(args[1], args[-1], row)
    return table, metrics, {name: probes}


def test_event_presentation_has_no_join_by_name_or_truncation(tmp_path, monkeypatch):
    table, metrics, changes = export(tmp_path, monkeypatch)
    out = tmp_path / "output"
    (name,) = table
    responses, traces = tables.build(out, table, changes, metrics)
    assert len(traces) == metrics["events"] * 5
    assert len(responses[name]) == metrics["stages"]["final"]["pairs"]
    assert "dq3/ds" in (out / "EQUATIONS.txt").read_text()
    with (out / "variants.csv").open() as inp:
        assert next(csv.DictReader(inp))["name"] == "'" + name
    changes[name]["pairs"][0]["peak_time"] = -4
    with pytest.raises(ValueError, match="sensitivity"):
        tables.build(out, table, changes, metrics)
    with pytest.raises(ValueError, match="rosters"):
        tables.build(out, table, {}, metrics)
