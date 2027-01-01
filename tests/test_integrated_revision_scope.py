"""An inactive audit item needs a disposition, never automatic enablement."""

from pathlib import Path

import pytest

from scripts.information_revision import archive, passive, scope


def test_every_prior_item_is_accounted_for():
    result = scope.audit()
    by_id = {r["id"]: r for r in result}
    assert set(by_id) == {
        f"{kind}{i + 1:02d}"
        for kind, count in (("C", 110), ("F", 68))
        for i in range(count)
    }
    assert by_id["C94"]["disposition"] == "extended"
    assert by_id["C55"]["disposition"] == "assessment"
    assert by_id["F42"]["disposition"] == "extended"
    assert by_id["C65"]["disposition"] == "alternative"
    assert {r["disposition"] for r in result} == set(scope.CATEGORIES)


def test_registry_disappearing_or_accidentally_enabled(monkeypatch):
    monkeypatch.setattr(scope, "RULES", (("report", "ZZ", "new"),))
    with pytest.raises(ValueError, match="Stale"):
        scope.decisions([])
    monkeypatch.setattr(scope, "RULES", ())
    with pytest.raises(ValueError, match="Unassigned"):
        scope.decisions([{"id": "ZZ", "combined": "Off"}])


def test_no_repair_before_approved_training_source(tmp_path):
    with pytest.raises(ValueError, match="external"):
        archive.assignments(*[tmp_path] * 4, "changed")
    with pytest.raises(ValueError, match="separate"):
        passive.run(*[tmp_path] * 4, "invalid", tmp_path / "derived")
    with pytest.raises(ValueError, match="external panel"):
        (tmp_path / "training").mkdir()
        from scripts.discovery_llm import protocol

        pin = protocol.save(tmp_path / "training/lock.json", {"manifest": "unbound"})
        (tmp_path / "manifest.json").write_text("{}")
        archive.assignments(*[Path(tmp_path)] * 4, pin)
