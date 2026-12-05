"""Run scalar parent selection without a C panel, a prior fit, or benchmark names."""

import pytest

from scripts import memory_scalar_parents as parents
from tests.test_run_finite_shape_revision import _packet


def panels(tmp_path):
    """Use only renamed public training inputs and one measured scalar."""
    rows = parents.fixed.pilot.load_rows(_packet(tmp_path / "packet"), "train")
    for r in rows.values():
        r["targets"] = {"level_q": r["targets"]["y"]}
        r["supplied"] = {"forcing_xyz": r["supplied"]["u"]}
    ids = sorted(rows)
    return (
        [rows[k] for k in ids[::2]],
        [rows[k] for k in ids[1::4]],
        "level_q",
        {"level_q": "A", "forcing_xyz": "B"},
    )


@pytest.mark.parametrize("exact", [True, False])
def test_cold_training_only_parent_selection_and_resume(tmp_path, monkeypatch, exact):
    fitting, selection, target, units = panels(tmp_path)
    expected = parents.fixed.scalar.search(
        fitting, target, units, allow_increments=False, **parents.fixed.pilot.BUDGET
    )["models"][0]
    root = tmp_path / "run"

    def choose(f, s):
        return parents.select_parents(
            root, "unit-1", f, s, target, units, radius=4, use_prefit=exact
        )

    def should_not_run(*_args, **_kwargs):
        pytest.fail("Unexpected repeated fit or unauthorized proof")

    if not exact:
        monkeypatch.setattr(parents.fixed.screening, "prefit_bound", should_not_run)
    result = choose(fitting, selection)
    key = expected["id"]
    assert result["original"] == result["models"][key] == expected
    assert result["original_id"] == key
    assert result["decision"]["minimum_cost"] == 0
    assert result["decision"]["adequate"] == [key, key + "|refit"]
    assert set(result["models"]) == set(result["decision"]["adequate"]) | {key}
    assert {e["kind"] for e in result["entries"].values()} == {"scalar"}
    assert result["entries"][key] == result["entries"][key + "|refit"]
    assert result["work"]["matched_refits"] == 1
    assert "zero_drift" in result["entries"]

    monkeypatch.setattr(parents.fixed.scalar, "search", should_not_run)
    monkeypatch.setattr(parents.fixed, "fit_endpoint", should_not_run)
    monkeypatch.setattr(parents.primary.extension, "fit", should_not_run)
    assert choose(list(reversed(fitting)), list(reversed(selection))) == result
    changed = dict(selection[0])
    changed["supplied"] = {"forcing_xyz": [0] * len(changed["time"])}
    with pytest.raises(ValueError, match="frozen artifact differs"):
        choose(fitting, [changed, *selection[1:]])


def test_refuses_selection_leak_or_missing_public_units(tmp_path):
    fitting, selection, target, units = panels(tmp_path)

    def choose(f, s, u):
        return parents.select_parents(
            tmp_path / "work", "id", f, s, target, u, radius=4, use_prefit=True
        )

    with pytest.raises(ValueError, match="disjoint"):
        choose(fitting, [fitting[0], *selection], units)
    with pytest.raises(ValueError, match="train_"):
        choose(fitting, [dict(selection[0], id="val_001")], units)
    with pytest.raises(ValueError, match="public units"):
        choose(fitting, selection, {target: "A"})
    assert not (tmp_path / "work").exists()
