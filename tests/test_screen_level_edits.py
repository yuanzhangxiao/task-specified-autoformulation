"""Independent controls for the training-only, one-step level screen."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import screen_level_edits as screen
from tests.test_feedback_probes import packet as packet

__all__ = ["packet"]


def _sealed(packet):
    row = packet | {"omitted": []}
    return row | {"packet_sha256": screen.content_hash(row)}


def test_all_eligible_edits_but_only_one_paired_replay(packet, monkeypatch):
    p = _sealed(packet)
    saved = deepcopy(p)
    calls = []
    replay = screen.levels.replay

    def counted(model, study):
        calls.append(study["chosen"]["keys"])
        return replay(model, study)

    monkeypatch.setattr(screen.levels, "replay", counted)
    result = screen.screen(p)
    assert p == saved
    assert result["status"] == "nominated"
    assert result["screened"] == result["neutral"] == 5
    assert result["focus"] == "z"
    assert result["keys"] == ["a", "b", "h", "k"]  # c is fixed
    assert len(calls) == 2 and calls[0] == calls[1][:-1] == result["keys"]
    assert result["replay"]["child"]["status"] == "levels_preserved"
    assert result["replay"]["increment"] == pytest.approx(result["increment"])


def test_slope_includes_fixed_memory_and_uses_physical_gain_units(packet):
    names = ["y", "z"]
    rows = screen.solver._rows(packet["train"], "train")
    edits = screen.neutral_edits.menu(packet, "z")
    for edit in edits:
        child = screen.reader.refit_feedback.engine_for(packet | {"spec": edit["spec"]})
        slope = screen._column(packet, edit, names, rows)

        def observed(delta, e=edit, engine=child):
            p = e["parameters"] | {e["gain"]: 0.1 * delta}
            curves = engine.replay({"parameters": p})[1]["curves"]
            return np.concatenate(
                [
                    [np.array(c["predicted"][k]) / engine.scales[k] for k in names]
                    for c in curves
                ],
                axis=1,
            )

        fd = (observed(1e-5) - observed(-1e-5)) / 2e-5
        np.testing.assert_allclose(slope, fd, rtol=1e-7, atol=1e-9)


def test_non_neutral_prediction_excluded_and_abstention_preserved(packet, monkeypatch):
    edit = screen.neutral_edits.menu(packet, "z")[0]
    edit["spec"]["formula"]["equations"]["z"] += "+0.01"
    monkeypatch.setattr(screen.neutral_edits, "menu", lambda *_a, **_k: [edit])
    result = screen.screen(_sealed(packet))
    assert result["status"] == "unresolved"
    assert not result["neutral"] and "replay" not in result
    assert "Zero gain" in result["scores"][0]["reason"]
    assert screen.screen({"status": "abstain", "reason": "no_fit"}) == {
        "status": "withheld",
        "reason": "no_fit",
    }
    assert screen.screen(packet)["status"] == "withheld"  # missing receipt


def test_checkpoint_only_reuses_identical_parents(tmp_path, packet, monkeypatch):
    source, out = tmp_path / "source", tmp_path / "out"
    plan = {"construction": {"cases": ["synthetic"]}}
    monkeypatch.setattr(
        screen.reader.receipts, "_index", lambda _: (plan, {"artifact_sha256": "pin"})
    )
    monkeypatch.setattr(screen.reader, "load", lambda *_: _sealed(packet))
    with pytest.raises(ValueError, match="immutable"):
        screen.run(source, source / "nested")
    first = screen.run(source, out)
    assert first["training_only"] and not first["changes_decisions"]
    monkeypatch.setattr(screen, "screen", lambda _: pytest.fail("repeated screen"))
    assert screen.run(source, out) == first
    packet["seed"] += 1
    with pytest.raises(ValueError, match="Upstream identity changed"):
        screen.run(source, out)
