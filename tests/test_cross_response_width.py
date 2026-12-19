"""The second batch is separate from every original training and forecast decision."""

from copy import deepcopy

import pytest

from autoformalism.staged_topology import content_hash
from scripts.cross_response import width
from tests.test_graph_release_pool import _plan, transfer_panel


def test_retry_preserves_order_and_removes_used_candidates(monkeypatch):
    def menu(plan, rows, limit):
        candidates = [
            {"number": i}
            for i in ([5, 2] if limit == 2 else [2, 3, 3, 5, 7, 8, 11, 12])
        ]
        return {
            "candidates": candidates,
            "provenance": [{"spec_sha256": content_hash(x)} for x in candidates],
        }

    monkeypatch.setattr(width.pool, "generate", menu)
    old = width._keys(menu({}, [], 2))
    trial = width.remainder({}, [], 4, prior=old)
    assert trial["extra_batch"]["indices"] == [1, 4, 5, 6]
    assert [s["number"] for s in trial["candidates"]] == [3, 7, 8, 11]
    with pytest.raises(ValueError, match="reproduce"):
        width.remainder({}, [], 4, prior=old[::-1])
    with pytest.raises(ValueError, match="number"):
        width.remainder({}, [], 5, prior=old)
    trial["candidates"][0]["number"] = 4
    with pytest.raises(ValueError, match="provenance"):
        width._keys(trial)


def test_public_ranking_is_preserved():
    c, rows = transfer_panel.train_case("linear")
    request = _plan(c, rows)
    saved = deepcopy((request, rows))
    keys = width._keys(width.pool.generate(request, rows, 2))
    batch = width.remainder(request, rows, 4, prior=keys)
    assert (request, rows) == saved
    assert not set(keys).intersection(width._keys(batch))
    assert len(batch["candidates"]) <= 4


def test_skip_original_forecasts_and_unsupported_contracts(monkeypatch, tmp_path):
    monkeypatch.setattr(width.release, "packet", lambda p: ("prose", []))
    for kind, verdict in [
        ("protected", "warning"),
        ("signed", "original"),
        ("portable", "abstain"),
    ]:
        value = {
            "engine": kind,
            "reason": "x",
            "route": verdict,
            "artifact_sha256": "prior",
        }
        monkeypatch.setattr(width.parents, "read", lambda *a, z=value: z)
        assert not width.intake(tmp_path, tmp_path, "test")["retry"]
    with pytest.raises(ValueError, match="Unique"):
        width.run(tmp_path, [tmp_path, tmp_path], tmp_path, 1)


def test_supplemental_guard_and_control(tmp_path):
    from scripts.cross_response import controls, width_check

    m, rows, _ = controls.fixture(0.0, correct=True)
    item = {
        "engine": "protected",
        "parent": "parent",
        "public": "prompt",
        "route": "warning",
    }
    status = width.review(tmp_path, m, item, rows, "pin")
    assert status["verdict"] == "pass"
    result = width_check._challenge(tmp_path, "pin", m, rows, "public")
    assert result["status"] == "no_clean_reversal"
    assert result == width_check._challenge(tmp_path, "pin", m, rows, "public")


def test_supplemental_exact_repair(tmp_path):
    from scripts.cross_response import controls, width_check

    model, rows, _ = controls.fixture(0.0)
    result = width_check._challenge(tmp_path, "pin", model, rows, "public")
    assert result["status"] == "experimental_repair"
    assert result["choice"]["exact"]["passed"]
    assert result["choice"]["audit"]["max_abs_change"]["indicator"] == 0.0
    assert result == width_check._challenge(tmp_path, "pin", model, rows, "public")
