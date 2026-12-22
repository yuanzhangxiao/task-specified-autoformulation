"""Single-policy controls use a generic model and never compare competing arms."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from scripts.coupled_revision import numeric
from scripts.feature_revision import fit
from scripts.feature_revision import one_pass as p
from scripts.protected_rehearsal import search
from tests.test_protected_rehearsal_nominate import example


def test_recurring_height_or_endpoint_miss_needs_only_a_refit(tmp_path, monkeypatch):
    study, grid, proof, _, _ = example()
    model = study.team.initial()
    model["point"][0] *= 1.4
    obs = numeric.replay(study.team, model, 4).y
    chunks = np.split(obs, len(study.rows))
    for r, y in zip(study.rows, chunks, strict=True):
        r["targets"] = {"height": y[:, 0].tolist()}
    study = replace(
        study,
        observations=chunks,
        sd=obs.std(axis=0),
        scales={"height": float(obs.std())},
    )
    base = search.origin(study, grid) | {"target": None, "route": None}
    check, coarse = fit.replay(study, base["model"], grid)
    args = (study, proof, base, [check["report"]], coarse, grid, tmp_path)
    pick, rank, cost = p._choose(*args, "origin")
    assert cost["fits"] == cost["groups"] == 2
    assert all(s.endswith("-refit") for s in cost["slots"])
    assert pick["mode"] == "refit" and pick["gains"]["focal"] >= 1
    assert cost["calls"] <= 2 * 36 and len(rank["groups"]) == 3

    def rejected(*args, **kwargs):
        pytest.fail("The cache should handle every job")

    monkeypatch.setattr(fit, "attempt", rejected)
    assert p._choose(*args, "origin") == (pick, rank, cost)
    with pytest.raises(ValueError, match="plan"):
        p._choose(*args, "changed")


def test_isolated_defects_do_not_rank_or_fit(tmp_path):
    s, grid, proof, base, _ = example()
    check, coarse = fit.replay(s, base["model"], grid)
    win, rank, cost = p._choose(
        s, proof, base, [check["report"]], coarse, grid, tmp_path, "k"
    )
    assert win is rank is None and cost["calls"] == cost["fits"] == 0
    assert not list(tmp_path.iterdir())
    assert p._revision(None, None, {}, [], tmp_path, "key", False)["result"] is None


def test_ordered_comparisons_leave_original_reports_untouched():
    study, *_ = example()
    s = p.Ordered.of(study)
    ids = [r["trajectory_id"] for r in study.rows]
    sample = {"off": ids[0], "target": "height", "start": 5}
    pairs = [sample | {"on": x} for x in ids[:0:-1]]
    raw = {"contrasts": {"pairs": pairs}}
    saved = deepcopy(raw)
    assert s.ordered(raw)["contrasts"]["pairs"] == list(reversed(pairs))
    assert raw == saved
    s.rows = [s.rows[0], *s.rows]
    with pytest.raises(ValueError, match="Ambiguous"):
        s.ordered(raw)


def test_change_needs_second_event_support_on_both_grids():
    verified = {"fine": {"supported": True}, "check": {"supported": True}}
    for mode in ("term", "route"):
        assert p._accept(mode, verified)
        for key in verified:
            assert not p._accept(mode, verified | {key: {"supported": False}})
    assert p._accept("refit", {})
    with pytest.raises(ValueError, match="workers"):
        p.run_one(None, None, None, 0, False)
