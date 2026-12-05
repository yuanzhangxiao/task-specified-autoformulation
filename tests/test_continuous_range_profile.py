"""Matched continuous-profile budgets, coordinate integrity and sealed replay."""

from itertools import product

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_continuous_range_profile as pilot


def system():
    pairs = [list(p) for p in product([-2.0, -1.5, -1.0, -0.5], [0.5, 1.0, 1.5, 2.0])]

    def loss(pair):
        return float(np.linalg.norm(np.log(np.abs(pair)) - np.log([1.15, 1.22])) ** 2)

    outcomes = {
        f"00/{i:03}/1-8": {
            "fraction": pilot.FRACTION,
            "lost_features": [],
            "fit_nmse": loss(p),
            "reversed": True,
        }
        for i, p in enumerate(pairs)
    }
    return {"pairs": pairs, "term_index": 0, "term": ["x", "x"]}, outcomes, loss


def test_both_arms_share_starts_and_budget_but_can_visit_off_grid_rates():
    grid, outcomes, loss = system()
    pairs = grid["pairs"]
    design = pilot.rate_design(grid, outcomes, 8)
    seen = set()

    def evaluate(pair):
        seen.add(pair)
        return {
            "status": "verified",
            "fit_nmse": loss(pair),
            "eligible": True,
            "id": str(pair),
        }

    traces, opt = pilot.optimize(pairs, design, evaluate)
    base, new = (
        pilot.describe(traces[a], set(map(tuple, pairs)))
        for a in ("grid", "continuous")
    )
    assert base["requests"] == new["requests"] == 16
    assert base["off_grid_unique"] == 0 and new["off_grid_unique"] > 0
    assert new["best_verified"]["fit_nmse"] < base["best_verified"]["fit_nmse"]
    assert {tuple(row["rates"]) for row in traces["continuous"]} <= seen
    assert [
        traces["continuous"][i]["rates"] for i in (0, opt[0]["requests"])
    ] == design["starts"]
    assert len(set(design["grid_indices"])) == 16
    for r in traces["continuous"]:
        for v, (lo, hi) in zip(r["rates"], design["bounds"], strict=True):
            assert lo <= v <= hi


def test_infeasible_probes_and_absent_or_malformed_seeds():
    grid, outcomes, _ = system()
    assert pilot.rate_design(grid, {}, 4) is None
    design = pilot.rate_design(grid, outcomes, 4)
    traces, _ = pilot.optimize(
        grid["pairs"], design, lambda p: {"status": "unresolved"}
    )
    info = pilot.describe(traces["continuous"], set(map(tuple, grid["pairs"])))
    assert (
        not info["eligible"] and info["best_verified"] is None and info["requests"] == 8
    )
    with pytest.raises(ValueError, match="distinct"):
        pilot.rate_design(grid | {"pairs": grid["pairs"] * 2}, outcomes, 4)
    with pytest.raises(ValueError, match="budget"):
        pilot.rate_design(grid, outcomes, 10)


def test_sealed_rate_lineage_and_no_fit_when_fitting_seeds_absent(
    tmp_path, monkeypatch
):
    public, history, source, ref, out = (
        tmp_path / k for k in ("public", "history", "source", "ref", "result")
    )
    ancestor = {"artifact_sha256": "f-source", "public_train_sha256": "train"}
    run = pilot.local
    monkeypatch.setattr(run.prior, "_verify_sources", lambda *a: (ancestor, {}))
    saved = sealed_write(
        source / "even/fitting.json",
        {"plan": "f-source", "group": {"events": ["train_1"]}},
    )
    old = sealed_write(
        ref / "plan.json",
        {
            "protocol": "local-endpoint-rate-search-1",
            "source": "f-source",
            "train_sha256": "train",
            "code": run._code(run.refine, run.ceiling, run.old, run.ep, run.prior, run),
        },
    )
    roster = sealed_write(
        ref / "even/roster.json",
        {
            "plan": old["artifact_sha256"],
            "source": saved["artifact_sha256"],
            "events": ["train_1"],
            "grid": None,
        },
    )
    sealed_write(
        ref / "even/search.json", {"roster": roster["artifact_sha256"], "outcomes": {}}
    )

    def forbidden(*args, **kwargs):
        pytest.fail("an inactive group loaded forecast data")

    monkeypatch.setattr(run.paths.prior.fixed.pilot, "load_rows", forbidden)
    args = (out, public, history, source, ref)
    result = pilot.experiment(*args)
    assert result["status"] == "no_fitting_starts"
    assert pilot.experiment(*args, replay=True) == result
    assert sealed_read(out / "plan.json")["group"] == "even"
    (ref / "even/search.json").unlink()
    sealed_write(ref / "even/search.json", {"roster": "different", "outcomes": {}})
    with pytest.raises(ValueError, match="roster"):
        pilot.experiment(*args)
