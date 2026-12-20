"""Strict split replication using synthetic public roles and sustained segments."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.staged_topology import content_hash
from scripts.orion_grouped import cold, design
from scripts.orion_nested import blocks, scratch


def sample(anchor=False):
    t = np.linspace(0, 10, 61)
    data = []
    levels = [0.31, -1.0, 0.45, 0.45, 0.75, 1.32, -0.65]
    for i, a in enumerate(([0.0] if anchor else []) + levels):
        u = a * np.clip(t - 1, 0, 1)
        data.append(
            {
                "trajectory_id": f"train_{i:03d}",
                "inputs": {"wire": u.tolist()},
                "targets": {"dial": (np.sin(t * 3) + i * 0.1 + u * 0.2).tolist()},
                "time": t.tolist(),
                "auxiliaries": {},
                "covariates": {},
            }
        )
    return data


def test_anchors_preserve_original_unchanged():
    rows = sample(True)
    assert design.design(rows) == scratch.design(rows)
    assert design.evidence(rows) == "whole"
    assert cold.scope("unrecognized", rows)[0].keys() == {"excluded"}


def test_changing_only_no_artificial_anchor():
    rows = sample()
    plan, work = design.design(rows)
    assert plan["anchors"] == [] and len(work) == 3
    assert any(g["indices"] == [2, 3] for b in plan["blocks"] for g in b)
    assert sorted(j for b in plan["blocks"] for g in b for j in g["indices"]) == list(
        range(len(rows))
    )
    for key, b in zip(plan["problems"], plan["blocks"], strict=True):
        fit = work[key]
        assert design.evidence(fit) == "segment"
        assert fit == blocks.problem(blocks.complement(rows, b))
        modified = deepcopy(rows)
        for group in b:
            for i in group["indices"]:
                modified[i]["targets"]["dial"] = [0.0] * 61
        assert design.design(modified)[0]["blocks"] == plan["blocks"]
        assert design.design(modified)[1][key] == fit
    with pytest.raises(ValueError, match="three"):
        design.design(rows[:2])


def test_units_and_reflection():
    first = sample()
    other = deepcopy(first)
    for r in other:
        r["time"] = [2 * x + 4 for x in r["time"]]
        r["inputs"] = {"another": [2 - 8 * x for x in r["inputs"]["wire"]]}
        r["targets"] = {"sensor": [-x for x in r["targets"]["dial"]]}
    assert design.design(first)[0]["blocks"] == design.design(other)[0]["blocks"]


def test_witness_checked_per_complement():
    rows = sample()
    for r in rows[1:]:
        r["targets"]["dial"] = r["time"]
    assert design.evidence(rows) == "segment"
    with pytest.raises(ValueError, match="inner complement"):
        design.design(rows)
    with pytest.raises(ValueError, match="worker"):
        cold.fit(None, {}, 3)


@pytest.fixture
def fast(monkeypatch):
    pytest.importorskip("casadi")
    from scripts.orion_cycles import search as cycle
    from scripts.orion_stability import search as cubic

    for module in (cycle, cubic):
        monkeypatch.setattr(module, "PATHS", module.PATHS[:1])
        monkeypatch.setattr(module, "STRENGTH", (0.0,))
        monkeypatch.setattr(module, "HORIZON", (1.0,))
        for k in ("CAP", "POLISH", "FINAL"):
            monkeypatch.setattr(module, k, 2)
    monkeypatch.setattr(cubic, "EXPAND", 2)


@pytest.mark.parametrize("anchor", [True, False])
def test_verified_resume_and_alteration(tmp_path, fast, anchor):
    rows = sample(anchor)
    key = content_hash(rows)
    result = cold.fit(tmp_path, {key: rows}, 1)
    assert result == cold.fit(tmp_path, {key: rows}, 1)
    for family in cold.KINDS:
        p = tmp_path / key / family
        assert cold.read(p, rows, family)["receipt"] == result[key][family]
        with pytest.raises(ValueError):
            cold.read(p, rows[:-1], family)
        (p / "path-0-0.json").write_bytes((p / "plan.json").read_bytes())
        with pytest.raises((ValueError, KeyError)):
            cold.read(p, rows, family)
