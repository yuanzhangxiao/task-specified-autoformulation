from itertools import combinations

import numpy as np
import pytest

from scripts.mechanism_integration.twins import controls
from scripts.model_discovery import contrast_design as cd
from scripts.model_discovery.comparisons import Pair


def package(x):
    flat = x.ravel()
    return cd.intervals(flat, flat, [x.shape[1]] * len(x))


def test_compare_with_exhaustive_choice():
    rng = np.random.default_rng(20)
    pairs = [Pair(i, j, "d") for i, j in combinations(range(4), 2)]
    for _ in range(75):
        a, b = rng.normal(size=(2, 4, 6))
        x, y = map(package, (a, b))
        plan = cd.design(x, y, pairs)
        ls = np.concatenate([cd.gaps(x, p) for p in pairs])
        rs = np.concatenate([cd.gaps(y, p) for p in pairs])
        scores = [
            min(abs(ls[i]), abs(ls[j]), abs(rs[i]), abs(rs[j]))
            for i, j in combinations(range(len(ls)), 2)
            if ls[i] * ls[j] * rs[i] * rs[j] < 0
        ]
        if not scores:
            assert plan["status"] == "no_separation"
            continue
        assert plan["guaranteed_score_under_bands"] == max(scores)
        for i, w in enumerate((a, b)):
            obs = cd.evaluate(plan, -2 * w + 1)
            assert obs["compatible_signs"] == i
            assert obs["radius"] > 0


def test_observational_twins():
    twin = controls()
    a, b = (np.array(twin[k]) for k in ("fast", "slow"))
    pairs = [Pair(i, j, "u") for i, j in combinations(range(len(a)), 2)]
    plan = cd.design(package(a), package(b), pairs)
    assert cd.evaluate(plan, a)["compatible_signs"] == 0
    assert cd.evaluate(plan, b)["compatible_signs"] == 1
    assert cd.evaluate(plan, np.ones_like(a))["status"] == "tied_observations"
    assert (
        cd.design(package(a), package(-4 * a + 5), pairs)["status"] == "no_separation"
    )
    assert cd.design(package(a), package(b), [])["status"] == "no_matched_commands"


def test_inconsistent_mesh_and_overlap():
    with pytest.raises(ValueError, match="aligned"):
        cd.intervals([1], [2], [2])
    with pytest.raises(ValueError, match="Invalid"):
        cd.design([], [], [Pair(-1, 0, "bad")])
    x = cd.intervals([0, 1, 1, 2], [1, 2, 0, 1], [2, 2])
    assert list(cd.gaps(x, Pair(0, 1, "a"))) == [0, 0]
