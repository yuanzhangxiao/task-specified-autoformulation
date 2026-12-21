"""The resource contract is independent of variable names and formula quality."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.curve_families import arity
from scripts.equal_expansion import menus

CLUE = {"status": "estimated", "direction": [1.0, -0.4], "one_direction": 0.7}
SUGGESTED = ["sin(X-Y)", "X+Y", "Y**3*tanh(X)"]


def schema(*keys):
    return {k: {"text": f"tanh({k})"} for k in keys}


@pytest.mark.parametrize("forms", [[], ["X", "X*Y", "X-X"], SUGGESTED])
def test_budget_aliases_and_reserve(forms):
    slots = schema("q", "r")
    options = menus.portfolio(slots, CLUE, forms, blocks=32)
    wide = options["wide"]
    assert len(wide) == 48
    assert menus.charge(len(wide), 2) == 34107
    assert menus.cost(60) == 36051
    assert len(options["deterministic"]) == 192
    for method in menus.METHODS:
        added = options[method]
        unit = arity._probes(list(slots), wide + added)
        unit /= np.linalg.norm(unit, axis=1)[:, None]
        assert np.max(np.abs(np.tril(unit @ unit.T, -1))) < 1 - 1e-11
    assert options["combined"][:6] == options["20b"][:6]
    assert all(o["source"] != "20b" for o in options["combined"][6:])
    assert (
        options["deterministic"][:12]
        == menus.portfolio(slots, CLUE, [])["deterministic"]
    )
    if forms != SUGGESTED:
        assert all(o["source"] == "reserve" for o in options["20b"])


def test_rename_and_overlap():
    def options(names):
        panel = menus.portfolio(schema(*names), CLUE, menus.geometry.fixed(CLUE))
        assert panel["combined"][6:] == panel["deterministic"][6:]
        assert len(panel["20b"]) == len(panel["combined"]) == 12
        data = deepcopy(panel)
        for items in data.values():
            for row in items:
                del row["expression"]
                row["arguments"] = [names.index(s) for s in row["arguments"]]
        return data

    assert options(("a", "b")) == options(("zed", "alpha"))
    with pytest.raises(ValueError):
        menus.portfolio(schema("a", "b"), CLUE, ["danger(X)"])
    with pytest.raises(ValueError):
        menus.portfolio(schema("a"), CLUE, [])
    with pytest.raises(ValueError):
        menus.portfolio(schema("a", "b"), CLUE, ["X"] * 4)
