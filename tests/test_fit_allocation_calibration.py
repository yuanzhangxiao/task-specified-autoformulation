"""Exclude related observations as one unit."""

import numpy as np

from scripts.fit_allocation import calibrate as c
from scripts.fit_allocation import lattice as t


def test_policy_without_one_system():
    def sample(r):
        k = np.arange(t.ACTIONS**t.ROUNDS) % t.ACTIONS
        return t.World(
            tuple(np.zeros(t.ACTIONS**i, dtype=np.uint8) for i in range(t.ROUNDS)),
            abs(k - r),
            np.empty(0),
        )

    prior = [("g1", sample(2)), ("g1", sample(2)), ("g2", sample(6))]
    alone = c.plan_without(prior, "g1")
    assert alone == c.plan_without(prior[2:], "unused")
    assert alone["systems"] == 1
    assert alone["fixed"]["policy"] == {"split": 24}
    assert c.plan_without(prior, "g2")["fixed"]["policy"] == {"split": 20}


def test_sensor_groups():
    x = np.arange(12.0).reshape(2, 2, 3)
    assert c.group(x) == c.group(x.copy(order="F"))
    assert c.group(x) != c.group(x.reshape(2, 3, 2))
    assert c.group(x) != c.group(x + 1)
