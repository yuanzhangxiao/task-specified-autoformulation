"""Independent numerical checks of the held-back equation sampler."""

from collections import Counter

import numpy as np
import pytest

from scripts.curve_families import arity, grammar
from scripts.equal_expansion import panel


def test_new_panel_is_reproducible_and_blind():
    laws = panel.draw()
    panel.draw.cache_clear()
    assert laws == panel.draw()
    assert len(laws) == panel.N == 72
    assert set(Counter((law.group, law.scale) for law in laws).values()) == {12}
    a = panel.previous()
    x, y = panel.coordinates()
    for law in laws:
        z = law.value(x, y)
        assert law.value(0.0, 0.0) == pytest.approx(0.0)
        assert np.linalg.norm(z - law.value(x, 0) - law.value(0, y)) > 1e-9
        assert np.max(np.abs(a @ (z / np.linalg.norm(z)))) < 1 - 1e-10
        extra = np.array(
            [law.value(u, v, s) for u, v in ((x, y), (y, x)) for s in (1, 3)]
        )
        a = np.vstack([a, panel._unit(extra)])
        if law.group == "outside":
            with pytest.raises(ValueError):
                grammar.compile_shape(law.label())
        else:
            binding = {
                "arguments": ["u", "v"],
                "family": law.label(),
                "scale": law.scale,
            }
            canonical = arity._probes(["u", "v"], [binding])[0]
            np.testing.assert_allclose(canonical * law.gain, z, rtol=1e-10, atol=1e-11)


def test_integrator_and_blinded_rows():
    law = panel.Law("outside", 3, "atan", "gaussian", "square", "*")
    first = panel.simulate(law, 88, 2)
    distinct = panel.simulate(law, 89, 2)
    higher = panel.simulate(law, 88, 2, 64)
    for a, b, c in zip(first, distinct, higher, strict=True):
        assert law.label() not in str(a)
        assert a["inputs"] != b["inputs"]
        assert a["targets"]["y"][0] == 0
        np.testing.assert_allclose(a["targets"]["y"], c["targets"]["y"], atol=1e-13)
