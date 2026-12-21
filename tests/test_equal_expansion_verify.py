"""Check the alternate solver and decline nonlinear dependence on the target."""

import numpy as np
import pytest

from scripts.curve_families import positive
from scripts.equal_expansion import verify


def test_only_forcing_and_initial_value_enter_the_solution():
    rows, _ = positive.simulate("linear", 52, 3)
    law = {"equations": {"y": "0.12+0.35*u-0.31*v-0.45*y"}, "parameters": {}}
    curves = verify.integrate(law, rows, 0.45)
    np.testing.assert_allclose(
        curves, np.asarray([r["targets"]["y"] for r in rows]), atol=1e-12
    )
    rows[0]["targets"]["y"][8] += 1e6
    np.testing.assert_array_equal(verify.integrate(law, rows, 0.45), curves)
    with pytest.raises(ValueError, match="decay"):
        verify.integrate(law, rows, 0.01)
    with pytest.raises(ValueError, match="restricted"):
        verify.integrate(
            {"equations": {"y": "log(u)-0.45*y"}, "parameters": {}}, rows, 0.45
        )
