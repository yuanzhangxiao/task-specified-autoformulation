"""Check a full-horizon interval search, including empty parameter vectors."""

import numpy as np
import pytest

from scripts.run_nonlinear_boxes import refine


class Toy:
    def lower(self, a, b):
        # One unrestricted predictor x for the incompatible observations 1, -1.
        return float(
            np.mean(
                np.maximum(
                    0, np.maximum(a[0] - np.array([1, -1]), np.array([1, -1]) - b[0])
                )
                ** 2
            )
        )


def test_refinement_converges_without_discarding_a_boundary_optimum():
    root = np.array([1.0])
    history = refine(Toy(), -root, root, 513)
    assert history[0] == 0
    assert np.all(np.diff(history) >= 0)
    assert 0.999 <= history[-1] <= 1
    with pytest.raises(ValueError):
        refine(Toy(), -root, root, 0)
    assert refine(Toy(), root, root, 9) == [2]
