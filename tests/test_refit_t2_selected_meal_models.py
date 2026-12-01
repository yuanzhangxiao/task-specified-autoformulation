"""Exercise post-selection fitting and the training-event boundary."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import refit_t2_selected_meal_models as refit
from tests.test_t2_meal_response_capacity import small_events


def test_refit_cohort_keeps_omitted_events_out():
    ids = [f"train_{i:03}" for i in range(16)]
    panel = {"fit_ids": ids[:8], "selection_ids": ids[8:12], "assessment_ids": ids[12:]}
    assert refit.refit_ids(panel) == ids[:12]
    for invalid in ([ids[0], *ids[9:12]], ["validation_000", *ids[9:12]]):
        with pytest.raises(ValueError, match="distinct training"):
            refit.refit_ids(panel | {"selection_ids": invalid})


def test_refit_only_the_response_coefficients_on_more_events():
    rows, parent = small_events()
    model = refit.local.fit(parent, rows, 12)
    expanded = deepcopy(rows[1])
    expanded["trajectory_id"] = "train_c"
    expanded["targets"]["I"][35:70] += 12
    new = refit.weights_only(model, [*rows, expanded])
    assert new["fit_ids"] == ["train_a", "train_b", "train_c"]
    assert new["reference"] == model["reference"]
    for key in ("centers", "scale", "width"):
        np.testing.assert_array_equal(model[key], new[key])
    assert not np.allclose(model["alpha"], new["alpha"])
    assert refit.local.predict(new, expanded)["I"].min() > 0
    for bad in (
        [expanded],
        [*rows, rows[0]],
        [*rows, expanded | {"trajectory_id": "test_0"}],
    ):
        with pytest.raises(ValueError, match="superset"):
            refit.weights_only(model, bad)
