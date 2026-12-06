"""Check exact input activation, fitting-only nomination, and the no-edit case."""

import numpy as np
import pytest

from autoformalism.research import isolated_input_nomination as edit
from tests.test_witness_memory_product import pulse_case
from tests.test_witness_quadratic_fit import model


def test_cross_product_can_be_active_between_zero_knot_products():
    knots = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert edit.active_on_intervals(knots, [0, 1], [0, 0])
    knots = np.insert(knots, 1, [0, 0], axis=0)
    assert not edit.active_on_intervals(knots, [0, 1], [0, 0])


def test_nominates_the_known_direct_product_and_skips_active_interventions():
    old, rows, term = pulse_case()
    old.update(gain=0.0, latent_initial=0.0)
    scalar = model()
    scalar["terms"].append({"kind": "level", "channels": ["v"], "coefficient": 1.0})
    square = {"inputs": ["v", "v"], "centers": [0.0, 0.0]}
    for row in rows:
        t, supplied = row["time"], row["supplied"]
        x = np.column_stack([supplied[n] for n in old["names"]])
        y = edit.product.forecast(old, t, 2.0, supplied)
        y += edit.product.direct._product_column(t, x, -0.8, old["names"], square)
        row["targets"]["y"] = y
    p = edit.product.prepare(scalar, rows, [], [], driver="v")
    found = edit.nominate(p, old, scalar, -0.8, 0.8, term)
    assert found["selected"] == square
    assert found["events"] == ["train_1"]
    assert found["candidates"][0]["gain"] == pytest.approx(1.0)
    assert found["event_evidence"]["train_3"]["previous_forcing_active"]
    assert found["candidates"][1]["projected_nmse_decrease"] == 0
    no_change = edit.nominate(p, old, old, -0.8, 0.8, term)
    assert no_change["selected"] is None and no_change["events"] == []
    with pytest.raises(ValueError, match="Feedback"):
        edit.nominate(p, old, scalar, -0.7, 0.8, term)
    p.events["val_000"] = p.events["train_1"]
    with pytest.raises(ValueError, match="training"):
        edit.nominate(p, old, scalar, -0.8, 0.8, term)
