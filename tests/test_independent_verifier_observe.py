"""A missing reading is never evidence that a candidate recovered or failed."""

from dataclasses import asdict

import numpy as np
import pytest

from scripts.effect_verifier import library
from scripts.independent_verifier import observe, requirements, training, transfer
from tests.test_feedback_paths_fit import oscillator
from tests.test_independent_verifier_selection import B, contract
from tests.test_independent_verifier_training import thin


def test_dense_and_masked_evidence_code_agree_on_a_full_grid():
    rows, model = oscillator()
    t = training.Training.prepare(B, rows)
    record = {
        "result": training.sparse_fit(t, model, 0),
        "option": {"model": asdict(model)},
    }
    m, c = observe.assemble(t, record, set())
    replay, cost = observe.sparse(t, record, set())
    assert library.witness(m) == library.witness(replay)
    assert c == cost
    record["result"]["loss"] += 1
    with pytest.raises(ValueError, match="loss"):
        observe.sparse(t, record, set())


def test_unobserved_corners_cannot_be_used_in_a_return_test():
    rows, _ = oscillator()
    t = training.Training.prepare(B, thin(rows))
    x = np.zeros((2, len(t.measured)))
    assert observe.visible(t, x) == ([], [])
    for r in rows:
        r["inputs"]["drive"] = [1.0] * len(r["time"])
        r["auxiliaries"]["load"] = [2.0] * len(r["time"])
    t = training.Training.prepare(B, thin(rows))
    projection, curves = observe.visible(t, x)
    assert projection[0]["targets"] == thin(rows)[0]["targets"]
    assert len(curves[0]["position"]) == 101


def test_single_fit_is_graded_without_its_physical_names():
    rows, model = oscillator()
    t = training.Training.prepare(B, thin(rows))
    record = {
        "result": training.sparse_fit(t, model, 0),
        "option": {"model": asdict(model)},
    }
    spec = requirements.compile_scope(B, contract())
    outcome = transfer.one(t, spec, "example", record)
    assert outcome["loss"] < 1e-6
    assert outcome["cases"]["formal"]["grade"] == "supported"
    assert outcome["cases"]["effects"]["checks"][-1]["kind"] == "upstream"
