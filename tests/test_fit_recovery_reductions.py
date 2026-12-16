"""Training-only certificates for inert gains in constructed equations."""

import numpy as np
import pytest

from autoformalism.expressions.diagnostics import ModelValidationError
from autoformalism.research.fit_recovery_reductions import inactive
from autoformalism.research.staged_fit_search import Search
from tests.test_staged_fitting import _example


def _engine(term, *, level=1.0, auxiliary=True, last=None, initializer=False):
    contract, spec, rows = _example()
    if auxiliary:
        contract["external_inputs"].remove("v")
        contract["auxiliaries"].append("v")
    for row in rows:
        row["inputs"]["v"] = [level] * len(row["time"])
        if auxiliary:
            row["auxiliaries"]["v"] = row["inputs"].pop("v")
    if last is not None:
        rows[-1]["auxiliaries" if auxiliary else "inputs"]["v"][-1] = last
    spec["formula"]["equations"]["y"] = f"a*d + b*u + {term}"
    if initializer:
        spec["graph"]["initializers"]["y"] = {"mode": "shared"}
        spec["formula"]["initializers"] = {"y": "c"}
    return Search(contract, spec, rows, {"unused_inputs": [], "fixed": {}}, seed=0)


@pytest.mark.parametrize(
    ("term", "level", "auxiliary"),
    [
        ("c*v", 0.0, False),
        ("c*(v-1.0)", 1.0, True),
        ("((v-(-7))/-3)*c", -7.0, False),
        ("(v-1)*c + c*((v-1)/2)", 1.0, True),
    ],
)
def test_only_certified_gains_leave_all_states_unchanged(term, level, auxiliary):
    engine = _engine(term, level=level, auxiliary=auxiliary)
    proof = inactive(engine)
    assert set(proof) == {"c"}
    assert f"v = {level}" in proof["c"]
    # The input u has a single nonzero knot in the last event. Preserve b.
    assert engine.free.all()
    changed = engine.vector(engine.formula["parameters"] | {"c": 1000})
    baseline = engine.model.run(engine.records, engine.start)
    altered = engine.model.run(engine.records, changed)
    for before, after in zip(baseline, altered, strict=True):
        for x, y in zip(before, after, strict=True):
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize(
    "term",
    [
        "c*v",
        "c*(v-2.0)",
        "c*(v-1) + c*u",
        "c*(v-1) + c",
        "c*((v-1)/b)",
        "(1/c)*(v-1)",
    ],
)
def test_no_reduction_for_live_shared_or_domain_sensitive_terms(term):
    assert inactive(_engine(term)) == {}


def test_no_reduction_for_initializer_or_a_single_tiny_departure():
    assert inactive(_engine("c*(v-1)", initializer=True)) == {}
    assert inactive(_engine("c*(v-1)", last=np.nextafter(1.0, 2.0))) == {}


def test_generated_state_is_not_a_forcing_even_with_flat_observations():
    contract, spec, rows = _example()
    for row in rows:
        row["targets"]["y"] = [3.0] * len(row["time"])
    spec["graph"]["sources"]["y"].append("y")
    spec["formula"]["equations"]["y"] = "a*d + b*u + c*(y-3) + v"
    engine = Search(contract, spec, rows, {"unused_inputs": [], "fixed": {}}, seed=0)
    assert inactive(engine) == {}


def test_certificate_fails_closed_on_invalid_formula_or_split():
    engine = _engine("c*(v-1)")
    engine.formula["equations"]["y"] = "c*((v-1)/0)"
    assert inactive(engine) == {}
    engine.formula["equations"]["y"] = "c*v.__class__"
    with pytest.raises(ModelValidationError):
        inactive(engine)
    engine.rows = [engine.rows[0].model_copy(update={"trajectory_id": "foreign_0"})]
    with pytest.raises(ValueError, match="training"):
        inactive(engine)
