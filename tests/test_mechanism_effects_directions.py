"""No signed path assertion without a signed domain and derivative rule."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.feedback_paths import graph, integrate
from scripts.feedback_paths.questions import FUNCTIONS
from scripts.mechanism_effects import directions as d
from scripts.mechanism_effects.walks import BOTH, EMPTY, NEG, POS
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_integrate import fixture
from tests.test_mechanism_effects_variations import linear
from tests.test_process_evidence_coordinates import varying


def test_domain_closure_propagates_loss_of_nonnegativity_in_a_chain():
    f = graph.Flow
    m = graph.Model(
        ("zero", "stock"),
        (
            f(("+z1",), "level", ("u1",)),
            f(("-z1", "+z2"), "level", ("z1",)),
            f(("-z2", "+y1"), "level", ("z2",)),
            f(("-y1",), "level", ("y1",)),
        ),
    )
    a = {"u1": POS, "z1": EMPTY, "z2": POS, "y1": POS}
    assert d.invariant(m, [1] * 4, a) == a | {"z1": POS}
    assert set(d.invariant(m, [1] * 4, a | {"u1": BOTH}).values()) == {BOTH}
    assert d.invariant(m, [-1, 1, 1, 1], a)["z1"] == NEG


def test_factor_zeros_products_and_inhibition():
    f = graph.Flow(("-y1",), "inhibit", ("y1", "y1", "z1"))
    assert d.factor(f, {"y1": EMPTY, "z1": POS}) == EMPTY
    assert d.factor(f, {"y1": POS, "z1": POS}, "y1") == BOTH
    assert d.factor(f, {"y1": POS, "z1": POS}, "z1") == POS
    assert d.factor(replace(f, factors=("y1",)), {"y1": EMPTY}) == POS
    assert d.factor(replace(f, factors=("y1",)), {"y1": EMPTY}, "y1") == EMPTY
    assert d.factor(graph.Flow(("+y1",), "level", ()), {}) == POS


@pytest.mark.parametrize("form", FUNCTIONS)
def test_product_rule_encloses_partial_on_reference_paths(form):
    f, data, p = fixture(form)
    bounds = d.field_bounds(brief(), data.mesh, f.model, p)
    x, _ = integrate.Integrator(f, data.mesh, 4).run(p)
    slopes = f.slopes(x, data.mesh.batch.right, p)
    for i, src in enumerate((*f.states, *f.supplied)):
        for j, t in enumerate(f.states):
            assert d._range(slopes[j, i]) <= bounds.slopes.get((t, src), EMPTY)
    if f.widths:
        p[next(iter(f.widths.values()))] = 0.0
        with pytest.raises(ValueError):
            d.field_bounds(brief(), data.mesh, f.model, p)


def test_closed_cycle_and_direct_channels_are_distinct():
    s = linear([0.0, 1.0], [-1.0, 0], [1.0, 0], [[-1, 0], [1, -1]])
    rows = d.algebraic_tests(s)
    assert rows["a", "a"]["kernel"]["global"] == "nonpositive"
    assert rows["v", "a"]["kernel"]["global"] == "nonnegative"
    assert rows["v", "a"]["constant_direct"] == 1
    f, z, p = fixture("level")
    bounds = d.field_bounds(brief(), z.mesh, f.model, p)
    assert bounds.path("u1", "y1")["direct"] == "zero"


def test_algebraic_rate_and_instantaneous_level_have_opposite_signs():
    b, _, _ = varying()
    link = d.coordinates.Link("odds", "log", "mixed", 2.0, "u1", "y1")
    p = np.ones(len(link.names))
    p[2] = -0.7
    assert d.observation_bounds(b, link, p).path("u1", "y1") == {
        "direct": "negative",
        "memory": "positive",
    }
