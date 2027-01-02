from dataclasses import asdict

import numpy as np
import pytest

from scripts.feedback_paths import integrate
from scripts.graph_completion import offers
from scripts.guarded_completion import gram
from scripts.information_revision.intervals import Intervals
from scripts.joint_admission import features, fit
from scripts.joint_admission import objective_audit as audit
from tests.test_graph_completion_numeric import artificial


def test_counterfactual_cost_is_on_identical_fit_mesh_and_bounds():
    problem, _, point = artificial(repeated=True)
    t = problem.data
    a, blocks, _ = gram.proposal(t, point | {"source": "prior"})
    f = offers.check_flow(t, a)
    c = gram.Map.make(t, f, a, blocks)
    kernel = integrate.Integrator(f, t.data.mesh, integrate.CHECK, tangent=True)
    weights = features.Waves(Intervals(t))
    limits = fit.Reference(1e-6, (1e-7,), 0.01, 1e-7)
    x = c.image(c.x)[0]
    values = audit.scores(t, weights, asdict(limits), f, kernel, x.tolist())
    for name in fit.LOSSES:
        obj = fit.Objective(t, f, kernel.run, weights, limits, name)
        obj.evaluate(x)
        assert values[name] == pytest.approx(obj.points[0].loss, rel=1e-11)
    assert values["joint"] > values["levels"]
    assert all(values[k + "_penalty"] > 0 for k in ("mean", "output", "shape", "event"))
    assert audit.better(1.0, 1.3)
    assert not audit.better(0.2, 0.2 + 1e-15)
    assert audit.better(None, 0.3) is None
    with pytest.raises(ValueError):
        audit.better(0.0, np.nan)
