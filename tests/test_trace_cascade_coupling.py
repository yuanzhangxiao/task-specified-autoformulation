"""Intervention and feedback isolation for the D-33 training diagnostic."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import trace_cascade_coupling as t
from tests.test_response_memory import _case


def fixture():
    (_, item, rows), _ = _case()
    spec = item["spec"]
    g, f = spec["graph"], spec["formula"]
    g["variable_types"]["U"] = "algebraic"
    g["sources"].update(Gp=["meal", "autoM0"], U=["Gp", "autoM0", "Uii"])
    f["equations"].update(
        Gp="meal-auto0b3*autoM0",
        U="Uii+auto2b0*autoM0+auto2b2*Gp",
        autoM0="autoM0r*((I-3)/2-autoM0)",
    )
    f["parameters"].update(auto0b3=0.25, auto2b0=0.33, auto2b2=0.22, autoM0r=0.2)
    for row in rows:
        row["targets"]["U"] = [6.0, 7.0, 8.0]
        row["auxiliaries"]["Uii"] = [1.0, 1.0, 1.0]
    return spec, t.tf._rows(rows, "train")


def test_swaps_isolate_feedback_and_measure_contributions():
    spec, rows = fixture()
    saved = deepcopy(spec)
    g, f, blocks = t.parallel(spec)
    assert spec == saved
    old = spec["formula"]["parameters"]
    new = old | {"auto0b3": 0.4}
    engine = t.tf._Rollout(
        g, f, ["parallelGp", "I", "parallelU", "parallelM", "Gp", "U", "autoM0"], 4
    )
    records = [engine.record(row) for row in rows]

    def simulate(code, coupled=False):
        x = t.vector(engine.parameters, blocks, (old, new), code, coupled)
        return x, np.stack([y for y, _ in engine.run(records, x)])

    _, base = simulate("0000")
    x, fixed = simulate("0010")
    _, coupled = simulate("0010", True)
    np.testing.assert_allclose(base[:, [0, 2, 3]], base[:, 4:])
    np.testing.assert_allclose(coupled[:, [0, 2, 3]], coupled[:, 4:])
    np.testing.assert_allclose(base[:, [1, 3, 4, 5, 6]], fixed[:, [1, 3, 4, 5, 6]])
    assert np.all(fixed[:, 0, -1] < base[:, 0, -1])
    assert np.all(coupled[:, 1, -1] < fixed[:, 1, -1])
    parts = t.terminal_parts(engine, records, x, rows, fixed)["train_0"]
    assert parts["U_from_Gp"] == pytest.approx(0.22 * fixed[0, 0, -1])
    assert parts["U_from_memory"] == pytest.approx(0.33 * fixed[0, 3, -1])
    assert parts["U_rest"] == pytest.approx(1.0)
    assert parts["Gp_from_memory"] < 0.0


def test_score_excludes_initial_observation():
    _, rows = fixture()
    values = np.array(
        [[r.targets[k] for k in (*t.TARGETS, "Gp")] for r in rows], dtype=float
    )
    values[:, 0, 0] += 100.0
    values[0, 0, 1] += 2.0
    result = t.score(rows, values, dict.fromkeys(t.TARGETS, 2.0))
    assert result["per_target"] == {"Gp": 0.25, "U": 0.0, "I": 0.0}
    assert result["minimum_U_minus_Uii"] == 5.0
    values[0, 0, 1] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        t.score(rows, values, dict.fromkeys(t.TARGETS, 2.0))


def test_reject_coupled_parameters_and_invalid_hybrids():
    spec, _ = fixture()
    f = spec["formula"]
    f["parameters"]["parallelGp"] = 0.25
    with pytest.raises(ValueError, match="collision"):
        t.parallel(spec)
    del f["parameters"]["parallelGp"]
    f["equations"]["I"] += "+auto0b3*Gp"
    with pytest.raises(ValueError, match="separate"):
        t.parallel(spec)
    with pytest.raises(ValueError, match="switch"):
        t.vector([], {}, (), "0002", False)
