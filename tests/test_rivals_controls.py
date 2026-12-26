"""Structural labels, closed-form aliases and matched joint inference."""

import numpy as np
import pytest

from scripts.competing_hypotheses import controls, evaluation, simulation
from scripts.pathway_assessment import inference


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("observe", [True, False])
def test_same_truth_prior_and_prediction_aliases(direct, observe):
    d = controls.design(controlled=direct, measured=observe)
    masks = evaluation.panels(d)
    assert [int(m.sum()) for m in masks.values()] == [8, 12, 16]
    for mask in masks.values():
        w = evaluation.weights(d, mask)
        for v in d.labels.values():
            assert w[np.array(v)[mask]].sum() / w.sum() == pytest.approx(0.5)
    keys = {
        r.choice["slow"]: i
        for i, r in enumerate(d.roster)
        if r.choice["now"] == r.choice["port"] == "on"
    }
    b = d.bank[keys["serial"]]
    e = inference.compare(
        d.bank,
        [b.mu + b.loadings.sum(axis=1)],
        probabilities=np.ones(len(d.bank)),
        alpha=0.025,
    )
    group = next(g for g in e.aliases if keys["serial"] in g)
    assert (keys["parallel"] in group) == (not direct)
    assert (keys["supply"] in group) == (not observe)
    assert all(
        (name == "serial") == d.labels["delayed_loss"][idx]
        for name, idx in keys.items()
    )
    for mask in masks.values():
        temp = evaluation.restrict(e, mask, evaluation.weights(d, mask))
        np.testing.assert_allclose(np.exp(temp.log_mass).sum(axis=1), 1.0)
        assert np.array_equal(temp.survives, e.survives[:, mask])
        assert sorted(i for s in temp.aliases for i in s) == list(range(mask.sum()))
    with pytest.raises(ValueError):
        evaluation.restrict(e, masks["single"], np.ones(16))


def test_replacing_term_reverses_false_certainty_and_can_be_separated():
    for direct in (True, False):
        c = controls.design(controlled=direct, measured=True)
        i = next(
            i
            for i, m in enumerate(c.roster)
            if m.choice == {"slow": "parallel", "now": "on", "port": "on"}
        )
        y = c.bank[i].mu + c.bank[i].loadings.sum(axis=1)
        ans = evaluation.evaluate(c, np.stack([y, y]), np.array([i, i]))
        if not direct:
            assert ans["deletion"]["answers"]["entire"]["false_support"] == 2
            assert ans["complete"]["answers"]["entire"]["decisions"] == {
                "unresolved": 2
            }
        else:
            assert ans["complete"]["answers"]["entire"]["decisions"] == {"challenge": 2}
        with pytest.raises(ValueError):
            evaluation.evaluate(c, y[None, :], np.array([-1]))


def test_fixed_projectors_and_sealed_simulation(tmp_path):
    a = simulation.run(tmp_path, smoke=True)
    assert simulation.run(tmp_path, smoke=True) == a
    with pytest.raises(ValueError):
        simulation.run(tmp_path)
