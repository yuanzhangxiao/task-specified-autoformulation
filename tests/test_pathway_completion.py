"""An alternative cannot disappear just because an unrelated term was added."""

import numpy as np
import pytest

from scripts.graph_release.bayes import Branch
from scripts.pathway_assessment import completion, control, inference, sensitivity


@pytest.mark.parametrize("controlled", [False, True])
@pytest.mark.parametrize("measured", [False, True])
def test_closed_contexts(controlled, measured):
    initial = control.design(controlled=controlled, measured=measured)
    d = sensitivity.expanded(initial)
    b = d.bank
    assert len(b) == 16
    results = inference.compare(
        b,
        [x.mu + x.loadings.sum(axis=1) for x in b],
        probabilities=np.ones(len(b)),
        alpha=0.025,
    )
    rivals = completion.alternatives(results, d.labels["delayed_loss"])
    assert rivals["every_positive_has_rival"] is not (controlled and measured)
    assert bool(rivals["opposite"]["mixed_1"]) is not (controlled and measured)
    for group in results.aliases:
        for idx in group:
            assert np.array_equal(
                results.survives[:, idx], results.survives[:, group[0]]
            )


def test_no_silent_truncation_and_no_inferred_name_policy():
    roster = {("1", "no"): "x", ("2", "yes"): "y"}

    def make(name, *_):
        return Branch(name, frozenset(), np.array([1]), np.empty((1, 0)))

    assert len(completion.complete(roster, make, limit=4)) == 4
    with pytest.raises(ValueError, match="Incomplete"):
        completion.complete(roster, make, limit=3)
    with pytest.raises(ValueError, match="axes"):
        completion.complete({("a",): "x", ("c", "d"): "y"}, make, limit=5)


def test_rerun_closure(tmp_path):
    assert sensitivity.run(tmp_path, smoke=True) == sensitivity.run(
        tmp_path, smoke=True
    )
