"""Exercise full clauses, partial interpretations and shared data constraints."""

import numpy as np
import pytest

from autoformalism.research.formal_task import Task
from scripts.graph_release import contrasts
from scripts.graph_release.bayes import Branch
from scripts.graph_release.topology import Fact
from scripts.pathway_assessment import inference, questions
from scripts.pathway_assessment.specification import (
    Obligation,
    calibrated,
    compile_task,
    implications,
    labels,
)
from tests.test_formal_task import case
from tests.test_pathway_crossing import pair
from tests.test_pathway_public import fixture


def test_shared_data_can_challenge_whole_while_each_clause_is_open():
    events = pair()
    for row in events:
        row["inputs"]["v"] = row["inputs"]["u"].copy()
    obs = contrasts.bounded(events, {"y": 0.05})
    rules = [Obligation(s, frozenset([Fact(s, "y")]), forbid=True) for s in ("u", "v")]
    d = implications(rules, obs)
    assert d["whole"] == "challenge" and d["conflicts"]
    assert {v["decision"] for v in d["components"].values()} == {"unresolved"}
    assert implications(rules, [])["whole"] == "unresolved"


def test_distinct_delay_and_uncertainty_under_one_noise_budget():
    task = Task.model_validate(case("delayed_path"))
    panel = pair()
    d = calibrated(task, panel, sigma={"y": 0.01}, alpha=0.025)
    assert d["whole"] == "support"
    assert (
        calibrated(task, panel, sigma={"y": 2.0}, alpha=0.025)["whole"] == "unresolved"
    )
    panel[1]["targets"]["y"][-2] = 0.5
    partial = calibrated(task, panel, sigma={"y": 0.01}, alpha=0.025)
    assert partial["whole"] == "unresolved"
    assert partial["components"]["use/u"]["decision"] == "support"
    with pytest.raises(ValueError):
        calibrated(task, panel, sigma={}, alpha=0.025)
    panel[1]["inputs"]["u"] = [0] * 6
    d = calibrated(task, panel, sigma={"y": 0.01}, alpha=0.025)
    assert d["whole"] == "incompatible_preparation_or_error_assumptions"


@pytest.mark.parametrize("visible", [True, False])
def test_weaker_graph_cannot_certify_an_unmeasured_supply_or_removal(visible):
    (r,) = compile_task(fixture(visible).task)
    endpoint = "d" if visible else "b"
    assert r.facts == {Fact("a", endpoint, "delayed_path")}
    bank = tuple(
        Branch(n, active, np.array([1.0]), np.zeros((1, 0)))
        for n, active in zip(("lag", "no_lag"), (r.facts, frozenset()), strict=True)
    )
    a = labels(bank, [r])
    assert a[r.key] == (None, False)
    e = inference.compare(bank, [[1.0]], probabilities=np.ones(2), alpha=0.025)
    summary = questions.summarize(e, a)
    assert summary.entire.readout(0)["probability"] is None
    yes = labels(bank, [r], verified={r.key: (True, False)})
    assert questions.summarize(e, yes).entire.readout(0)["range"] == [0.0, 1.0]
    with pytest.raises(ValueError, match="necessary"):
        labels(bank, [r], verified={r.key: (True, True)})


def test_empty_graph_does_not_make_the_statement_a_tautology():
    with pytest.raises(ValueError):
        Obligation("anything", frozenset())
