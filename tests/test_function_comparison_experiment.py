"""Only explicitly registered invitations may receive a new fit."""

import pytest

from scripts.discovery_llm import collect
from scripts.function_comparison import batch, experiment, screening
from tests.test_function_revision_exchange import answer
from tests.test_function_revision_policy import prepared


def test_empty_batch_and_closed_experiment(tmp_path):
    p, _ = prepared(lambda x: x * 0)
    ancestor = screening.Ancestor(p, None, {"covered": False}, "pin", "trial")
    panel = tmp_path / "p"
    plan = experiment.prepare(panel, {"a": ancestor}, broaden=True)
    joint = experiment.aggregate({"one": (panel, plan["panel"])}, tmp_path / "joint")
    assert joint["batch"] is None and joint["count"] == 0
    with pytest.raises(ValueError):
        experiment.lock(panel, plan["panel"], {}, None)
    with pytest.raises(ValueError):
        experiment.prepare(panel, {"../f": ancestor}, broaden=False)


def test_same_policy_receipt_for_direct_and_portable(tmp_path, monkeypatch):
    prob, old = prepared(lambda x: x**5)
    a = screening.Ancestor(prob, old, {"covered": True}, "anchor", "trial")
    panel = tmp_path / "case"
    root = tmp_path / "merged"
    plan = experiment.prepare(panel, {"demo": a}, broaden=True)
    group = {"run": (panel, plan["panel"])}
    joint = experiment.aggregate(group, root)
    assert experiment.aggregate(group, root, verify=True) == joint
    monkeypatch.setattr(collect, "post", answer)
    received = batch.run(root, joint["batch"], True)
    from scripts.formal_evaluation import identity as ids

    pin = ids.read(panel / "precommit.json", plan["panel"])["cases"]["demo"]
    out = experiment.decide(panel, "demo", pin, a, root)
    assert experiment.decide(panel, "demo", pin, a, root, verify=True) == out
    assert experiment.decide(panel, "demo", pin, a, root) == out
    with pytest.raises(ValueError):
        experiment.lock(panel, plan["panel"], {"demo": out}, None)
    doc = experiment.lock(panel, plan["panel"], {"demo": out}, received)
    assert (
        experiment.lock(panel, plan["panel"], {"demo": out}, received, verify=True)
        == doc
    )
    assert len(ids.read(panel / "selected.json", doc)["arms"]["demo"]) == 21
    with pytest.raises(ValueError):
        experiment.aggregate(
            {"X": group["run"], "Y": group["run"]}, tmp_path / "repeat"
        )
