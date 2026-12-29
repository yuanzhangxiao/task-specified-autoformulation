"""Keep coverage and material effects distinct from predicted benefit."""

import pytest

from scripts.discovery_llm import collect
from scripts.formal_evaluation import identity as ids
from scripts.function_comparison import batch, experiment, quality, screening
from tests.test_function_revision_exchange import answer
from tests.test_function_revision_policy import prepared


def test_empirical_funnel(tmp_path, monkeypatch):
    problem, old = prepared(lambda x: x**5)
    a = screening.Ancestor(problem, old, {"covered": True}, "baseline", "instrument")
    empty = screening.Ancestor(problem, None, {"covered": False}, "failed", "test")
    panel = experiment.prepare(tmp_path, {"a": a, "b": empty}, broaden=True)

    def respond(body):
        result = answer(body, {"first": "T**5", "second": "T", "third": "T**5"})
        if body["model"] == "gpt-oss-120b":
            result[2]["choices"][0]["finish_reason"] = "length"
        return result

    monkeypatch.setattr(collect, "post", respond)
    transfer = tmp_path / "transfer"
    received = batch.run(transfer, panel["bundle"], True)
    cases = ids.read(tmp_path / "precommit.json", panel["panel"])["cases"]
    choices = {
        k: experiment.decide(tmp_path, k, cases[k], v, transfer)
        for k, v in {"a": a, "b": empty}.items()
    }
    pin = experiment.lock(tmp_path, panel["panel"], choices, received)
    report = quality.panel(tmp_path, pin)
    assert not report["b"]["opportunities"]
    count = quality.tally(list(report["a"]["opportunities"].values()))
    assert count["invitations"] == 9
    assert count["parsed_forms"] == count["parsed"] == count["won"] == 6
    assert count["finish"]["length"] == 3
    assert count["eligible"] == count["admitted"] == 6
    # The deterministic alternative was already within the absolute margin.
    # Identifying the right operation need not mean a material improvement.
    won = [r for r in report["a"]["opportunities"].values() if r["proposal_won"]]
    assert all(0 < r["gain"] < 1e-4 for r in won)
    assert count["better"] == 0 and count["worse"] == 0
    assert report["a"]["physical_trials"] < 7 * 9
    with pytest.raises(ValueError):
        quality.panel(tmp_path, "other")


def test_threshold_keeps_the_full_denominator():
    assert quality.difference(0.1, 0.099)["material"] == 0
    assert quality.difference(1e-4, 0)["material"] == 0
    assert quality.difference(0.02, 0.026)["material"] == -1
    assert quality.difference(0.02, 0.014)["material"] == 1
    assert quality.difference(None, 0)["material"] is None
    assert quality.tally([])["parsed"] == 0
