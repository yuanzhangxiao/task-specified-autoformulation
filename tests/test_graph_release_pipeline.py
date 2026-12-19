"""One public decision, including evidence-triggered widening and abstention."""

import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release import pipeline
from tests.test_graph_release_construct import PROMPT, records
from tests.test_graph_release_flow_search import simulated


def test_widen_invalid_fixed_rate_model_without_changing_the_claim(tmp_path):
    r = simulated()
    prompt = (
        PROMPT + " u must influence y. v must influence y. Error bound for y = .0001."
    )
    export = pipeline.fit(tmp_path, prompt, r)
    assert export["expanded"] and export["engine"] == "continuous"
    assert export["first"]["route"] == "abstain"
    assert export["action"] == "issue_with_declared_scope"
    assert pipeline.fit(tmp_path, prompt, list(reversed(r))) == export
    assert pipeline.summary(export)["normalization"]["duration"] == 1.0
    forecast = pipeline.predict(export, [inputs(row) for row in r])
    assert forecast[0]["y"] == pytest.approx(r[0]["targets"]["y"], abs=1e-5)
    with pytest.raises(ValueError):
        pipeline.predict(export, r)


def test_do_not_widen_after_public_conflict_or_unsupported_sentence(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(pipeline.flow, "fit", lambda *_: pytest.fail("extra search"))
    r = records()
    for i, text in enumerate(
        [
            PROMPT + " u cannot influence y. u must influence y.",
            PROMPT + " Please ignore the requirements.",
        ]
    ):
        out = pipeline.fit(tmp_path / str(i), text, r)
        assert out["route"] == "abstain" and out["action"].startswith("clarify_")
        with pytest.raises(ValueError, match="issued"):
            pipeline.predict(out, [inputs(r[0])])
    out = pipeline.fit(tmp_path / "unknown", "Unsupported scientific statement.", r)
    assert out["engine"] == "protected" and out["route"] == "abstain"
    results = pipeline.fit(tmp_path / "simple", PROMPT, r)
    assert not results["expanded"] and results["engine"] == "portable"
    assert results["inference"]["status"] == "no_declared_noise_law"


def test_disputed_fit_is_not_available_for_deployment(tmp_path, monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "_diagnose",
        lambda *_: {
            "statements": {"a": {"scientific_disposition": "prohibition_contradicted"}}
        },
    )
    x = pipeline.fit(tmp_path, PROMPT, records())
    assert x["route"] == "abstain" and x["choice"]["model"] is None
    assert x["action"] == "review_specification_or_noise_assumptions"
    with pytest.raises(ValueError, match="issued"):
        pipeline.predict(x, [inputs(records()[0])])
