"""Keep forecasting even when review abstains. Reject unbound or malformed inputs."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.forecast_all import fit, issue
from scripts.forecast_all.__main__ import main
from scripts.graph_release import example


@pytest.fixture(scope="module")
def packets(tmp_path_factory):
    root = tmp_path_factory.mktemp("two-products")
    example.make(root / "toy")
    for name in ("forbidden", "public"):
        fit.one(root / name, root / "toy" / name)
    return root


def test_declined_spec_still_has_forecast_and_respects_ban(packets):
    root = packets / "forbidden"
    report = sealed_read(root / "base/study/basis/public/report.json")
    item = issue.context(root / "numerical", root / "base")
    output = issue.predict(item, [example._event(1), example._event(3)])
    assert output["scientific_review"] == report["scientific_review"]
    assert output["scientific_report"] == report["artifact_sha256"]
    assert output["original_route"] == "abstain"
    a, b = output["forecasts"]
    assert a["method"] == "response_reference" and a["numerical_only"]
    assert (
        a["attempts"][a["method"]]["predicted"]
        == b["attempts"][b["method"]]["predicted"]
    )
    assert a["method"] != "persistence"
    with pytest.raises(ValueError, match="Unverified"):
        issue.context(root / "numerical", root / "base", "wrong")


def test_first_failure_in_a_batch_does_not_hide_subsequent_rollouts(
    packets, monkeypatch
):
    root = packets / "public"
    b = issue.context(root / "numerical", root / "base")
    original = issue.frozen.predict

    def once(parent, events):
        if events == [example._event(1)]:
            raise ArithmeticError("blowup")
        return original(parent, events)

    monkeypatch.setattr(issue.frozen, "predict", once)
    out = issue.predict(b, [example._event(1), example._event(2)])
    failed, ok = out["forecasts"]
    assert failed["fallback_after_failure"]
    assert failed["attempts"]["original"] == {"status": "failed", "reason": "blowup"}
    assert failed["method"] == "response_reference"
    assert ok["method"] == "original"
    assert out["scientific_review"] == b["fit"]["scientific_review"]
    changed = deepcopy(b)
    changed["fit"]["reference"] = {"model": None, "failure": "singular"}
    fallback = issue.predict(changed, [example._event(1)])["forecasts"][0]
    assert fallback["method"] == "persistence"
    assert fallback["attempts"]["response_reference"]["status"] == "failed"


def test_no_response_data_or_malformed_inputs(packets):
    r = packets / "public"
    bundle = issue.context(r / "numerical", r / "base")
    e = example._event(2)
    for part in [
        {"targets": {}},
        {"time": [0.0, 0.0]},
        {"initial": {"level": float("nan")}},
        {"initial": {"level": 2, "extra": 3}},
        {"inputs": {"drive": [0.0]}},
    ]:
        with pytest.raises(ValueError):
            issue.predict(bundle, [e | part])
    with pytest.raises(ValueError, match="one input-only"):
        issue.predict(bundle, [])


def test_cli_predict_resume(packets):
    p = packets
    args = [
        "predict",
        "--root",
        str(p / "public"),
        "--events",
        str(p / "toy/events.json"),
        "--out",
        str(p / "curves.json"),
    ]
    main(args)
    record = sealed_read(p / "curves.json")
    main(args)
    assert sealed_read(p / "curves.json") == record
    assert record["forecasts"][0]["method"] == "original"


def test_unknown_domain_stays_distinct_from_violation(packets):
    root = packets / "forbidden"
    bundle = issue.context(root / "numerical", root / "base")
    bundle["fit"]["channel_scope"]["domains"] = {"level": "unspecified"}
    proposal = issue.forecast(bundle, example._event(1))
    assert proposal["unassessed_domains"] == ["level"]
    assert proposal["attempts"][proposal["method"]]["warnings"] == []
    bundle["fit"]["channel_scope"]["domains"] = {"level": "unrestricted"}
    assert issue.forecast(bundle, example._event(1))["unassessed_domains"] == []
