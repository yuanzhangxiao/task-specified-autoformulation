"""Use the same order whether or not the control curves are retained."""

from copy import deepcopy

import pytest

from scripts.phase_c_run import rollout
from tests.test_graph_family_predict import fixture


@pytest.mark.parametrize("failure", [ValueError, RuntimeError, ArithmeticError])
def test_no_peek_and_explicit_fallback(monkeypatch, failure):
    _, req = fixture()
    record = {
        "layout": {k: sorted(v) for k, v in req.items() if k != "time"},
        "domains": {},
        "artifact_sha256": "source",
    }
    models = {"chosen": record | {"fail": True}, "backup": record, "ref": record}
    item = {"order": list(models), "design": {}}
    outputs = {"measured": [0.0] * len(req["time"])}

    def issue(model, events):
        if model.get("fail"):
            raise failure("domain")
        return [outputs]

    monkeypatch.setattr(rollout, "_flags", lambda *_: {"warning": True})
    monkeypatch.setattr(rollout.realize, "predict", issue)
    r = rollout.route(item, models, req)
    assert r["method"] == "backup" and r["fallback"]
    assert r["attempts"]["chosen"]["reason"] == "domain"
    assert "ref" not in r["attempts"]
    assert rollout.route(item, models, req, compare=True)["method"] == "backup"
    with pytest.raises(ValueError):
        rollout.route(item, models, req | {"targets": outputs})
    with pytest.raises(ValueError):
        rollout.route(item, dict.fromkeys(models, models["chosen"]), req)
    bad = deepcopy(models)
    bad["backup"]["domains"] = {"measured": "positive"}
    with pytest.raises(ValueError):
        rollout.route(item, bad, req)
