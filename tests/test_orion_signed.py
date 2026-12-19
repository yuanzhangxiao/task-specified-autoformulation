"""No sign inference from units, target labels or a convenient observed range."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import fit_protection
from autoformalism.staged_topology import content_hash
from scripts import orion_signed as signed
from scripts import orion_signed_engine as engine
from tests.test_candidate_fitting import _case
from tests.test_interval_domain import _case as crossing


def _signed(monkeypatch):
    c, s, t = _case()
    c["target_domains"]["y"] = "unspecified"
    for r in t:
        r["targets"]["y"] = [x - 6 for x in r["targets"]["y"]]
    monkeypatch.setattr(
        signed.joint.prose_reader, "incumbent", lambda *_: ("fixture", c)
    )

    def generate(req, rows, limit):
        assert req["original"] == c and rows == t
        return {"candidates": [s], "provenance": [{"spec_sha256": content_hash(s)}]}

    return c, s, t, generate


def test_fits_zero_crossing_and_cannot_consume_future_targets(tmp_path, monkeypatch):
    c, _s, t, generate = _signed(monkeypatch)
    choice = signed.fit_public(
        tmp_path, "public", t, constructor=generate, constructor_id="free"
    )
    assert choice["route"] == "original"
    model = choice["model"]
    assert model["contract"]["target_domains"] == c["target_domains"]
    assert model["fit"]["parameters"]["b"] == pytest.approx(2, abs=1e-5)
    y = signed.predict(model, [signed.inputs(r) for r in t])
    for predicted, row in zip(y, t, strict=True):
        assert predicted["y"] == pytest.approx(row["targets"]["y"])
    with pytest.raises(ValueError, match="initial"):
        signed.predict(model, [t[0]])
    with pytest.raises(ValueError, match="sealed"):
        signed.predict(model | {"domain_policy": "changed"}, [signed.inputs(t[0])])
    with pytest.raises(ValueError, match="frozen"):
        signed.fit_public(
            tmp_path, "public", t, constructor=generate, constructor_id="changed"
        )
    monkeypatch.setattr(engine, "stage", lambda *_: pytest.fail("unexpected refit"))
    assert choice == signed.fit_public(
        tmp_path, "public", t[::-1], constructor=generate, constructor_id="free"
    )


@pytest.mark.parametrize("domain", ["positive", "nonnegative", "arbitrary", None])
def test_optional_route_does_not_override_declared_bounds(
    tmp_path, monkeypatch, domain
):
    c, _s, t, generate = _signed(monkeypatch)
    c["target_domains"] = {"y": domain} if domain else {}
    out = signed.fit_public(
        tmp_path, "public", t, constructor=generate, constructor_id="fixture"
    )
    assert (
        out["route"] == "abstain" and out["reason"] == "outside_explicit_signed_scope"
    )
    assert out["work"]["search_calls"] == 0


def test_mixed_targets_keep_interior_domain_witness():
    c, s, p, r = crossing()
    c["targets"].append("z")
    c["target_domains"]["z"] = "unspecified"
    r["targets"]["z"] = [-3, -3]
    s["graph"]["variable_types"]["z"] = "differential"
    s["graph"]["sources"]["z"] = ["u"]
    s["graph"]["initializers"]["z"] = {"mode": "observed_initial", "channel": "z"}
    s["formula"]["equations"]["z"] = "gain*u"
    report = engine.interval(c, s, p, [r], 2)
    (witness,) = report["witnesses"]
    assert witness["target"] == "y" and witness["minimum"] == pytest.approx(-0.125)
    assert {m["target"] for m in report["minimum"]} == {"y", "z"}
    c["target_domains"]["y"] = "unspecified"
    assert engine.interval(c, s, p, [r], 2)["status"] == "passed"
    s["evidence"]["offsets"] = {"z": "floor"}
    r["auxiliaries"]["floor"] = [1, 1]
    audit = engine.interval(c, s, p, [r], 2)
    assert audit["status"] == "failed"
    assert all(w["kind"] == "contribution" for w in audit["witnesses"])


def test_feature_matrix_only_removes_unasserted_level_rows(monkeypatch):
    c, s, t, _ = _signed(monkeypatch)
    support = engine.fit.analyze_support(c, s, t)
    e = engine.Engine(c, s, t, support, 100)
    replay = e.replay({"parameters": s["formula"]["parameters"]})
    ref = engine.fit._describe(e, *replay)
    prior = fit_protection.ProtectedSearch(e, ref, support["rare_events"], 100)
    trial = engine.Protected(e, ref, support["rare_events"], 100)
    z = trial.encode(e.vector(s["formula"]["parameters"]))
    old = prior.evaluate(z, True)[2]
    value = trial.evaluate(z, True)[2]
    first = 1 + len(t)
    assert np.array_equal(value, np.delete(old, range(first, first + len(t)), axis=0))
    assert old[first : first + len(t), 0].min() < 0
    assert len(value) > first
    assert trial.best is not None


def test_retry_is_bounded_and_no_certificate_for_budget_stop(tmp_path, monkeypatch):
    _c, _s, t, generate = _signed(monkeypatch)
    a = signed.fit_public(
        tmp_path, "public", t, constructor=generate, constructor_id="fixture", calls=6
    )
    assert a["route"] == "abstain" and a["model"] is None
    assert 0 < a["work"]["retry_calls"] <= 12 and a["work"]["search_calls"] <= 24
    assert not a["candidates"][0]["numerical_agreement"]


def test_required_missing_signal_blocks_constructor(tmp_path, monkeypatch):
    _c, _s, t, _generate = _signed(monkeypatch)
    out = signed.fit_public(
        tmp_path,
        "public",
        t[:2],
        constructor=lambda *_: pytest.fail("not eligible"),
        constructor_id="fixture",
    )
    assert out["reason"] == "missing schedule evidence"
    assert out["work"]["search_calls"] == 0
    with pytest.raises(ValueError, match="unique train"):
        signed.fit_public(tmp_path / "wrong", "public", [*t, deepcopy(t[0])])
