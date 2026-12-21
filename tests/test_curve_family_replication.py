"""Separate equation discovery, parameter transfer and new input scoring."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.curve_families import replicate as rep

pytest.importorskip("casadi")


def test_affine_parent_is_reestimated_and_names_are_hidden():
    a, b = [rep.training("attenuation", seed) for seed in rep.SEEDS[:2]]
    assert a["case"]["rows"] != b["case"]["rows"]
    for box in (a, b):
        assert "attenuation" not in str(box)
        assert "exp(" not in box["case"]["spec"]["formula"]["equations"]["y"]
    p, q = [x["case"]["spec"]["formula"] for x in (a, b)]
    assert p["parameters"] != q["parameters"]
    assert p["equations"] == q["equations"]
    assert {s + 1 for s in rep.SEEDS}.isdisjoint(rep.SEEDS)
    assert rep.training("product", 107) == rep.positive.make("product")


def test_same_arity_and_no_replacement_for_invalid_replies():
    assert not (rep.policies(None).keys() & rep.policies([]).keys())
    assert all(not forms for _, forms in rep.policies([]).values())
    assert rep.policies(["X/(1+Y**2)", "X**3"])["arity"] == (
        "proposed",
        ["Y*sin(X)", "sin(X)"],
    )
    with pytest.raises(ValueError):
        rep.policies(["unknown(X)"])


def test_no_scoring_before_all_choices_are_sealed(tmp_path, monkeypatch):
    def early(*args):
        raise AssertionError("unseen schedules opened")

    monkeypatch.setattr(rep.positive, "simulate", early)
    with pytest.raises(FileNotFoundError):
        rep.score(tmp_path, tmp_path)
    with pytest.raises(ValueError, match="Different training"):
        rep._score({"name": "linear"}, {"name": "product"})


def test_resumable_selection_and_fresh_predictions(tmp_path, monkeypatch):
    simulate = rep.positive.simulate

    def recorded(truth, seed, n):
        assert seed in (107, 5100) and n == 10
        return simulate(truth, seed, n)

    monkeypatch.setattr(rep.positive, "simulate", recorded)
    rows = []
    for kind, forms in (("fixed", None), ("none", [])):
        args = (tmp_path / kind, "key", "linear", 5100, forms)
        key, digest = rep._fit(args)
        assert rep._fit(args) == (key, digest)
        record = sealed_read(tmp_path / kind / key / "choices.json")
        assert record["artifact_sha256"] == digest
        rows.append(record)
    monkeypatch.setattr(rep.positive, "simulate", simulate)
    scored = rep._score(*rows)
    assert all(
        x["solves"] == 0 and x["fresh"] < 1e-15 for x in scored["results"].values()
    )
    ds = rep.summarize([scored])
    assert ds["no_gain"] == 1 and not ds["information"]
    with pytest.raises(ValueError, match="distinct draws"):
        rep.summarize([scored, scored])
    r2 = deepcopy(scored)
    r2["seed"] += 2
    r2["results"]["wide"]["fresh"] += 0.3
    r2["results"]["proposed"]["fresh"] += 0.4
    d = rep.summarize([scored, r2])
    assert d["combined"]["lower"] == 1 and d["combined"]["tied"] == 1
    assert d["proposed"]["arity"]["higher"] == 1
    assert d["proposed"]["three_shapes"]["mean_difference"] == pytest.approx(0.2)
