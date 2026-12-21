"""The exhaustive diagnostic cannot read fresh scores during search."""

from copy import deepcopy

import pytest

from scripts.curve_families import subset_figure as plot
from scripts.curve_families import subset_trial as trial

pytest.importorskip("casadi")


def test_proposed_menu_matches_known_odd_even_rate_with_the_right_inputs():
    box = trial.replicate.training("attenuation", 2002)
    forms = ["X/(1+Y**2)", "X**2", "exp(X)"]
    before = deepcopy(box)
    result = trial.choose(box, 1.3, forms)
    assert before == box
    arms = result["arms"]
    assert result["distinct_supports"] < sum(v["supports"] for v in arms.values())
    assert len(arms) == 7
    for key in ("proposed", "combined", "known"):
        for method in trial.METHODS:
            best = arms[key][method]
            assert best["training"][-1] < 1e-12
            assert len(best["terms"]) == 1
            assert best["terms"][0]["arguments"] == ["u", "v"]
            assert best["model"]["formula"]["parameters"][
                "extraGain0"
            ] == pytest.approx(0.4, abs=1e-6)
    for arm in arms.values():
        assert all(
            set(term["arguments"]) <= {"u", "v"}
            for choice in trial.METHODS
            for term in arm[choice]["terms"]
        )
        a, b = (arm[k]["training"] for k in ("exhaustive", "greedy"))
        assert all(x <= y + trial.subsets.TIE for x, y in zip(a, b, strict=True))
        assert a[0] == pytest.approx(b[0], abs=1e-12)
    for cap in range(3):
        assert arms["combined"]["exhaustive"]["training"][cap] <= (
            arms["wide"]["exhaustive"]["training"][cap] + trial.subsets.TIE
        )


def test_missing_suggestions_and_malformed_terms():
    box = trial.replicate.training("product", 2002)
    terms, menus = trial._menus(box, [])
    assert terms and menus["wide"] and not menus["combined"]
    with pytest.raises(ValueError):
        trial._menus(box, ["sin(y)"])
    with pytest.raises(ValueError):
        trial._menus(box, ["danger(X)"])


def test_checkpoint_freeze_required_before_scoring(tmp_path, monkeypatch):
    original = trial.positive.simulate
    calls = []

    def simulate(name, seed, n):
        assert seed in (107, 2440, 12440)
        calls.append((seed, n))
        return original(name, seed, n)

    tag = "linear-2440"
    box = trial.replicate.training("linear", 2440)
    entry = {
        "name": "linear",
        "seed": 2440,
        "scale": 1.0,
        "training": trial.content_hash(box),
        "forms": ["X**2"],
    }
    config = {"cases": {tag: entry}}
    monkeypatch.setattr(trial.positive, "TRUTHS", ("linear",))
    monkeypatch.setattr(trial.positive, "simulate", simulate)
    monkeypatch.setattr(trial, "_setup", lambda *_: (config, {}))
    folder = tmp_path / "fits"
    folder.mkdir()
    with pytest.raises(FileNotFoundError):
        trial.score(tmp_path, tmp_path, tmp_path)
    pin = trial.locks.pin(folder, config, {})
    job = (folder, pin, tag, entry)
    receipt = trial._fit(job)
    assert receipt == trial._fit(job)
    assert calls.count((2440, 10)) == 1
    assert all(seed < trial.OFFSET for seed, _ in calls)
    with pytest.raises(FileNotFoundError):
        trial.score(tmp_path, tmp_path, tmp_path)
    trial.sealed_write(
        folder / "freeze.json", {"plan": pin, "records": dict([receipt])}
    )
    result = trial.score(tmp_path, tmp_path, tmp_path)
    assert trial.score(tmp_path, tmp_path, tmp_path) == result
    assert calls.count((12440, 24)) == 1
    row = result["draws"][tag]
    assert all(a["greedy"]["fresh"] < 1e-12 for a in row["arms"].values())
    with pytest.raises(ValueError, match="distinct"):
        trial.summarize([row, row])
    config["cases"][tag]["training"] = "different"
    with pytest.raises(ValueError, match="plan"):
        trial.score(tmp_path, tmp_path, tmp_path)


def test_figure_recomputes_scores_and_masks_post_start_measurements():
    case = trial.positive.make("product")["case"]
    fresh, _ = trial.positive.simulate("product", 16400, 3)
    score = trial.positive.score(case["spec"], fresh, 1.0)
    curve = plot.replay(case["spec"], fresh, 1.0, score)
    with pytest.raises(ValueError, match="differ"):
        plot.replay(case["spec"], fresh, 1.0, score + 1.0)
    fresh[0]["targets"]["y"][3] += 3.0
    new = trial.positive.score(case["spec"], fresh, 1.0)
    assert new != score
    assert plot.replay(case["spec"], fresh, 1.0, new) == pytest.approx(curve)
