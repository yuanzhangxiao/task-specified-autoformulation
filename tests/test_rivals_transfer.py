"""Transfer to unrelated channels, including two misspecified model sets."""

import numpy as np
import pytest

from scripts.competing_hypotheses import transfer as tf


def test_renaming_neither_changes_design_nor_answers():
    t, v = tf.drives(np.random.default_rng(44))
    a, b = (
        tf.compile_design(f, t, v)
        for f in (tf.contract(), tf.contract("north", "slope", "other"))
    )
    assert len(a.bank) == len(b.bank) == 16
    assert sum(x.base for x in a.roster) == 4
    for i, (x, y) in enumerate(zip(a.bank, b.bank, strict=True)):
        assert np.array_equal(x.loadings, y.loadings)
        assert a.labels["use/x"][i] == b.labels["use/north"][i]
        assert a.labels["use/u"][i] == b.labels["use/slope"][i]
        assert a.labels["mechanism/1/memory"][i] == b.labels["mechanism/1/memory"][i]
        assert a.labels["mechanism/1/memory"][i] == (
            a.roster[i].choice["x/y"] in ("both", "lag")
        )
    with pytest.raises(ValueError, match="truth labels"):
        tf.assess(b, np.zeros(160), np.zeros((1, 160)), {"use/slope": True})
    v[0, 0, 0] = 3
    with pytest.raises(ValueError, match="zero-start"):
        tf.compile_design(tf.contract(), t, v)


def test_missing_term_has_measurable_projection_gap():
    cases = tf.simulate(42, 6)
    assert len(cases) == 6
    for k, row in cases.items():
        in_linear = k.endswith("/0.0")
        assert (row["expanded"]["gap"] < 1e-9) == in_linear
        assert (row["deletion"]["gap"] < 1e-9) == (k == "lag/0.0")
        assert row["expanded"]["gap"] <= row["deletion"]["gap"] + 1e-9
        p = row["predicted_empty"]
        if in_linear:
            assert p == pytest.approx(tf.evaluation.ALPHA / 2)
        else:
            assert p > tf.evaluation.ALPHA / 2
        for name in ("expanded", "deletion"):
            answers = row[name]["answers"]
            assert answers["entire"]["true"] == (6 if k.startswith("lag/") else 0)
            assert answers["use/u"]["true"] == 6
            assert sum(answers["entire"]["decisions"].values()) == 6
    with pytest.raises(ValueError, match="positive"):
        tf.simulate(1, 0)


def test_deterministic_resume_checks_plan(tmp_path, monkeypatch):
    root = tmp_path / "replay"
    summary = tf.run(root, smoke=True)
    monkeypatch.setattr(
        tf, "simulate", lambda *_: pytest.fail("recomputed sealed results")
    )
    assert tf.run(root, smoke=True) == summary
    with pytest.raises(ValueError, match="differs"):
        tf.run(root)
