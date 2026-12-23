"""A scientific challenge and a posterior disclosure are different actions."""

import numpy as np
import pytest

from scripts.ordered_assessment import assessment as review
from scripts.ordered_assessment import bank, storage


def test_questions_reuse_one_set_and_bayes_factor():
    a, b = np.log([0.4, 0.4, 0.2]), np.log([0.1, 0.2, 0.7])
    questions = review.clauses(1, a, b, True)
    assert questions["incomplete"]["action"] == "propose_missing_response"
    assert questions["incorrect"]["proposal"] == [["C", "H"]]
    assert questions["reference"]["judgement"] == "required_effect_supported"
    assert questions["over_restrictive"]["judgement"] == "unresolved"
    assert questions["ambiguous"]["action"] == "retain_alternatives"
    assert questions["reference"]["reading_evidence"][0]["log_bf_b"] == pytest.approx(
        np.log(6)
    )
    assert questions["incorrect"]["reading_evidence"][0]["log_bf_b"] == pytest.approx(
        -np.log(6)
    )
    assert review.clauses(0, a, b, True)["incorrect"]["confidence"] == "unresolved"
    deep = review.clauses(2, a, b, False)
    assert deep["ambiguous"]["proposal"] == [["H"]]
    assert deep["over_restrictive"]["judgement"] == "contradicted"
    assert deep["ambiguous"]["reading_evidence"] == [None, None]
    with pytest.raises(ValueError):
        review.clauses(-1, a, b, False)


@pytest.mark.parametrize("menu", bank.MENUS)
def test_unknown_effect_never_rejected_on_identical_design(menu):
    cfg = storage.settings()
    t = np.arange(4.0)
    x = np.zeros((4, 2, 4))
    x[1:, 0, 2:] = 1
    x[:, 1] = x[:, 0]
    m = review.Review.prepare(bank.Design(t, 0, x, x, 1, 1), menu, cfg, 40)
    a = np.zeros(12)
    p, w = m.bank.issue(a)
    r = m.assess(a, a, p, w, storage.stream(cfg, 123), details=True)
    assert r["submission"]["prob"] is None
    assert r["submission"]["keep"] == ["N", "C", "H"]
    assert "no_history_contrast" in r["withhold"]
    assert r["decisions"]["ordered"] == 0
    assert r["illustration"] == {"current": None, "history": None}


def test_path_and_whole_family_can_be_challenged_together():
    cfg = storage.settings()
    t = np.arange(4.0)
    x = np.zeros((6, 2, 4))
    x[::2, 0, 1] = 1
    m = review.Review.prepare(bank.Design(t, 0, x, x, 1, 1), "no_memory", cfg, 40)
    a = np.zeros(18)
    b = np.zeros_like(a)
    b.reshape(6, -1)[::2, 2] = 80
    r = m.assess(a, b, *m.bank.issue(a), storage.stream(cfg, 123), details=True)
    assert r["submission"]["prob"] is None
    assert r["warning"] and r["submission"]["keep"] == ["H"]
    assert r["illustration"]["history"]["sample"] == 3
    assert r["dimensions"] == (1, 2)
    assert r["clauses"]["incorrect"]["judgement"] == "contradicted"
    assert set(r["withhold"]) == {"incomplete_family", "family_or_noise_warning"}


def test_manifest_and_settings(tmp_path):
    d = storage.export(tmp_path / "x.json", {"v": 5})
    assert storage.read(tmp_path / "x.json", d) == {"v": 5}
    with pytest.raises(ValueError, match="Different export"):
        storage.export(tmp_path / "x.json", {"v": 1})
    p = storage.bind(tmp_path, {"test": 100})
    assert p == storage.bind(tmp_path, {"test": 100})
    with pytest.raises(ValueError):
        storage.bind(tmp_path, {"test": 101})
