"""Bounded refits, independent controls, abstentions and resume."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_refit_opportunity as run
from tests.test_refit_opportunity import panel


def _case():
    q = panel()
    models = []
    for i, w in enumerate((1.0, 3.0)):
        candidate = panel(w=w)
        models.append(
            {
                "id": str(i),
                "truth": [bool(i)],
                "before": candidate.loss,
                "after": panel(w=1.0).loss,
                "recovered": candidate.initial | {"d": 1.0},
                "free": ["d"],
                "scope": "unbounded_active",
                "substeps": candidate.steps,
                "spec": candidate.spec,
            }
        )
    return {"variants": models, "rows": q.rows, "scales": q.scales}


def test_exhaustive_check_preserves_a_recovery_outside_losing_box(tmp_path):
    case = _case()
    s = run.audit_fold(tmp_path, case, "test")
    scores = s["results"]
    assert scores["local_block"]["overall"] == scores["local"]["overall"] == 1
    assert scores["local_block"]["pattern"] == scores["full"]["overall"] == 0
    assert scores["local"]["outside"] == 1
    trial = sealed_read(tmp_path / "1/control.json")["result"]
    assert trial["full"] == pytest.approx(s["incumbent"])
    assert trial["local_block"] < case["variants"][1]["before"]
    assert trial["local_block"] > s["incumbent"]
    assert s == run.audit_fold(tmp_path, case, "test")
    with pytest.raises(ValueError, match="Upstream"):
        run.audit_fold(tmp_path, case, "other")
    assert run.audit_fold(
        tmp_path, {"variants": [], "reason": "no evidence"}, "test"
    ) == {"abstention": "no evidence"}


def test_archive_outcomes_cannot_change_screen(tmp_path):
    case = _case()
    case["variants"][0]["after"] += 0.02
    with pytest.raises(ValueError, match="archived"):
        run.audit_fold(tmp_path, case, "test")
    before = sealed_read(tmp_path / "1/screen.json")
    run.audit_fold(tmp_path, _case(), "test")
    assert before == sealed_read(tmp_path / "1/screen.json")
    case = _case()
    case["variants"][0]["before"] += 0.02
    with pytest.raises(ValueError, match="at start"):
        run.audit_fold(tmp_path, case, "test")


def test_refuse_changed_control_scope():
    q = panel()
    with pytest.raises(ValueError, match="different start"):
        run._verify(q, q.initial, panel(w=0.0).bound(["d"]))
    with pytest.raises(ValueError, match="frozen"):
        run._verify(q, q.initial | {"d": 0}, q.bound(["b"]))
    box = {k: [v, v] for k, v in q.initial.items()}
    with pytest.raises(ValueError, match="Outside"):
        run._verify(q, q.initial | {"d": 0}, q.bound(["d"], box=box))


def test_loss_only_optimization_can_erase_a_mechanism(tmp_path):
    case = _case()
    # Each model can change only y. The weaker one cannot repair its w.
    for v in case["variants"]:
        v.update(
            free=["b"], after=v["before"], recovered=v["spec"]["formula"]["parameters"]
        )
    scores = run.audit_fold(tmp_path, case, "test")["results"]["full"]
    assert scores["patterns"] == 2
    assert scores["overall"] == scores["patterns_lost_overall"] == 1
    assert scores["pattern"] == 0
