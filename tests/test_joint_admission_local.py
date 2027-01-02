from dataclasses import replace

import pytest

from scripts.discovery_llm import protocol as p
from scripts.graph_completion import offers, search
from scripts.information_revision.intervals import Intervals
from scripts.joint_admission import admit, edits, fit, local, menu
from tests.test_guarded_completion_policy import control


def test_reopen_rejected_starts_without_reusing_full_reference():
    point = {"slot": "start", "result": {"loss": 0.2}}
    vetoed = {"slot": "second", "result": {"loss": 0.0}, "admissible": False}
    assert admit.reference(point, [vetoed], None) is vetoed
    assert admit.reference(point, [vetoed], point) is point
    assert admit.reference(None, [], None) is None
    good = {"captured": True, "signed_at_peak": True}
    record = {"rows": [good], "mse": 0.1, "design": "v1"}
    assert admit.shape_veto(record, record) == []
    assert admit.shape_veto(
        record, record | {"rows": [good | {"signed_at_peak": False}]}
    ) == ["direction_0"]
    with pytest.raises(ValueError, match="feature definitions"):
        admit.shape_veto(record, record | {"design": "v2"})


def limited(problem, ev, original, starts):
    raw = []
    for v in starts:
        try:
            raw.append(edits.project_fixed(ev.t, v))
        except ValueError:
            continue
    data = {k: [] for k in edits.LIMITS}
    if raw:
        data["fixed"] = raw[:1]
        data["bend"] = list(edits.bends(ev.t, raw[0]))[:1]
    return data, {"screen": {}, "proposals": {}}


def test_matched_menus_cache_and_corruption(tmp_path, monkeypatch):
    problem, base = control()
    first = base["selected"]
    folder = tmp_path / "initial"
    _, receipt = search.train(
        problem, first["model"], folder, tmp_path / "old", "before", incumbent=first
    )
    source = receipt["result"]

    def check(verify=False, **kw):
        return local.train(
            problem,
            folder,
            source,
            "before",
            first["model"],
            tmp_path / "study",
            tmp_path / "store",
            "current",
            verify=verify,
            **kw,
        )

    with pytest.raises(ValueError, match="Incomplete pair"):
        check(old=first)
    with pytest.raises(ValueError, match="parent"):
        check()
    monkeypatch.setattr(menu, "build", limited)
    args = {"old": first, "comparison": first}
    result = check(**args)
    assert check(True, **args) == result
    options, meta = result
    assert options[offers.CONTROL]
    assert 0 < meta["work"]["slots"] <= 4
    assert all(
        meta["expenses"][local.label(loss, k)]["slots"] == 1
        for k in ("fixed", "bend")
        for loss in fit.LOSSES
    )
    assert meta["work"]["audits"] > 0
    starts = admit.read_starts(
        problem, folder, source, "before", first["model"], first
    )[2]
    a = limited(problem, Intervals(problem.data), None, starts)[0]["fixed"][0]
    r = fit.Reference(0.5, (0.5,), 0.5, 0.01)

    def key(name, ref):
        return local.stamps("current", "data", a, ref, name)

    assert key("joint", r) != key("joint", replace(r, mean=0.2))
    assert key("levels", r) == key("levels", replace(r, mean=0.2))
    assert key("levels", r) != key("joint", r)
    file = next((tmp_path / "store").glob("*.json"))
    file.write_text("{}")
    with pytest.raises((KeyError, ValueError)):
        check(True, **args)
    with pytest.raises(ValueError):
        p.load(file)
