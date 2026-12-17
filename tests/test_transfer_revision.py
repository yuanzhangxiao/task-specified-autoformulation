"""The same revision applies to new systems without any prior graph edit."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import (
    indirect_refit,
)
from autoformalism.research import (
    transfer_design as design,
)
from autoformalism.research import (
    transfer_revision as rev,
)
from scripts import run_candidate_revisions as runner
from tests.test_area_bound import _data
from tests.test_heat_transfer import study


def test_ordinary_heat_fit_revision_and_immutable_resume(tmp_path, monkeypatch):
    c, s, t, p, refs = study()
    before = deepcopy((c, s, t, p, refs))
    e = indirect_refit._engine(c, s, t, 4)
    fit, data = e.replay({"parameters": p})
    packet = {"contract": c, "train": t}
    record = {"fit": fit, "decision": {"action": "retain"}, "curves": data["curves"]}

    def audit(**kwargs):
        return runner.parent_transfer(
            tmp_path, "parent", "root", packet, s, record, **kwargs
        )

    assert audit() is None
    record["numerical_agreement"] = True
    result = audit()
    assert (c, s, t, p, refs) == before
    assert result["training_only"] and not result["promoted"]
    (path,) = result["paths"]
    assert path["action"] == "review_revised_equations"
    assert path["passing"] == ["parallel_cooperative"]
    assert path["families"]["parallel_cooperative"]["passing_starts"] == 2
    saved = sealed_read(tmp_path / "transfer/parent.json")["result"]
    children = saved["paths"][0]["children"]
    assert len(children) == 5
    for child in children:
        assert len(child["trials"]) == 2
        for trial in child["trials"]:
            if trial["status"] == "review_child":
                assert trial["cut"]["passed"] and trial["other_channels_unchanged"]
                assert not any(trial["lost"]) and not trial["response_regressions"]
                assert all(x["adequate"] for x in trial["responses"])
    with pytest.raises(ValueError, match="Invalid transfer"):
        rev.summary(saved | {"promoted": True})
    monkeypatch.setattr(rev, "run", lambda *a: pytest.fail("repeated fit"))
    assert audit() == result == audit(scoring=True)
    with pytest.raises(ValueError, match="receipt"):
        runner.parent_transfer(
            tmp_path, "parent", "changed", packet, s, record, scoring=True
        )


def test_adequate_parent_and_isolated_readout():
    e, proposal, _, _ = _data()
    p = proposal["parameters"]
    report = rev.candidate_fitting._describe(e, *e.replay({"parameters": p}))
    result = rev.run(e.contract, e.spec, e.train, p, [report])
    (path,) = result["paths"]
    assert path["path"]["readout"] == "draw"
    assert path["children"] == [] and path["reason"] == "no_isolated_amplitude_mismatch"


@pytest.mark.parametrize(
    "rhs",
    [
        "(bias - abs(conductance)*(core+room) - room)/3",
        "(abs(conductance)*(core + bias) - room)/3",
        "(bias + conductance*core**2 - room)/3",
        "(bias + conductance*core - room + power)/3",
        "(bias + conductance*core - room + coil)/3",
    ],
)
def test_reject_shared_or_nonlinear_gains_and_bypasses(rhs):
    c, s, _, p, _ = study()
    s["formula"]["equations"]["room"] = rhs
    for v in ("power", "coil"):
        if v in rhs:
            s["graph"]["sources"]["room"].append(v)
    assert not design.inventory(c, s, set(p))


def test_unresolved_and_incomparable_evidence_never_spends_revision_budget(monkeypatch):
    c, s, t, p, refs = study()
    monkeypatch.setattr(
        rev, "_options", lambda *a: pytest.fail("wrongly opened revision")
    )
    with pytest.raises(ValueError, match="training fold"):
        rev.run(c, s, t[::-1], p, refs)
    with pytest.raises(ValueError, match="train"):
        rev.run(c, s, [t[0] | {"trajectory_id": "test_011"}, *t[1:]], p, refs)
    e = indirect_refit._engine(c, s, t, 4)
    (path,) = design.inventory(c, s, set(p))
    pairs = design.contrasts(path, refs[0])
    assert not design.assess(e, path, p | {"conductance": 0}, refs, pairs)["excluded"]
    tiny = design.assess(e, path, p | {"conductance": 1e-18}, refs, pairs)
    assert not tiny["excluded"] and tiny["reason"] == "unresolved gain response"
    grid = design._grid

    def disagree(*args):
        record = grid(*args)
        if args[-1] == 8:
            record["status"] = "open"
        return record

    monkeypatch.setattr(design, "_grid", disagree)
    result = rev.run(c, s, t, p, refs)
    assert result["paths"][0]["analysis"]["reason"] == "grid_disagreement"


def test_equal_rate_followup_requires_consistent_protected_improvement():
    trial = {
        "status": "declined",
        "search": {"terminal_matches": True},
        "other_channels_unchanged": True,
        "cut": {"passed": True},
        "reasons": [],
        "lost": [["pulse/y/a/b"]],
        "response_regressions": [],
        "fit": {"parameters": {"r": 0.1, "q": 0.1}},
        "responses": [
            {
                "sign_ok": True,
                "waveform": 0.3,
                "peak": 0.24,
                "driver": "pulse",
                "target": "y",
                "on": "a",
                "off": "b",
                "predicted": 0.76,
                "observed": 1.0,
            }
        ],
    }
    other = deepcopy(trial)
    control = {"responses": [{"peak": 0.33}], "status": "declined"}
    entry = {
        "path": {"rate_parameter": "r"},
        "children": [
            {"family": "cascade", "active": ["r", "q"], "trials": [trial, other]},
            {"family": "unchanged", "trials": [control, control]},
        ],
    }
    assert rev._extend(entry)
    other["fit"]["parameters"]["q"] = 0.3
    assert not rev._extend(entry)
    other["fit"]["parameters"]["q"] = 0.1
    other["lost"] = [["another_event"]]
    assert not rev._extend(entry)
    other["lost"] = [[]]
    other["search"]["terminal_matches"] = False
    assert not rev._extend(entry)
    other["search"]["terminal_matches"] = True
    control["status"] = "review_child"
    assert not rev._extend(entry)


def test_tiny_but_free_nuisance_direction_is_not_lost():
    c, s, rows, p, _ = study()
    rows = rows[:-1]
    p = p | {"bias": 0.0}
    for factor in (1.0, 1e-20):
        s["formula"]["equations"]["room"] = (
            f"(0.92 + bias*{factor} + conductance*core - room)/3"
        )
        e = indirect_refit._engine(c, s, rows, 8)
        (path,) = design.inventory(c, s, set(p))
        report = rev.candidate_fitting._describe(e, *e.replay({"parameters": p}))
        pairs = design.contrasts(path, report)
        result = design.assess(e, path, p, [report], pairs)
        assert result["reason"] == "open_relaxation" and not result["excluded"]
