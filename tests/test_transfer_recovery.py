"""Training boundaries, provenance and failure controls for upstream recovery."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import (
    decay_refit,
    indirect_refit,
    transfer_revision,
)
from autoformalism.research import (
    transfer_recovery as recovery,
)
from autoformalism.staged_topology import content_hash
from scripts import run_transfer_recovery as runner
from tests.test_heat_recovery import study_pool


def test_sources_share_structure_but_not_equations_or_fold_changes():
    c, s, t, _, (a, b) = study_pool()
    alternative = deepcopy(s)
    alternative["formula"]["parameters"]["efficiency"] = 1.2
    assert recovery.structure(s) == recovery.structure(alternative)
    alternative["formula"]["equations"]["coil"] = "power - coil"
    source = recovery.Source(s, {"base": a["fit"]}, [a])
    with pytest.raises(ValueError, match="Different transfer structures"):
        recovery.run(c, t, {"a": source, "b": recovery.Source(alternative, {}, [b])})
    with pytest.raises(ValueError, match="unique train"):
        recovery.run(c, [t[0] | {"trajectory_id": "validation_001"}], {"a": source})
    with pytest.raises(ValueError, match="differs"):
        recovery.run(
            c,
            t,
            {
                "a": recovery.Source(
                    s, {"bad": a["fit"] | {"formula_sha256": "bad"}}, [a]
                )
            },
        )
    with pytest.raises(ValueError, match="resolutions"):
        recovery.run(
            c,
            t,
            {
                "a": source,
                "b": recovery.Source(
                    s, {}, [b | {"fit": b["fit"] | {"rk4_substeps": 8}}]
                ),
            },
        )
    with pytest.raises(ValueError, match="Unknown transfer path"):
        transfer_revision.run(
            c, s, t, a["fit"]["parameters"], [a], only_path={"memory": "invented"}
        )


def test_ordinary_replays_terminals_and_skips_unsettled_or_failed_trials():
    c, s, t, _, (a, b) = study_pool()
    e = indirect_refit._engine(c, s, t, 4)
    curves = decay_refit.replay(e, a["fit"])[1]
    trial = {"stage": "pooled", "terminal_matches": True, "report": b}
    record = {
        "fit": a["fit"],
        "curves": curves,
        "numerical_agreement": True,
        "decision": {"action": "retain"},
        "attempts": [
            trial,
            trial | {"stage": "protected", "violations": ["wrong sign"]},
            trial | {"terminal_matches": False},
            trial | {"report": a},
            trial | {"stage": "joint", "eligible": False},
            trial | {"stage": "rare_block", "eligible": True},
        ],
    }
    assert recovery.ordinary(c, s, t, record | {"numerical_agreement": False}) is None
    src = recovery.ordinary(c, s, t, record)
    assert src.fits == {"selected": a["fit"], "pooled-0": b["fit"]}
    assert src.anchors == [a]
    alternate = record | {
        "before": b,
        "attempts": [trial | {"stage": "joint", "eligible": True}],
    }
    recovered = recovery.ordinary(c, s, t, alternate)
    assert recovered.anchors == [b, a]
    assert recovered.fits == {"selected": a["fit"], "joint-0": b["fit"]}
    with pytest.raises(ValueError, match="selected transfer"):
        recovery.ordinary(c, s, t, record | {"curves": []})


def test_no_admission_from_one_start_or_only_agreement_at_receiver():
    edit = {"target": "upstream", "downstream": "receiver"}
    values = {"peak": 0.15, "waveform": 0.31, "at_observed_time": 0.85, "observed": 1.0}
    first = {
        "search": {
            "start": 0,
            "terminal_matches": True,
            "starting_parameters": {"rate": 0.1},
        },
        "area_preserved": True,
        "path": {"passed": True},
        "reasons": [],
        "arm": "downstream",
        "upstream_fixed": True,
        "response": dict.fromkeys(edit.values(), values),
    }
    other = first | {
        "search": {
            "start": 1,
            "terminal_matches": True,
            "starting_parameters": {"rate": 0.5},
        }
    }
    assert recovery._agreement([first, other], edit)
    assert not recovery._agreement([first], edit)
    for bad in (
        {"area_preserved": False},
        {"search": first["search"] | {"start": 1}},
        {"upstream_fixed": False},
        {"path": {"passed": False}},
        {"search": {"start": 1, "terminal_matches": False}},
        {"response": first["response"] | {"upstream": values | {"peak": 0.17}}},
        {
            "response": first["response"]
            | {"upstream": values | {"at_observed_time": 1.15}}
        },
    ):
        assert not recovery._agreement([first, other | bad], edit)


def test_no_receiver_search_when_frozen_protection_fails(monkeypatch):
    c, s, t, _, (a, b) = study_pool()

    def forbidden(*args, **kwargs):
        pytest.fail("must reject frozen-channel losses before fitting")

    monkeypatch.setattr(transfer_revision, "run", forbidden)
    src = recovery.Source(s, {"weak": b["fit"]}, [a, b])
    r = recovery.run(c, t, {"test": src})
    assert r["status"] == "no_witness"
    assert "coil" in r["branches"][0]["frozen_losses"]


def test_resume_and_changed_checkpoint(tmp_path, monkeypatch):
    c, s, t, _, (a, _) = study_pool()
    sources = {"normal": recovery.Source(s, {"start": a["fit"]}, [a])}

    def cache(name, thunk):
        return runner.checkpoint(tmp_path, name, content_hash(["fixed", name]), thunk)

    r = recovery.run(c, t, sources, checkpoint=cache)
    assert r["branches"][0]["audited"][0]["passed"]
    monkeypatch.setattr(
        transfer_revision, "run", lambda *args, **kwargs: pytest.fail("refit")
    )
    assert recovery.run(c, t, sources, checkpoint=cache) == r
    with pytest.raises(ValueError, match="Changed frozen transfer pool"):
        recovery.run(c, t, {"changed": sources["normal"]}, checkpoint=cache)

    def switched(name, thunk):
        record = cache(name, thunk)
        if name != "pool":
            shot = next(
                x
                for child in record["paths"][0]["children"]
                for x in child["trials"]
                if x["status"] == "review_child"
            )
            shot["search"]["parameters"]["efficiency"] += 0.001
        return record

    with pytest.raises(ValueError, match="Changed transfer witness"):
        recovery.run(c, t, sources, checkpoint=switched)


def test_wrong_receipt_and_unrelated_inputs_are_refused(tmp_path):
    path = tmp_path / "timing.json"
    r = {"training_only": True, "promoted": False}
    sealed_write(path, {"upstream": "before", "result": r})
    assert runner._read(path, "before") == r
    with pytest.raises(ValueError, match="upstream"):
        runner._read(path, "after")
    with pytest.raises(ValueError, match="Separate recovery"):
        runner.run(tmp_path, tmp_path, tmp_path, tmp_path / "in-place")
    with pytest.raises(ValueError, match="Inconsistent mediated"):
        recovery.mediated({}, {}, [], r, {"timing_sha256": "changed"})


def test_aggregate_budget_can_preclude_any_receiver():
    _, _, _, _, (a, _) = study_pool()
    ref = a | {"nmse": 1 / 3, "per_target": {"coil": 1.0, "shield": 0.0, "room": 0.0}}
    # An 8% increase stays inside the 10% individual cap but exceeds the
    # 5% aggregate allowance even with zero error for the receiver.
    trial = a | {"per_target": ref["per_target"] | {"coil": 1.08}}
    assert recovery._frozen_losses(ref, trial, "room") == {"overall"}


def test_shared_parameter_is_never_swapped():
    _, spec, _, _, _ = study_pool()
    assert recovery._private(spec, "coil") == {"efficiency"}
    eq = spec["formula"]["equations"]
    eq["room"] = f"efficiency * ({eq['room']})"
    assert not recovery._private(spec, "coil")


def test_search_uses_the_union_of_pair_protections_without_editing_history():
    _, _, _, _, (a, b) = study_pool()
    old = a["contrasts"]["pairs"][0]
    last = b["contrasts"]["pairs"][0]
    old.update(sign_ok=True, adequate=True, mandatory=False)
    last.update(sign_ok=False, adequate=False, mandatory=True)
    for seq in ([a, b], [b, a]):
        merged = transfer_revision._search_references(seq)[-1]["contrasts"]["pairs"][0]
        assert merged["sign_ok"] and merged["adequate"] and merged["mandatory"]
    assert not last["sign_ok"] and not last["adequate"] and not old["mandatory"]
    last["on"] = "train_unrelated"
    with pytest.raises(ValueError, match="Inconsistent protected"):
        transfer_revision._search_references([a, b])
