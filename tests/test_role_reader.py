"""Generic checks of focused public reading without channel spelling rules."""

import json

import pytest

from autoformalism.research import role_reader as reader

TEXT = """Predict inventory, activity, and loss from pulse and switch.
The pulse must affect inventory. The activity regulates loss with a delay.
base is independent of activity. All states must have causal initialization."""
ROWS = [
    {
        "trajectory_id": "train_example",
        "time": [0, 1],
        "targets": {"activity": [2, 3], "inventory": [202.3125, 202], "loss": [1, 3]},
        "inputs": {"pulse": [1, 2], "switch": [2, 0]},
        "auxiliaries": {"base": [1, 2]},
        "covariates": {},
    }
]
SKIP = {"value": "unspecified", "evidence": "none"}
POLICY = {
    "conditions": {
        "causal_initialization": SKIP,
        "initial_reading": SKIP,
        "hidden_preparation": SKIP,
        "nonnegative": dict.fromkeys(ROWS[0]["targets"], SKIP),
    },
    "inputs": {"pulse": {"evidence": "L2", "value": "required"}, "switch": SKIP},
    "mechanisms": {"obligations": [{"evidence": ["L3"]}] * 2},
}
LOSS = {
    "kind": "delayed_removal",
    "driver": "activity",
    "stock": "activity",
    "endpoint": "loss",
    "baseline": "base",
}
PARTS = {k: {"relation": LOSS} for k in ("m1", "m2")}


def test_prompt_does_not_leak_values_or_previous_assignments():
    packets = reader.questions(TEXT, ROWS, POLICY, PARTS)
    assert set(packets) == {
        "m1.driver",
        "m1.stock",
        "m1.endpoint",
        "m1.baseline",
        "inputs.switch",
    }
    for packet in packets.values():
        text = json.dumps(packet)
        assert "202.3125" not in text and "train_example" not in text
    p = packets["m1.stock"]
    ctx = json.loads(p["messages"][1]["content"])
    assert ctx["role"] == "stock" and "driver" not in ctx
    assert set(p["schema"]["properties"]["choice"]["enum"]) == {
        "inventory",
        "activity",
        "loss",
        "unclear",
    }
    with pytest.raises(ValueError):
        reader.questions(TEXT, ROWS, POLICY, {"m1": PARTS["m1"]})


def _answers():
    choices = LOSS | {"stock": "inventory"}
    return {
        **{
            f"m1.{k}": {"choice": v, "support": "L1"}
            for k, v in choices.items()
            if k != "kind"
        },
        "inputs.switch": {"value": "required", "evidence": "L1"},
    }


def test_one_decision_repairs_role_and_causal_reading_without_changing_old_receipts():
    answers, parts, notes = reader.refine(TEXT, ROWS, POLICY, PARTS, _answers())
    assert len(parts) == 1
    item = reader.clauses.assemble(TEXT, ROWS, answers, parts)
    assert item["reply"]["m1"]["stock"] == "inventory"
    assert item["reply"]["initialization"] == "causal"
    assert item["evidence"]["causal_initialization"]["evidence"] == "L5"
    assert not item["issues"]
    assert POLICY["conditions"]["causal_initialization"] == SKIP
    assert PARTS["m1"]["relation"]["stock"] == "activity" and len(notes) == 4


@pytest.mark.parametrize("value", ["activity", "unclear", None])
def test_invalid_role_never_filled_by_elimination(value):
    responses = _answers()
    responses["m1.stock"] = {"choice": value, "support": "L2"} if value else None
    a, b, _ = reader.refine(TEXT, ROWS, POLICY, PARTS, responses)
    assert b["m1"]["relation"] == {"kind": "unresolved"}
    assert reader.clauses.assemble(TEXT, ROWS, a, b)["issues"]


@pytest.mark.parametrize(
    "key,reply",
    [
        ("m1.stock", {"choice": "base", "support": "L2"}),
        ("m1.driver", {"choice": "activity", "support": "L98"}),
        ("inputs.switch", {"value": "forbidden", "evidence": "L91"}),
        ("fake", None),
    ],
)
def test_check_untrusted_followup(key, reply):
    with pytest.raises(ValueError):
        reader.refine(TEXT, ROWS, POLICY, PARTS, _answers() | {key: reply})


def test_contradiction_cannot_be_hidden_by_second_reading():
    text = TEXT + " Never use switch."
    a, b, _ = reader.refine(text, ROWS, POLICY, PARTS, _answers())
    assert a["inputs"]["switch"]["value"] == "unresolved"
    assert reader.clauses.assemble(text, ROWS, a, b)["issues"]


def test_ablation_keeps_incompatible_old_roles_and_duplicates_removed():
    a, b, _ = reader.refine(
        TEXT, ROWS, POLICY, PARTS, _answers(), use_roles=False, use_policy=False
    )
    assert b == {"m1": PARTS["m1"]}
    assert a["inputs"]["switch"] == SKIP


def test_score_after_freeze_and_identical_resume(tmp_path, monkeypatch):
    from autoformalism.rebuttal.prefit_replay import sealed_read
    from autoformalism.staged_topology import content_hash
    from scripts import review_interpreted_routes as review
    from scripts import score_role_reader as score

    root = tmp_path / "experiment"
    packet = tmp_path / "release"
    packet.mkdir()
    (packet / "proposer_prompt.txt").write_text(TEXT)
    monkeypatch.setattr(score.trial.study.cohort.previous.base, "PUBLIC", tmp_path)
    monkeypatch.setattr(
        score.old.previous, "_preview", lambda *_: {"shortlist": ["ok"]}
    )
    key = "demo/original"
    cases = {key: ("release", TEXT, ROWS)}

    def prepare(*_):
        return (
            {"requests": None, "artifact_sha256": "hash"},
            {key: POLICY},
            {key: PARTS},
            {key: reader.questions(TEXT, ROWS, POLICY, PARTS)},
        )

    monkeypatch.setattr(score.trial, "prepare", prepare)
    monkeypatch.setattr(score.trial.study, "receipts", lambda *_: {key: _answers()})

    def audit(*_):
        for arm in active:
            directory = root if arm == "combined" else root / arm
            sealed_read(directory / "interpretations.json")
        return {
            "expected": {
                "initialization": "causal",
                "inputs": {"switch": "required", "pulse": "required"},
                "m1": LOSS | {"stock": "inventory"},
            }
        }

    monkeypatch.setattr(review, "audit_reply", audit)
    support = tmp_path / "citations.json"
    support.write_text(
        json.dumps(
            {
                key: {
                    "text_sha256": content_hash(TEXT),
                    "claims": {"causal_initialization": [["L5"]]},
                }
            }
        )
    )
    active = ["direct"]
    first = score.score(root, cases, tmp_path, support, direct_only=True)
    active = list(score.ARMS)
    out = score.score(root, cases, tmp_path, support)
    assert first["summary"]["direct"] == out["summary"]["direct"]
    assert out == score.score(root, cases, tmp_path, support)
    assert out["summary"]["combined"]["supported"] == 1
    assert out["summary"]["direct"]["expanded"] == 0


@pytest.mark.parametrize(
    "names",
    [
        ["a", "g", "k", "Z", "h", "X"],
        ["meter", "transfer", "lamp", "poll", "report", "trial"],
        ["f10", "f03", "f01", "A1", "A2", "a1"],
    ],
)
def test_relabeling_preserves_legal_choices_and_role_decisions(names):
    """Renaming changes enum order but never the eligible role assignments."""
    import re

    old = ["inventory", "activity", "loss", "base", "switch", "pulse"]
    table = dict(zip(old, names, strict=True))

    def rename(obj):
        if isinstance(obj, dict):
            return {rename(k): rename(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [rename(x) for x in obj]
        if isinstance(obj, str):
            return re.sub(r"\b(?:" + "|".join(old) + r")\b", lambda m: table[m[0]], obj)
        return obj

    source, rows, answers, bindings, focused = rename(
        [TEXT, ROWS, POLICY, PARTS, _answers()]
    )
    rows[0]["targets"] = dict(reversed(rows[0]["targets"].items()))
    a, b, _ = reader.refine(source, rows, answers, bindings, focused)
    assert b["m1"]["relation"] == rename(LOSS | {"stock": "inventory"})
    assert a["conditions"]["causal_initialization"]["value"] == "explicit"
    assert all(v["value"] == "required" for v in a["inputs"].values())


def test_finished_batches_only_no_resubmission(tmp_path, monkeypatch):
    from scripts import finish_role_reader as finish

    (tmp_path / "generate.json").write_text("{}")
    study = finish.trial.study
    calls = []
    monkeypatch.setattr(
        study.transport, "audit", lambda *_: {"p00": {"status": "pending"}}
    )
    monkeypatch.setattr(
        study.transport, "remote", lambda path, verb: calls.append(verb)
    )
    monkeypatch.setattr(study.cohort, "complete", lambda path: calls.append("verified"))
    monkeypatch.setattr(study.controller, "remote_status", lambda path: "PENDING")
    assert not finish.ready(tmp_path, True) and not calls
    monkeypatch.setattr(study.controller, "remote_status", lambda path: "FAILED")
    with pytest.raises(RuntimeError):
        finish.ready(tmp_path, True)
    assert not calls
    monkeypatch.setattr(study.controller, "remote_status", lambda path: "COMPLETED")
    assert not finish.ready(tmp_path, False)
    assert finish.ready(tmp_path, True) and calls == ["fetch", "verified"]
