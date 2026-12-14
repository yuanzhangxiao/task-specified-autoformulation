"""Unseen wording, attribution, safe parsing and replay of evidence-first reading."""

import json

import pytest

from autoformalism.research import clause_reader as reader

TEXT = """Estimate pressure from an external drive, with an optional buffer.

Explain a delayed response of pressure to
drive. Forcing may also include pulse.
Use both external inputs in the equations. Initialize from causal data only.
- pressure is nonnegative
- buffer is an auxiliary
"""
ROWS = [
    {
        "trajectory_id": "train_002",
        "time": [0, 1],
        "targets": {"pressure": [11.23456, 2]},
        "inputs": {"drive": [0, 1], "pulse": [0, 1]},
        "auxiliaries": {"buffer": [0, 1]},
        "covariates": {},
    }
]


def test_separate_questions_no_answers_or_measurements():
    questions = reader.extract(TEXT, ROWS)
    assert set(questions) == {"inputs", "conditions", "mechanisms"}
    for packet in questions.values():
        data = json.loads(packet["messages"][1]["content"])
        assert set(data) == {"channels", "lines"}
        assert "train_" not in str(packet) and "11.23456" not in str(packet)
        assert data["lines"]["L2"].endswith("to drive.")
        assert data["lines"]["L5"].startswith("Initialize")
    q = questions["mechanisms"]
    assert "delayed_path" not in str(q)
    reader.prior._check(q, {"obligations": []})
    reader.prior._check(q, {"obligations": [{"evidence": ["L1", "L2"]}]})
    for bad in [[], ["L123"], ["invented"], ["none"]]:
        with pytest.raises(ValueError):
            reader.prior._check(q, {"obligations": [{"evidence": bad}]})
    with pytest.raises(ValueError, match="training"):
        reader.extract(TEXT, [ROWS[0] | {"trajectory_id": "val_0"}])


SELECT = {"obligations": [{"evidence": ["L2", "L3"]}]}
PART = {"kind": "delayed_path", "driver": "drive", "endpoint": "pressure"}


def test_followup_depends_on_evidence_and_limits_roles():
    assert not reader.resolve(TEXT, ROWS, {"obligations": []})
    assert not reader.resolve(TEXT, ROWS, None)
    questions = reader.resolve(TEXT, ROWS, SELECT)
    assert list(questions) == ["m1"]
    q = questions["m1"]
    data = json.loads(q["messages"][1]["content"])
    assert list(data["highlighted"]) == ["L2", "L3"]
    assert "delayed_removal" not in data["choices"]
    for v in [PART, {"kind": "unresolved"}, {"kind": "no_requirement"}]:
        reader.prior._check(q, {"relation": v})
    for v in [
        PART | {"driver": "pressure"},
        PART | {"endpoint": "buffer"},
        PART | {"junk": 1},
        {"kind": "path"},
        {"kind": "no_requirement", "driver": "pulse"},
    ]:
        with pytest.raises(ValueError):
            reader.prior._check(q, {"relation": v})


def test_immutable_plan_and_single_follow_up(monkeypatch, tmp_path):
    from scripts import run_clause_reader as run

    cases = {"test/original": ("release", TEXT, ROWS)}
    first = run.prepare(tmp_path, cases, "extract")
    with pytest.raises(ValueError, match="Incomplete"):
        run.prepare(tmp_path, cases, "resolve")
    assert run.prepare(tmp_path, cases, "extract") == first
    sent, received = [], set()

    def remote(path, action):
        if action == "fetch":
            received.add(path.name)
        else:
            sent.append(path.name)

    def status(path):
        mode = "valid" if path.name in received else "pending"
        return {"p00": {"status": mode}}

    monkeypatch.setattr(run.controller, "wait_until_complete", lambda *_: None)
    monkeypatch.setattr(run.transport, "remote", remote)
    monkeypatch.setattr(run.transport, "audit", status)
    monkeypatch.setattr(run.transport, "responses", lambda _: {"p00": SELECT})
    run.follow(tmp_path, cases, float("inf"))
    run.follow(tmp_path, cases, float("inf"))
    assert sent == ["resolve"]
    assert run.prepare(tmp_path, cases, "resolve")["context"]
    with pytest.raises(ValueError, match="Different batch"):
        run.prepare(
            tmp_path, {"test/original": ("release", TEXT + "New.", ROWS)}, "resolve"
        )


SILENT = {"value": "unspecified", "evidence": "none"}
ANSWERS = {
    "inputs": {
        key: {"value": "required", "evidence": "L4"} for key in ["drive", "pulse"]
    },
    "mechanisms": SELECT,
    "conditions": {
        "hidden_preparation": SILENT,
        "initial_reading": SILENT,
        "causal_initialization": {"value": "explicit", "evidence": "L5"},
        "nonnegative": {"pressure": {"value": "explicit", "evidence": "L6"}},
    },
}
BOUND = {"m1": {"relation": PART}}


def test_citations_survive_projection_and_optional_edges_are_not_invented():
    out = reader.interpret(TEXT, ROWS, ANSWERS, BOUND)
    assert out["route"] == "provisional"
    assert out["evidence"]["inputs"]["pulse"]["quote"].startswith("Use both")
    assert out["evidence"]["obligations"]["m1"]["quote"].endswith("include pulse.")
    assert out["candidate"]["required_inputs"] == ["drive", "pulse"]
    assert [p["source"] for p in out["candidate"]["required_paths"]] == ["drive"]
    assert out["reply"]["initialization"] == "causal"
    assert not out["issues"]


@pytest.mark.parametrize("where", ["conditions", "inputs", "mechanisms", "resolve"])
def test_partial_failure_preserves_incumbent(monkeypatch, where):
    monkeypatch.setattr(reader.prior, "incumbent", lambda *_: ("roles", {"kept": 1}))
    answers = ANSWERS if where == "resolve" else ANSWERS | {where: None}
    bindings = {"m1": None} if where == "resolve" else BOUND
    if where == "mechanisms":
        bindings = {}
    out = reader.interpret(TEXT, ROWS, answers, bindings)
    assert out["issues"] and out["contract"] == {"kept": 1}
    assert "candidate" not in out


def test_rejects_surplus_and_unresolved_claims():
    empty = {"obligations": []}
    assert "candidate" not in reader.interpret(TEXT, ROWS, ANSWERS, {})
    for kind in ["unresolved", "no_requirement"]:
        answers = {"m1": {"relation": {"kind": kind}}}
        assert reader.interpret(TEXT, ROWS, ANSWERS, answers)["issues"]
    out = reader.interpret(TEXT, ROWS, ANSWERS | {"mechanisms": empty}, {})
    assert out["issues"] == ["No mechanism identified"]
    many = {"obligations": SELECT["obligations"] * 4}
    out = reader.interpret(
        TEXT,
        ROWS,
        ANSWERS | {"mechanisms": many},
        {f"m{i}": BOUND["m1"] for i in range(1, 5)},
    )
    assert "Repeated mechanism" in out["issues"]
    assert "m4" in out["reply"] and "candidate" not in out


def test_audit_checks_whole_support_sets_without_credit_for_irrelevant_text():
    from scripts.score_clause_reader import evidence_audit

    record = {
        "text": "id",
        "clauses": reader.clauses(TEXT),
        "raw": {"extract": ANSWERS},
        "decision": reader.interpret(TEXT, ROWS, ANSWERS, BOUND),
    }
    ref = {
        "text_sha256": "id",
        "claims": {
            "obligations.delayed_path": [["L2", "L3"]],
            "inputs.drive": [["L2"], ["L4"]],
            "inputs.pulse": [["L1"]],
        },
    }
    result = evidence_audit(record, ref)
    assert result["extracted"]["obligations.delayed_path"]
    assert result["cited"]["inputs.drive"] and not result["cited"]["inputs.pulse"]
    ref["claims"]["obligations.delayed_path"] = [["L1", "L2"]]
    assert not evidence_audit(record, ref)["cited"]["obligations.delayed_path"]
    with pytest.raises(ValueError, match="wording"):
        evidence_audit(record, ref | {"text_sha256": "other"})


def test_end_to_end_score_uses_cached_receipts_and_defers_labels(tmp_path, monkeypatch):
    from scripts import review_interpreted_routes as review
    from scripts import run_clause_reader as run
    from scripts import score_clause_reader as score

    cases = {"demo/original": ("release", TEXT, ROWS)}
    monkeypatch.setattr(run.cohort, "pairs", lambda _: cases)
    packet = tmp_path / "release"
    packet.mkdir()
    (packet / "proposer_prompt.txt").write_text(TEXT)
    monkeypatch.setattr(run.cohort.previous.base, "PUBLIC", tmp_path)
    monkeypatch.setattr(score.previous, "_preview", lambda *_: {"shortlist": ["model"]})
    expected = reader.assemble(TEXT, ROWS, ANSWERS, BOUND)["reply"]

    def audit(path, actual):
        assert (tmp_path / "interpretations.json").is_file()
        assert actual == expected and path == packet
        return {"expected": expected}

    monkeypatch.setattr(review, "audit_reply", audit)
    sent = []
    for stage, responses in [("extract", ANSWERS), ("resolve", BOUND)]:
        idx = run.prepare(tmp_path, cases, stage)
        manifest = run.transport.worker.load_manifest(tmp_path / stage)
        labels = idx["tasks"]["demo/original"]["calls"]

        def reply(_, body, manifest=manifest, labels=labels, responses=responses):
            sent.append(body)
            (k,) = [k for k, i in labels.items() if manifest["requests"][i] == body]
            return {
                "model": body["model"],
                "choices": [
                    {
                        "message": {"content": json.dumps(responses[k])},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"total_tokens": 10},
            }

        for _ in range(2):
            run.transport.worker.transport.run(
                tmp_path / stage,
                "http://127.0.0.1:1234",
                reply,
                read_manifest=run.transport.worker.load_manifest,
            )
    assert len(sent) == 4
    result = score.score(tmp_path, tmp_path)
    assert result["tasks"]["demo/original"]["exact"]
    assert result == score.score(tmp_path, tmp_path)

    from autoformalism.rebuttal.prefit_replay import sealed_read
    from scripts import report_clause_reader as report

    ordered = tmp_path / "kind-first"
    run.kind_first(tmp_path, idx)

    def answer(_, body):
        assert body == sent[-1]
        return {
            "model": body["model"],
            "choices": [
                {
                    "message": {"content": json.dumps(BOUND["m1"])},
                    "finish_reason": "stop",
                }
            ],
        }

    run.transport.worker.transport.run(
        ordered / "resolve",
        "http://127.0.0.1:1234",
        answer,
        read_manifest=run.transport.worker.load_manifest,
    )
    alternate = score.score(tmp_path, tmp_path, kind_first=True)
    assert result["tasks"] == alternate["tasks"]
    frozen = sealed_read(tmp_path / "interpretations.json")
    prompts = report._prompts(tmp_path, frozen)
    page = report._control(tmp_path, frozen, result["tasks"], prompts)
    assert "Type first" in page and "1 role questions" in page
    with pytest.raises(ValueError, match="Different prompts"):
        report._control(tmp_path, frozen, result["tasks"], {})


def test_isolation_and_common_preparation_are_independent_of_channel_spelling():
    text = """Predict nonnegative load from tap. Exclude inflow from remote.
There is a local balance with a threshold and no connection.
Use the initial load reading.
Supply surface and lip as fixed measurements."""
    rows = [
        ROWS[0]
        | {
            "targets": {"load": [5, 6]},
            "inputs": {"tap": [2, 3], "remote": [4, 5]},
            "auxiliaries": {},
            "covariates": {"surface": 10, "lip": 2},
        }
    ]
    answers = {
        "inputs": {
            "tap": {"value": "required", "evidence": "L1"},
            "remote": {"value": "forbidden", "evidence": "L2"},
        },
        "mechanisms": {"obligations": [{"evidence": ["L2", "L3"]}]},
        "conditions": {
            "hidden_preparation": SILENT,
            "causal_initialization": SILENT,
            "initial_reading": {"value": "explicit", "evidence": "L4"},
            "nonnegative": {"load": {"value": "explicit", "evidence": "L1"}},
        },
    }
    relation = {
        "kind": "isolated_storage",
        "area": "surface",
        "threshold": "lip",
        "driver": "tap",
        "endpoint": "load",
    }
    result = reader.interpret(text, rows, answers, {"m1": {"relation": relation}})
    assert result["candidate"]["required_inputs"] == ["tap"]
    assert result["reply"]["initialization"] == "observed"
    wrong = {"m1": {"relation": relation | {"driver": "remote"}}}
    assert reader.interpret(text, rows, answers, wrong)["status"] == "unresolved"


def test_conflicting_roles_or_absent_evidence_block_preview():
    rows = [ROWS[0] | {"targets": ROWS[0]["targets"] | {"reg": [1, 3]}}]
    text = TEXT + "A delayed removal is controlled by reg."
    policy = ANSWERS["conditions"] | {
        "nonnegative": {"reg": SILENT, "pressure": SILENT}
    }
    answers = ANSWERS | {
        "mechanisms": {"obligations": [{"evidence": ["L8"]}]},
        "conditions": policy,
    }
    relation = {
        "kind": "delayed_removal",
        "driver": "reg",
        "stock": "pressure",
        "endpoint": "latent",
        "baseline": "buffer",
    }
    parts = {"m1": {"relation": relation}}
    assert reader.interpret(text, rows, answers, parts)["status"] == "candidate"
    wrong = {"m1": {"relation": relation | {"stock": "reg"}}}
    assert reader.interpret(text, rows, answers, wrong)["issues"]
    policy["causal_initialization"] = {"value": "explicit", "evidence": "none"}
    assert reader.interpret(text, rows, answers, parts)["issues"]


def test_replay_requires_same_evidence_and_same_roles():
    group = {"evidence": ["L2"]}
    alt = {"evidence": ["L3"]}
    groups = [group, group, alt, group, group, group, group]
    answers = ANSWERS | {"mechanisms": {"obligations": groups}}
    bindings = {
        "m1": BOUND["m1"],
        "m2": BOUND["m1"],
        "m3": BOUND["m1"],
        "m4": {"relation": PART | {"driver": "pulse"}},
        "m5": {"relation": {"kind": "unresolved"}},
        "m6": {"relation": {"kind": "unresolved"}},
        "m7": None,
    }
    new, parts, drops = reader.collapse_identical(answers, bindings)
    assert drops == ["m2"]
    assert parts["m2"] == bindings["m3"] and parts["m6"] is None
    assert len(groups) == 7 and len(new["mechanisms"]["obligations"]) == 6
    assert "Repeated mechanism" in reader.assemble(TEXT, ROWS, new, parts)["issues"]
    only = ANSWERS | {"mechanisms": {"obligations": [group, group]}}
    original = dict(list(bindings.items())[:2])
    new, parts, _ = reader.collapse_identical(only, original)
    assert not reader.assemble(TEXT, ROWS, new, parts)["issues"]
    assert reader.assemble(TEXT, ROWS, only, original)["issues"]


def test_role_order_control_changes_no_prompt_evidence_or_decoding_options(tmp_path):
    from scripts import run_clause_reader as run

    cases = {"demo/original": ("r", TEXT, ROWS)}
    index = run.extract(tmp_path, cases)
    binding = run.resolve(tmp_path, cases, index, {"demo/original": ANSWERS})
    alternate = run.kind_first(tmp_path, binding)
    assert run.kind_first(tmp_path, binding) == alternate
    assert alternate["requests"] != binding["requests"]
    old = run.transport.worker.load_manifest(tmp_path / "resolve")
    new = run.transport.worker.load_manifest(tmp_path / "kind-first/resolve")
    assert old["requests"]["p00"] == new["requests"]["e00"]
    assert json.dumps(old["requests"]["p00"]) != json.dumps(new["requests"]["e00"])
