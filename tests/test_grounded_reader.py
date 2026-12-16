"""Policy checks using invented vocabulary, counterexamples and renamed channels."""

import json
from copy import deepcopy

import pytest

from autoformalism.research import grounded_reader as reader
from scripts import run_grounded_reader as batch

POLICY = {"value": "unspecified", "evidence": "none"}
GROUPS = {
    "targets": ["mass", "meter"],
    "external_inputs": ["dial", "pulse"],
    "auxiliaries": ["base"],
    "fixed_covariates": [],
}
TEXT = """Predict the mass and the actuator meter from dial and pulse.
base(t): baseline loss rate.
Explain how the actuator regulates delayed loss from the vessel.
Use both inputs in the equations.
Use causal initialization."""
DECLARATION = {
    "driver": "meter",
    "stock": "mass",
    "endpoint": "latent",
    "baseline": "base",
    "kind": "delayed_removal",
}


def _answer(role):
    return {
        "relation": {
            "kind": role["kind"],
            **{
                key: {
                    "channel": val,
                    "source": {"latent": "none", "base": "L2"}.get(val, "L1"),
                }
                for key, val in role.items()
                if key != "kind"
            },
        }
    }


def _base(relation):
    rows = [
        {
            "trajectory_id": "train_internal",
            "time": [0],
            "covariates": {},
            "inputs": {key: [1] for key in GROUPS["external_inputs"]},
            "targets": {key: [107165.0] for key in GROUPS["targets"]},
            "auxiliaries": {"base": [1]},
        }
    ]
    asked = {
        "mechanisms": {"obligations": [{"evidence": ["L3"]}]},
        "conditions": {
            "nonnegative": dict.fromkeys(GROUPS["targets"], POLICY),
            "hidden_preparation": POLICY,
            "initial_reading": POLICY,
            "causal_initialization": {"value": "explicit", "evidence": "L5"},
        },
        "inputs": {
            key: {"value": "required", "evidence": "L4"}
            for key in GROUPS["external_inputs"]
        },
    }
    return rows, {
        "answers": asked,
        "initial": deepcopy(asked),
        "bindings": {"m1": {"relation": relation}},
        "followups": {"m1.baseline": {"choice": "none", "support": "L2"}},
    }


def test_reopen_external_route_only_with_independent_role_evidence():
    path = {"kind": "delayed_path", "driver": "dial", "endpoint": "mass"}
    rows, base = _base(path)
    saved = deepcopy(base)
    args = TEXT, rows, base
    a, b, _, _ = reader.repair(*args)
    assert b["m1"]["relation"] == reader.UNRESOLVED
    assert reader.clauses.assemble(TEXT, rows, a, b)["issues"]
    reply = _answer(DECLARATION)
    a, b, _, _ = reader.repair(*args, {"m1": reply})
    assert b["m1"]["relation"] == DECLARATION
    assert base == saved
    reply["relation"]["driver"]["source"] = "none"
    assert reader.repair(*args, {"m1": reply})[1]["m1"]["relation"] == reader.UNRESOLVED
    with pytest.raises(ValueError):
        reader.repair(*args, {})
    reply["relation"]["stock"]["channel"] = "external"
    with pytest.raises(ValueError):
        reader.repair(*args, {"m1": reply})


def test_no_semantic_edit_from_generic_control_or_unresolved_statement():
    path = {"kind": "delayed_path", "driver": "dial", "endpoint": "mass"}
    rows, base = _base(path)
    for phrase in ("a delayed adjustment", "a loss", "delayed loss if active"):
        out = reader.repair(
            TEXT.replace("delayed loss", phrase),
            rows,
            base,
            {"m1": _answer(DECLARATION)},
        )
        assert out[1]["m1"]["relation"] == reader.UNRESOLVED
    _, base = _base(reader.UNRESOLVED)
    result = reader.repair(
        TEXT, rows, base, {"m1": {"relation": {"kind": "no_requirement"}}}
    )
    assert result[1]["m1"]["relation"] == reader.UNRESOLVED


def test_unique_cited_declaration_only_and_name_invariance():
    for label in ("q", "speed", "A91"):
        rows, base = _base(DECLARATION | {"baseline": "none"})
        rows[0]["auxiliaries"] = {label: [1]}
        text = TEXT.replace("base(", label + "(")
        repaired = reader.repair(text, rows, base)
        assert repaired[1]["m1"]["relation"]["baseline"] == label
        unclear = text.replace("loss rate", "loss rate if needed")
        assert (
            reader.repair(unclear, rows, base)[1]["m1"]["relation"]["baseline"]
            == "none"
        )
        rows[0]["auxiliaries"]["another"] = [1]
        unclear = text + "\nanother: baseline removal rate"
        assert (
            reader.repair(unclear, rows, base)[1]["m1"]["relation"]["baseline"]
            == "none"
        )


@pytest.mark.parametrize(
    "middle",
    [
        "The available auxiliaries are V and W.",
        "Use only selected inputs.",
        "Ignore pulse.",
        "The inputs are optional.",
        "Take a subset of the inputs.",
    ],
)
def test_collective_scope_requires_unique_antecedent(middle):
    names = {"dial", "pulse"}
    lines = {
        "L1": "The external inputs are pulse and dial.",
        "L2": middle,
        "L3": "Include these inputs in the model.",
    }
    assert reader._collective(lines, names, None) is None
    assert reader._collective({"L3": lines["L3"]}, names, None) is None
    lines["L2"] = "Records have irregular time intervals."
    assert reader._collective(lines, names, None) == "L3"
    assert reader._collective(lines, names | {"switch"}, None) is None
    assert reader._collective(lines, names, {"scope": "unclear"}) is None


@pytest.mark.parametrize(
    "statement",
    [
        "Available input dial.",
        "No response to dial.",
        "An effect of dial may be included.",
        "Only if active, model the effect of dial.",
        "The model excludes an effect of dial.",
        "The model is allowed to include an effect of dial.",
    ],
)
def test_availability_or_conditional_path_never_requires_input(statement):
    obj = {"inputs": {"dial": POLICY}}
    role = {"kind": "path", "driver": "dial", "endpoint": "level"}
    reader._inputs({"L1": statement}, obj, deepcopy(obj), [(role, ["L1"])], None, [])
    assert obj["inputs"]["dial"] == POLICY


def test_no_sign_by_count_or_inheritance_from_another_quantity():
    data = {
        "channels": {"targets": ["sensor"]},
        "lines": {
            "L1": "Read sensor as the level.",
            "L2": "Represent nonnegative storage.",
        },
    }
    role = {"kind": "isolated_storage", "endpoint": "sensor"}
    for kind, quantity, expected in [
        ("path", "level", False),
        ("isolated_storage", "signed deviation", False),
        ("isolated_storage", "level", True),
    ]:
        doc = deepcopy(data)
        doc["lines"]["L1"] = doc["lines"]["L1"].replace("level", quantity)
        obj = {"conditions": {"nonnegative": {"sensor": POLICY}}}
        reader._storage_sign(doc, [(role | {"kind": kind}, ["L2"])], obj, None, [])
        assert (
            obj["conditions"]["nonnegative"]["sensor"]["value"] == "explicit"
        ) == expected


def test_merge_only_one_explicitly_enumerated_balance():
    role = {"kind": reader.COMPOSITE, "endpoint": "stock"}
    rows = [(role, [f"L{i}"]) for i in range(2, 5)]
    lines = {
        "L1": "Model the balance with three terms.",
        "L2": "A source.",
        "L3": "Exchange with another region.",
        "L4": "Transport from outside.",
    }
    assert reader._merge_facets(lines, deepcopy(rows), []) == [(role, list(lines))]
    assert reader._merge_facets(lines | {"L3": "A second source."}, rows, []) == rows
    assert (
        reader._merge_facets(lines | {"L1": "Independent balances."}, rows, []) == rows
    )


def test_separate_sign_needs_target_and_constraint_citations():
    data = {
        "channels": {"targets": ["fill"]},
        "lines": {
            "L1": "Observe the level fill.",
            "L2": "Represent storage with a local balance.",
            "L3": "Maintain storage nonnegative.",
        },
    }
    rows = [({"kind": "isolated_storage", "endpoint": "fill"}, ["L2"])]
    good = {"target": "fill", "rule": "L3", "source": "L1"}
    for reply in (good, None, good | {"source": "L2"}, good | {"target": "unclear"}):
        obj = {"conditions": {"nonnegative": {"fill": POLICY}}}
        reader._storage_sign(data, rows, obj, reply, [])
        expected = "explicit" if reply == good else "unresolved"
        assert obj["conditions"]["nonnegative"]["fill"]["value"] == expected


def test_blind_question_and_symbol_support(tmp_path):
    item = {"channels": GROUPS, "evidence": ["L3"], "text": TEXT, "label": "private"}
    index = batch.prepare(tmp_path, {}, {}, {"secret": item})
    manifest = batch.transport._load(tmp_path / "review")
    assert "secret" not in str(manifest) and "private" not in str(manifest)
    assert (
        batch.prepare(tmp_path, {}, {}, {"secret": item | {"label": "changed"}})
        == index
    )
    packet = batch.transfer_packet(item)
    assert not set(json.loads(packet["messages"][1]["content"])) - {
        "lines",
        "channels",
        "highlighted",
    }
    assert reader.unpack(packet, _answer(DECLARATION)) == (DECLARATION, [])
    assert not reader.audit.mentions("extension or AX", "X")
    assert not reader.audit.mentions("value or PULSE", "pulse")
    reply = _answer(DECLARATION)
    reply["relation"]["driver"]["channel"] = "mass"
    assert reader.unpack(packet, reply)[1]


def test_swapped_roles_with_valid_symbol_citations_still_blocked():
    rows, base = _base({"kind": "delayed_path", "driver": "dial", "endpoint": "mass"})
    swap = _answer(DECLARATION | {"driver": "mass", "stock": "meter"})
    result = reader.repair(TEXT, rows, base, {"m1": swap})
    assert not result[3]["m1"]["problems"]  # both symbols appear in L1
    assert result[1]["m1"]["relation"] == reader.UNRESOLVED
    unclear = TEXT.replace("the mass", "the actuator mass")
    result = reader.repair(unclear, rows, base, {"m1": _answer(DECLARATION)})
    assert result[1]["m1"]["relation"] == reader.UNRESOLVED


def test_a_collective_instruction_does_not_resolve_an_upstream_veto():
    lines = {
        "L1": "The external inputs are dial and pulse.",
        "L2": "Include these inputs in the equations.",
    }
    earlier = {"inputs": dict.fromkeys(["dial", "pulse"], POLICY)}
    claim = {"value": "unresolved", "evidence": "L1"}
    review = {"scope": "all", "source": "L1", "rule": "L2"}
    for response, expected in [
        (claim, "required"),
        ({"value": "forbidden", "evidence": "L3"}, "unresolved"),
        (None, "unresolved"),
    ]:
        current = deepcopy(earlier)
        current["inputs"]["pulse"] = claim
        reader._inputs(
            lines, current, earlier, [], review, [], {"inputs.pulse": response}
        )
        assert current["inputs"]["pulse"]["value"] == expected
    for exception in (
        "Use pulse only.",
        "Do not feed pulse to any equation.",
        "You may omit either.",
        "pulse is prohibited.",
    ):
        assert (
            reader._collective(lines | {"L3": exception}, {"dial", "pulse"}, review)
            is None
        )


def test_transfer_scores_require_verified_citations(tmp_path, monkeypatch):
    from scripts import score_grounded_reader as score

    item = {"channels": GROUPS, "evidence": ["L3"], "text": TEXT}
    examples = {"unit": item}
    index = batch.prepare(tmp_path, {}, {}, examples)
    reply = _answer(DECLARATION)
    monkeypatch.setattr(
        batch.earlier.study.cohort, "complete", lambda _: {"p00": reply}
    )
    paired, decisions = score.collect(tmp_path, index, examples)
    assert not paired
    assert (tmp_path / "transfer-decisions.json").is_file()
    labels = {
        "unit": {
            "relation": DECLARATION,
            "support": {"driver": ["L1"], "stock": ["L1"], "baseline": ["L2"]},
        }
    }
    assert score.transfer_scores(tmp_path, decisions, labels) == {
        "total": 1,
        "match": 1,
        "supported": 1,
        "unsupported_positive": 0,
    }
    reply["relation"]["driver"]["source"] = "none"
    _, other = score.collect(tmp_path / "negative", index, examples)
    assert not other["tasks"]["unit"]["accepted"]
    assert score.transfer_scores(tmp_path / "negative", other, labels)["supported"] == 0


def test_collection_uses_existing_batch_and_handles_timeout(tmp_path, monkeypatch):
    from scripts import finish_grounded_reader as report

    events = []

    def wait(path, deadline):
        assert path == tmp_path / "review" and deadline > 0
        events.append("wait")

    def score(path, fetch):
        assert path == tmp_path and fetch
        events.append("fetch")
        return {"complete": True, "arms": {}}

    monkeypatch.setattr(batch.earlier.study.controller, "wait_until_complete", wait)
    monkeypatch.setattr(report.study, "score", score)
    monkeypatch.setattr(report, "render", lambda path, _: path / "REPORT.html")
    assert report.finish(tmp_path, wait_minutes=3) == tmp_path / "REPORT.html"
    assert events == ["wait", "fetch"]
    with pytest.raises(ValueError):
        report.finish(tmp_path, wait_minutes=-1)

    def stopped(*args):
        raise TimeoutError("No result")

    monkeypatch.setattr(batch.earlier.study.controller, "wait_until_complete", stopped)
    with pytest.raises(TimeoutError):
        report.finish(tmp_path, wait_minutes=3)
    assert events == ["wait", "fetch"]


def test_report_escapes_examples_and_compares_both_phases(tmp_path):
    from autoformalism.rebuttal.prefit_replay import sealed_write
    from scripts import finish_grounded_reader as report

    item = {"channels": GROUPS, "evidence": ["L3"], "text": TEXT}
    index = batch.prepare(tmp_path, {}, {}, {"example": item})
    scores = {}
    for phase in ("before", "runtime", "combined"):
        row = {
            "text": "text",
            "decision": {"issues": [], "evidence": {}},
            "clauses": {"L1": "a <sample>"},
            "reviews": {},
            "checks": {},
            "corrections": ["<script>sample</script>"],
            "raw": {},
        }
        record = {
            "candidate": False,
            "expected": 1,
            "returned": 1,
            "correct": 1,
            "init": True,
            "inputs": {"dial": True},
            "exact": True,
            "rule_accepted": False,
            "expanded_exact": True,
            "additional": {},
            "missing": [],
            "extra": [],
            "label": "path",
            "status": "unsupported",
        }
        root = tmp_path / phase
        key = "example/original"
        frozen = sealed_write(root / "interpretations.json", {"tasks": {key: row}})
        digest = frozen["artifact_sha256"]
        sealed_write(
            root / "comparison.json", {"readings": digest, "tasks": {key: record}}
        )
        sealed_write(
            root / "citations.json",
            {
                "readings": digest,
                "reference": "ref",
                "tasks": {key: {"cited": {"dial": True}}},
            },
        )
        scores[phase] = {"hash": digest}
    scores.pop("before")
    summary = {"plan": index["artifact_sha256"], "arms": scores}
    sealed_write(tmp_path / "runtime-only.json", summary)
    old = tmp_path / "before"
    text = report.render(tmp_path, old).read_text()
    assert "Saved replies only" in text and "&lt;script&gt;" in text
    assert "Unfamiliar descriptions" not in text
    frozen = sealed_write(
        tmp_path / "transfer-decisions.json",
        {
            "review": index["artifact_sha256"],
            "tasks": {"example": {"relation": DECLARATION, "issues": []}},
        },
    )
    sealed_write(
        tmp_path / "transfer-scores.json",
        {
            "frozen": frozen["artifact_sha256"],
            "tasks": {
                "example": {
                    "expected": "delayed_removal",
                    "match": True,
                    "supported": True,
                }
            },
            "summary": {
                "total": 1,
                "match": 1,
                "supported": 1,
                "unsupported_positive": 0,
            },
        },
    )
    sealed_write(tmp_path / "summary.json", summary)
    text = report.render(tmp_path, old).read_text()
    assert "New replies included" in text and "Unfamiliar descriptions" in text
    assert "actuator regulates delayed loss" in text
    assert "<script>" not in text


def test_mapping_order_renaming_and_heading_changes_are_semantic_invariants():
    from scripts.check_grounded_invariance import check

    rows, base = _base(DECLARATION | {"baseline": "none"})
    assert all(check(TEXT, rows, base).values())
    with pytest.raises(ValueError, match="collide"):
        check(TEXT + "\nUnused quantity1.", rows, base)


def test_only_one_legal_role_substitution_and_no_new_channel():
    from autoformalism.research.role_completion import complete

    item = {"channels": GROUPS, "text": TEXT, "evidence": ["L3"]}
    packet = batch.transfer_packet(item)
    bad = _answer(DECLARATION | {"endpoint": "meter"})
    original = deepcopy(bad)
    corrected, key = complete(packet, bad)
    assert key == "endpoint" and corrected == _answer(DECLARATION)
    assert bad == original and complete(packet, corrected) == (corrected, None)
    # With a third measured quantity there is no unique replacement.
    third = item | {
        "channels": GROUPS | {"targets": ["meter", "mass", "rate"]},
        "text": TEXT + "\nMeasure the total rate.",
    }
    assert complete(batch.transfer_packet(third), bad) == (bad, None)
    # A broken citation cannot be used to force the other roles.
    bad["relation"]["stock"]["source"] = "none"
    assert complete(packet, bad) == (bad, None)
    twice = _answer(DECLARATION | {"stock": "meter", "endpoint": "meter"})
    assert complete(packet, twice) == (twice, None)
    assert complete(packet, None) == (None, None)
