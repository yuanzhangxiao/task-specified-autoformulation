"""Validate the public language independently of the held-out studies."""

import json

import pytest

from autoformalism.research import formal_language as lang

DATA = {
    "lines": {
        "L1": "Blue current A and red current B supply a circuit.",
        "L2": "Measure load C and infer an unobserved flux D.",
        "L3": "Model the effect of blue current on load.",
    },
    "channels": {
        "external_inputs": ["A", "B"],
        "targets": ["C"],
        "auxiliaries": [],
        "fixed_covariates": [],
    },
    "secret": "held-out",
}
INITIAL = {
    "quantities": {
        "supplied": {"A": "blue current", "B": "invented word", "C": "load"},
        "hidden": [{"symbol": "D", "phrase": "unobserved flux"}],
    },
    "instructions": {"effects": [{"force": "required", "evidence": "L3"}]},
}


def test_grounding_hidden_unsupported_and_blind():
    for packet in lang.questions(DATA, None).values():
        assert "held-out" not in json.dumps(packet)
    result = lang.interpret(DATA, None, INITIAL)
    assert result["quantities"]["B"]["phrase"] == "B"
    assert result["quantities"]["D"]["group"] == "hidden"
    assert result["quantities"]["A"]["evidence"] == ["L1"]
    assert not result["issues"]
    with pytest.raises(ValueError):
        lang.interpret(
            DATA,
            None,
            INITIAL
            | {"instructions": {"effects": [{"force": "impose", "evidence": "L3"}]}},
        )
    missing = lang.interpret(DATA, None, INITIAL | {"quantities": None})
    assert missing["issues"]
    assert (
        lang.interpret(
            DATA, {"m1": ["L3"]}, INITIAL | {"instructions": {"m1": "optional"}}
        )["claims"]["m1"]["force"]
        == "optional"
    )


def test_reject_extra_duplicate_and_unseen_public_keys():
    with pytest.raises(ValueError):
        lang.questions(DATA, {"m1": ["L10"]})
    with pytest.raises(ValueError):
        lang.questions(DATA | {"channels": DATA["channels"] | {"targets": ["A"]}}, None)
    bad = INITIAL["quantities"] | {"hidden": [{"symbol": "C", "phrase": "load"}]}
    assert lang.interpret(DATA, None, INITIAL | {"quantities": bad})["issues"]


def test_checkpoint_rejects_changed_manifest(tmp_path):
    from scripts import run_formal_reader as run

    q = lang.questions(DATA, None)
    tasks = {"case1": q, "case2": q}
    m = run.prepare(tmp_path, tasks, {}, "1")
    assert len(m["map"]["batch0"]) == 2
    assert run.prepare(tmp_path, tasks, {}, "1") == m
    with pytest.raises(ValueError):
        run.prepare(tmp_path, tasks, {}, "2")


def test_intermediate_language_does_not_imply_observed_state_dynamics():
    from autoformalism.research import formal_relations as rel

    d = lang.interpret(DATA, None, INITIAL)
    names = rel.dictionary(d)
    lookup = {v: k for k, v in names.items()}
    assert "blue current [A]" in names
    for src, dst in (("A", "C"), ("C", "D"), ("D", "C"), ("B", "D")):
        claim = {
            "type": "influence",
            "source": lookup[src],
            "target": lookup[dst],
            "delay": "required",
            "feedback": "unspecified",
        }
        resolved = rel.translate(DATA, d, {"m1": {"relation": claim}})
        assert resolved["m1"]["source"] == src and resolved["m1"]["target"] == dst
        rec = rel.compile_contract(d, resolved)
        assert not rec["issues"]
        assert rec["quantities"]["C"]["equation"] == "unspecified"
        expected = "delayed_path" if src == "A" else "unresolved"
        assert rel.legacy(rec, DATA["channels"])["m1"]["relation"]["kind"] == expected
    assert rel.compile_contract(d, rel.translate(DATA, d, {}))["issues"]
    with pytest.raises(ValueError):
        rel.translate(DATA, d, {"m1": {"relation": claim | {"target": "unknown"}}})


def test_scope_and_conflicts_are_preserved():
    from autoformalism.research import formal_relations as rel

    reading = lang.interpret(DATA, None, INITIAL)
    r = {
        "type": "influence",
        "source": "A",
        "target": "C",
        "delay": "required",
        "feedback": "unspecified",
    }
    reading["claims"]["m2"] = {"force": "forbidden", "evidence": ["L3"]}
    second = r | {"delay": "unspecified"}
    out = rel.compile_contract(reading, {"m1": r, "m2": second})
    assert out["issues"]
    reading["claims"]["m2"]["force"] = "optional"
    out = rel.compile_contract(reading, {"m1": r, "m2": second})
    assert not out["issues"]
    assert rel.project(out["statements"]["m2"]) == {"kind": "no_requirement"}
    assert out["statements"]["m2"]["relation"] == second
    with pytest.raises(ValueError):
        rel.compile_contract(reading, {"m1": r})
    with pytest.raises(ValueError):
        rel.compile_contract(reading, {"m1": r | {"source": "Z"}, "m2": second})


def test_separate_obligation_from_exact_reading_and_nonanswer():
    from scripts import score_formal_reader as score

    first = lang.interpret(DATA, None, INITIAL)
    contract = score.rel.compile_contract(first, {"m1": None})
    truth = {"relation": {"kind": "unresolved"}, "support": {}}
    ref = {"force": "required"}
    assert score.single(contract, truth, ref)["force"]
    assert not score.single(contract, truth, ref)["match"]
    explicit = score.rel.compile_contract(first, {"m1": {"type": "unclear"}})
    assert score.single(explicit, truth, ref)["match"]
    assert not score.single(explicit, truth, ref)["accepted"]


def test_complete_document_counts_extras_and_hidden():
    from scripts import score_formal_reader as score

    reading = lang.interpret(DATA, None, INITIAL)
    influence = {
        "type": "influence",
        "source": "D",
        "target": "C",
        "delay": "required",
        "feedback": "unspecified",
    }
    contract = score.rel.compile_contract(reading, {"m1": influence})
    item = {
        "force": "required",
        "source": "D",
        "target": "C",
        "delay": "required",
        "evidence": "L3",
    }
    truth = {"claims": [item], "hidden": ["D"]}
    assert score.independent(contract, truth)["supported"]
    assert not score.independent(contract, truth | {"hidden": []})["match"]
    assert not score.independent(contract, truth | {"claims": [item, item]})["match"]
    assert not score.independent(
        contract, truth | {"claims": [item | {"force": "optional"}]}
    )["match"]
    assert not score.independent(
        contract, truth | {"claims": [item | {"evidence": "L1"}]}
    )["supported"]


def test_unconfirmed_batch_never_resubmitted(tmp_path, monkeypatch):
    import subprocess
    import time

    from scripts import follow_formal_reader as f

    plan = f.run.prepare(tmp_path, {"x": lang.questions(DATA, None)}, {}, "a")
    calls = []

    def missing(path, action):
        calls.append(action)
        raise subprocess.CalledProcessError(75, "submit")

    def wait(*args):
        raise TimeoutError

    monkeypatch.setattr(f.controller, "wait_until_complete", wait)
    monkeypatch.setattr(f.transport, "remote", missing)
    for _ in range(2):
        with pytest.raises(TimeoutError):
            f.collect(tmp_path, plan, time.monotonic() + 1, submit=True)
    assert calls == ["submit"]
    with pytest.raises(ValueError):
        f._remaining(tmp_path, 1, plan)


def test_no_numeric_columns_pass_the_study_boundary(tmp_path):
    from scripts import run_formal_reader as run

    bad = DATA | {"channels": DATA["channels"] | {"targets": {"C": [12.345]}}}
    with pytest.raises(ValueError, match="public names"):
        run._public_inventory(bad)
    packet = lang.questions(DATA, None)["quantities"]
    packet["messages"][1]["content"] = json.dumps(bad)
    with pytest.raises(ValueError, match="public names"):
        run.prepare(tmp_path, {"case": {"quantities": packet}}, {}, "plan")
    assert not (tmp_path / "batch0/generate.json").exists()


def test_report_separates_optional_direction_from_legacy_label():
    from scripts import report_formal_reader as report
    from scripts import score_formal_reader as score

    reading = lang.interpret(
        DATA, {"m1": ["L3"]}, INITIAL | {"instructions": {"m1": "optional"}}
    )
    effect = {
        "type": "influence",
        "source": "A",
        "target": "C",
        "delay": "unspecified",
        "feedback": "unspecified",
    }
    ref = score.rel.compile_contract(reading, {"m1": effect})
    alt = score.rel.compile_contract(reading, {"m1": effect | {"source": "B"}})
    old = score.single(
        alt,
        {"relation": {"kind": "no_requirement"}, "support": {}},
        {"force": "optional"},
    )
    assert old["match"] and old["joint"] and not report._full_short(alt, ref, old)
    assert report._full_short(ref, ref, old)
    hostile = DATA | {"lines": DATA["lines"] | {"L4": "<script>bad()</script>"}}
    k = "archive/abc"
    result = report._cases(
        {k: {"data": hostile}},
        {k: alt},
        {k: old | {"grounding": {}}},
        {k: ref},
        "archive",
        {k: alt},
        {k: old},
    )
    assert "Earlier label only" in result and "<script>" not in result


def test_audit_does_not_change_endpoints_or_hide_missing_review():
    from scripts import audit_formal_feedback as audit

    relationship = {
        "type": "influence",
        "source": "A",
        "target": "C",
        "feedback": "nonlinear",
        "delay": "required",
    }
    original = {
        "statements": {
            "m1": {"evidence": ["L3"], "force": "required", "relation": relationship}
        },
        "issues": [],
    }
    packet = audit.question(DATA, original)
    assert "relationship" not in json.loads(packet["messages"][1]["content"])
    changed = audit.apply(
        DATA, original, {"m1": {"finding": "absent", "citation": "none"}}
    )
    assert changed["statements"]["m1"]["relation"] == relationship | {
        "feedback": "unspecified"
    }
    assert original["statements"]["m1"]["relation"]["feedback"] == "nonlinear"
    assert audit.apply(DATA, original, None)["issues"]
    assert audit.apply(
        DATA, original, {"m1": {"finding": "required", "citation": "none"}}
    )["issues"]
    with pytest.raises(ValueError):
        audit.apply(DATA, original, {"m1": {"finding": "required", "citation": "L99"}})


def test_role_comparison_ignores_review_metadata_but_checks_optional_participants():
    from scripts.report_formal_reader import _full_short

    claim = {"force": "optional", "relation": {"source": "A", "target": "C"}}
    reference = {"statements": {"m1": claim}, "quantities": {"A": {}, "C": {}}}
    annotation = {"feedback_review": {"finding": "absent", "citation": "none"}}
    result = reference | {"statements": {"m1": claim | annotation}}
    assert _full_short(result, reference, {"match": True})
    assert not _full_short(result, reference, {"match": False})
    result["statements"]["m1"]["relation"] = {"source": "C", "target": "A"}
    assert not _full_short(result, reference, {"match": True})
