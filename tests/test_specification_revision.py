"""The same input-response diagnostic with and without identifying variation."""

from copy import deepcopy

import pytest

from autoformalism.research import specification_revision as rev


def _events():
    return [
        {
            "trajectory_id": f"train_{v}",
            "time": [0, 1, 2, 3],
            "inputs": {"x": [0, v, 0, 0], "b": [0] * 4},
            "targets": {"q": [10, 10 + v, 10 + 2 * v, 10 + v]},
            "auxiliaries": {"f": [4] * 4},
            "covariates": {"z": 3},
        }
        for v in (0, 1)
    ]


def _evidence(rows, error=0.1, init="common_hidden_preparation"):
    return rev.screen(rows, initialization=init, errors={"q": error})["x"]


def _diagnose(e):
    return {k: rev.decide(c, e) for k, c in rev.variants("x").items()}


def test_history_deduction_and_automatic_revisions():
    rows = _events()
    ev = _evidence(rows)
    assert ev == _evidence(rows[::-1])
    d = _diagnose(ev)
    w = ev["excluded"][rev.NOW]["q"]
    assert w["time"] == 2 and w["driver_values"] == [0, 0] and w["error_bound"] == 1
    assert d["reference"]["action"] == "preserve"
    assert (
        d["incorrect"]["action"]
        == d["over_restrictive"]["action"]
        == "propose_relaxation"
    )
    assert d["incomplete"]["action"] == "propose_missing_response"
    assert d["ambiguous"]["action"] == "resolve_ambiguity"
    assert all(
        r["proposal"] == [[rev.PAST]] and r["required_history"] == ["q"]
        for r in d.values()
    )
    assert rows == _events()
    # An auxiliary difference *after* the witness cannot explain the discrepancy.
    rows[1]["auxiliaries"]["f"][-1] += 1
    assert _evidence(rows)["excluded"] == ev["excluded"]


def test_instantaneous_contrast_does_not_decide_history():
    rows = _events()
    rows[1]["targets"]["q"] = [10, 11, 10, 10]
    e = _evidence(rows)
    d = _diagnose(e)
    assert set(e["excluded"]) == {rev.NONE}
    assert d["ambiguous"]["action"] == "retain_alternatives"
    assert d["over_restrictive"]["confidence"] == "unresolved"
    assert d["incorrect"]["proposal"] == [[rev.NOW, rev.PAST]]
    clause = rev.Clause("x", tuple((h,) for h in rev.ALL))
    assert rev.decide(clause, e)["judgement"] == "some_readings_excluded"


@pytest.mark.parametrize(
    "issue",
    [
        "covariates",
        "inputs",
        "targets",
        "auxiliaries",
        "no_variation",
        "free",
        "prefix",
        "overlap",
    ],
)
def test_unresolved_is_not_acceptance(issue):
    rows = _events()
    b = rows[1]
    if issue == "covariates":
        b[issue]["z"] += 1
    if issue == "inputs":
        b[issue]["b"][2] += 1
    if issue == "targets":
        b[issue]["q"][0] += 1
    if issue == "auxiliaries":
        b[issue]["f"][1] += 1
    if issue == "no_variation":
        b["targets"] = deepcopy(rows[0]["targets"])
    if issue == "prefix":
        b["inputs"]["x"] = [0, 0, 1, 0]
    e = _evidence(
        rows,
        1 if issue == "overlap" else 0.1,
        "free" if issue == "free" else "observed_initial",
    )
    assert not e["excluded"]
    assert all(r["confidence"] == "unresolved" for r in _diagnose(e).values())
    if issue == "prefix":
        assert e["conflict"]["time"] == 1
    if issue == "auxiliaries":
        assert e["contrasts"][rev.NONE]["q"]["other_changes"] == ["f"]


def test_relabeling_preserves_conclusion_and_all_targets_checked():
    rows = _events()
    for i, r in enumerate(rows):
        r["inputs"]["other"] = r["inputs"].pop("x")
        r["targets"]["z2"] = [0, i, 0, 0]
    e = rev.screen(
        rows, initialization="shared_causal_initialization", errors={"q": 0, "z2": 0}
    )["other"]
    d = rev.decide(rev.variants("other")["incomplete"], e)
    assert d["required_responses"] == ["q", "z2"] and d["required_history"] == ["q"]
    with pytest.raises(ValueError, match="another input"):
        rev.decide(rev.variants("x")["reference"], e)


def test_numeric_evidence_never_eliminates_an_interpretation():
    rows = _events()
    rows[1]["auxiliaries"]["f"][1] += 1
    e = _evidence(rows)
    before = _diagnose(e)
    fit = {"fit": {"status": "fitted"}, "audit": {"reasons": []}}
    bad = {"fit": {"status": "fitted"}, "audit": {"reasons": ["failed guard"]}}
    branch = {
        "finding": {"reason": "matched input variation", "driver": "x", "target": "q"},
        "attempts": {"a": bad},
    }
    assert rev.numerical_advice(e, {"a": branch})["confidence"] == "unresolved"
    other = {
        "finding": {
            "reason": "missing route but contrast already explained",
            "driver": "x",
        },
        "attempts": {},
    }
    batch = {"a": branch, "b": branch | {"attempts": {"b": fit, "c": fit}}, "c": other}
    hint = rev.numerical_advice(e, batch)
    assert (
        hint["confidence"] == "numerical_support"
        and hint["action"] == "compare_alternatives"
    )
    assert len(hint["passing_edits"]) == 2 and hint["already_explained"] == ["c"]
    assert _diagnose(e) == before and before["incorrect"]["confidence"] == "unresolved"


def test_bad_evidence_fails_closed():
    for bad in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            _evidence(_events(), bad)
    for readings in [(), ((),), (("unsupported",),), ((rev.NONE,), (rev.NONE,))]:
        with pytest.raises(ValueError):
            rev.Clause("x", readings)
    rows = _events()
    rows[1]["trajectory_id"] = "val_0"
    with pytest.raises(ValueError, match="train"):
        _evidence(rows)


def test_witness_applied_to_alternative_fits_and_data_identity():
    rows = _events()
    e = _evidence(rows)
    curves = [
        {
            "trajectory_id": r["trajectory_id"],
            "time": r["time"],
            "observed": r["targets"],
            "predicted": deepcopy(r["targets"]),
        }
        for r in rows
    ]
    assert all(c["within_contrast_tolerance"] for c in rev.audit_predictions(e, curves))
    curves[1]["predicted"]["q"][2] = 11
    checks = rev.audit_predictions(e, curves)
    assert all(
        c["same_direction"] and not c["within_contrast_tolerance"] for c in checks
    )
    curves[0]["observed"]["q"][2] += 1
    with pytest.raises(ValueError, match="changed"):
        rev.audit_predictions(e, curves)


def test_observations_only_resume_and_changed_data(monkeypatch, tmp_path):
    from scripts import run_specification_revision as study

    rows = _events()
    settings = {
        k: {} for k in ("source", "launchers", "runtime", "abstentions", "releases")
    }
    settings["inputs"] = {
        "test_name": {
            "contract": {
                "targets": ["q"],
                "required_inputs": ["x", "b"],
                "initialization_mode": "observed_initial",
            }
        }
    }

    def inputs(*, suite):
        assert suite
        settings["inputs"]["test_name"]["training"] = study.content_hash(rows)
        return settings, {"test_name": rows}

    monkeypatch.setattr(study.construction, "inputs", inputs)
    result = study.run(tmp_path, None)
    assert result["totals"]["clauses"] == 10 and not result["numerical"]
    assert result == study.run(tmp_path, None)
    rows[0]["targets"]["q"][-1] += 1
    with pytest.raises(ValueError, match="identity"):
        study.run(tmp_path, None)


@pytest.mark.parametrize("kind", rev.ALL)
def test_generated_controls_recover_only_identified_properties(kind):
    """Even exhaustive probes here cannot prove an absence of effects."""
    from itertools import product

    rows = []
    for i, signal in enumerate(product((-1, 0, 1), repeat=3)):
        row = _events()[0]
        row["trajectory_id"] = f"train_{i}"
        row["inputs"]["x"] = [0, *signal]
        y = []
        for t, x in enumerate(row["inputs"]["x"]):
            background = 3 + t
            effect = {
                rev.NONE: 0,
                rev.NOW: 2 * x,
                rev.PAST: sum(row["inputs"]["x"][:t]),
            }
            y.append(background + effect[kind])
        row["targets"]["q"] = y
        rows.append(row)
    e = _evidence(rows, error=0)
    assert kind not in e["excluded"]
    assert set(e["excluded"]) == set(rev.ALL[: rev.ALL.index(kind)])
    for result in _diagnose(e).values():
        if any(kind in reading for reading in result["readings"]):
            assert any(kind in r for r in result["proposal"])


def test_interpreter_replay_keeps_original_and_rejects_changed_question(
    tmp_path, monkeypatch
):
    from scripts import run_specification_revision as study

    rows = _events()
    d = {
        "tasks": {"foo": {"x": {"evidence": _evidence(rows)}}},
        "settings": {"releases": {"foo": "foo"}},
        "artifact_sha256": "diag",
    }
    packet = tmp_path / "foo"
    packet.mkdir()
    (packet / "proposer_prompt.txt").write_text("Public prompt")
    monkeypatch.setattr(study.construction.base, "PUBLIC", tmp_path)
    study.sealed_write(
        tmp_path / "index.json",
        {"requests": "batch", "tasks": {"foo": {"interpretation": "a"}}},
    )
    monkeypatch.setattr(study.language, "request", lambda text, rows: {"body": text})
    monkeypatch.setattr(study.transport.worker, "request", lambda label, body: body)
    monkeypatch.setattr(
        study.transport,
        "_load",
        lambda root: {"requests": {"a": "Public prompt"}, "sha256": "batch"},
    )
    monkeypatch.setattr(
        study.transport, "responses", lambda root: {"a": {"inputs": {"x": "forbidden"}}}
    )
    result = study._interpret(tmp_path, tmp_path, d, {"foo": rows})["tasks"]["foo"][
        "inputs"
    ]["x"]
    assert result["answer"] == "forbidden" and result["decision"]["proposal"] == [
        [rev.PAST]
    ]
    (packet / "proposer_prompt.txt").write_text("Changed question")
    with pytest.raises(ValueError, match="request differs"):
        study._interpret(tmp_path, tmp_path, d, {"foo": rows})
