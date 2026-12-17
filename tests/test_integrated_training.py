"""Exercise the integrated decisions and leakage boundaries on small controls."""

from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import audit_integrated_contrasts as review
from scripts import run_integrated_training as pipeline
from tests.test_candidate_fitting import _case
from tests.test_decay_refit import _experiment
from tests.test_integrated_specification import _panel


def _panel_run(tmp_path, monkeypatch, contract, spec, rows):
    """Inject only a synthetic release and a supplied graph. Run the real fitter."""
    name = "phase_c_control"
    release = tmp_path / name
    release.mkdir()
    (release / "proposer_prompt.txt").write_text("control")

    def events(path, split):
        assert path == release and split == "train"
        return rows

    def generate(c, train, limit):
        assert c == contract and len(train) >= 2
        assert spec and limit == 1
        return {
            "candidates": [spec],
            "provenance": [{"spec_sha256": content_hash(spec)}],
        }

    monkeypatch.setattr(pipeline.intake.public, "PUBLIC", tmp_path)
    monkeypatch.setattr(pipeline.intake.public, "events", events)
    monkeypatch.setattr(
        pipeline.prose_reader, "incumbent", lambda *_: ("control", contract)
    )
    monkeypatch.setattr(pipeline.integrated_roster, "generate", generate)
    monkeypatch.setattr(pipeline, "_identity", lambda: {"fixture": 1})
    return lambda root, **kw: pipeline.run(root, name, limit=1, **kw)


def test_launch_resume_forecast_and_fold_exclusion(tmp_path, monkeypatch):
    c, spec, rows = _case()
    rows.append(rows[0] | {"trajectory_id": "train_extra", "targets": {"y": [7] * 4}})
    run = _panel_run(tmp_path, monkeypatch, c, spec, rows)
    root = tmp_path / "study"
    kw = {"omit": ("train_extra",), "calls": 90}
    decision = run(root, **kw)
    assert decision["status"] == "selected" and decision["id"] == "p00"
    assert decision["nmse"] < 1e-15
    assert decision["fits"] == 1 and 0 < decision["work"]["search_calls"] <= 180
    assert decision["work"]["retry_calls"] == 0
    assert sealed_read(root / "plan.json")["input"]["events"] == [
        "train_0",
        "train_1",
        "train_2",
    ]
    model = sealed_read(root / "model.json")
    audit = review.audit(root)
    assert audit["decision"] == decision["artifact_sha256"] and audit["review_only"]
    assert audit["graphs"]["p00"]["status"] == "matched"
    assert audit["input_evidence"]["u"]["observed_response_targets"] == ["y"]
    assert audit["input_evidence"]["v"]["response_evidence"] == "unresolved"
    assert review.audit(root) == audit
    assert model["artifact_sha256"] == decision["model"]
    forecast = pipeline.integrated_forecast
    signals = [forecast.inputs(r) for r in rows[:-1]]
    assert (
        content_hash(forecast.predict(model, signals)) == decision["prediction_sha256"]
    )
    with pytest.raises(ValueError, match="initial"):
        forecast.predict(model, [signals[0] | {"targets": rows[0]["targets"]}])
    with pytest.raises(ValueError, match="sealed"):
        forecast.predict(model | {"id": "another"}, signals)
    wrong = deepcopy(model)
    del wrong["artifact_sha256"]
    wrong["fit"]["graph_sha256"] = "modified"
    with pytest.raises(ValueError, match="Incompatible"):
        forecast.predict(wrong | {"artifact_sha256": content_hash(wrong)}, signals)

    rows[-1]["targets"]["y"][0] = 500.0
    rows.reverse()
    assert run(tmp_path / "repeat", **kw) == decision
    monkeypatch.setattr(
        pipeline.candidate_fitting,
        "fit_candidate",
        lambda *_a, **_k: pytest.fail("Refit on resume"),
    )
    (root / "decision.json").unlink()
    assert run(root, **kw) == decision
    with pytest.raises(ValueError):
        run(root, calls=91, omit=kw["omit"])
    with pytest.raises(ValueError, match="omitted"):
        run(tmp_path / "unknown", omit=("test_0",))
    path = root / "fits" / "p00.json"
    path.write_text(path.read_text().replace("retain", "approve"))
    with pytest.raises(ValueError):
        review.audit(root)
    with pytest.raises(ValueError):
        run(root, **kw)


def test_explicit_conflict_and_unsupported_reader_stop_before_construction(
    tmp_path, monkeypatch
):
    c, rows = _panel()
    c["forbidden_inputs"] = ["pulse"]
    before = deepcopy(c)
    run = _panel_run(tmp_path, monkeypatch, c, None, rows)
    root = tmp_path / "stopped"
    result = run(root)
    assert result["reason"] == "review_specification_or_data"
    assert not review.audit(root)["graphs"]
    assert result["screen_reasons"] == ["forbidden_input_response"]
    assert not result["specification_changed"] and result["fits"] == 0
    assert not (root / "model.json").exists()
    assert sealed_read(root / "intake.json")["contract"] == c == before
    monkeypatch.setattr(pipeline.prose_reader, "incumbent", lambda *_: None)
    result = run(tmp_path / "unsupported")
    assert result["reason"] == "unsupported_interpretation" and result["fits"] == 0


def test_mechanism_evidence_required_even_for_exact_prediction(tmp_path, monkeypatch):
    c, s, rows = _case()
    c["required_inputs"] = ["v"]
    run = _panel_run(tmp_path, monkeypatch, c, s, rows)
    root = tmp_path / "no_excitation"
    d = run(root, calls=90)
    assert d["status"] == "abstained" and d["reason"] == "no_eligible_fit"
    assert d["branches"][0]["parent"]["nmse"] < 1e-15
    assert not (root / "model.json").exists()


def test_independent_timing_competes_with_unchanged_control(tmp_path, monkeypatch):
    run = _panel_run(tmp_path, monkeypatch, *_experiment())
    root = tmp_path / "timing"
    result = run(root, calls=150)
    (branch,) = result["branches"]
    assert branch["revision"] == "timing"
    control, edit = branch["trials"]
    assert [control["name"], edit["name"]] == ["refit", "split"]
    assert control["audit"]["reasons"] and not edit["audit"]["reasons"]
    assert edit["audit"]["contrast"]["responses"][0]["adequate"]
    assert result["id"] == edit["id"]
    assert result["nmse"] < 1e-6
    assert run(root, calls=150) == result


@pytest.mark.parametrize(
    "limit,calls", [(0, 90), (25, 80), (True, 60), (1, 5), (2, 1501)]
)
def test_enforced_search_limits(limit, calls):
    with pytest.raises(ValueError):
        pipeline._policy(limit, calls)


def test_stable_error_means_same_failed_pair_and_direction():
    key = {
        "driver": "u",
        "target": "y",
        "on": "train_up",
        "off": "train_down",
        "start": 0,
        "observed": 1,
        "predicted": 0,
    }
    other = key | {"on": "train_late"}
    mismatch = pipeline.edits._peak_errors
    assert mismatch([key, other | {"predicted": 1}]) == mismatch([key])
    assert mismatch([key]) != mismatch([other])
    assert mismatch([key]) != mismatch([key | {"predicted": 4}])


def test_failed_cut_rejects_only_the_affected_trial(monkeypatch):
    def blow_up(*_):
        raise ArithmeticError("unstable knockout")

    edits = pipeline.edits
    monkeypatch.setattr(edits.indirect_refit, "_engine", lambda *_: None)
    monkeypatch.setattr(edits.transfer_revision, "_cut", blow_up)
    pair = {
        "driver": "u",
        "target": "y",
        "on": "train_up",
        "off": "train_down",
        "start": 1,
    }
    result = edits._contrast_check(
        {"kind": "transfer", "path": {}, "pairs": [pair]},
        {"spec": {}},
        {"contract": {}, "train": []},
        {
            "contrasts": {"pairs": [pair | {"adequate": True}]},
            "fit": {"parameters": {}},
        },
        4,
    )
    assert result["reasons"] and not result["cut"]["passed"]


def test_undeclared_domain_has_its_own_abstention(tmp_path, monkeypatch):
    c, _, rows = _case()
    c["target_domains"]["y"] = "unspecified"
    run = _panel_run(tmp_path, monkeypatch, c, None, rows)
    receipt = run(tmp_path / "unknown-domain")
    assert receipt["reason"] == "unsupported_target_domain"
    assert receipt["targets"] == ["y"] and not receipt["fits"]


def test_public_storage_run_starts_from_prose_and_replays(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "_identity", lambda: {"fixture": 1})
    read = pipeline.intake.public.events

    def train_only(path, split):
        assert split == "train"
        return read(path, split)

    monkeypatch.setattr(pipeline.intake.public, "events", train_only)
    decision = pipeline.run(tmp_path, "basin", limit=2, calls=150)
    assert decision["status"] == "selected" and decision["nmse"] < 1e-4
    assert decision["fits"] == 2
    assert decision["model"] == sealed_read(tmp_path / "model.json")["artifact_sha256"]
    assert pipeline.run(tmp_path, "basin", limit=2, calls=150) == decision
