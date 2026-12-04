"""End-to-end minimum-cost search, certificates, and public-only resume."""

import pytest

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_minimum_cost_repairs as run
from tests.test_run_finite_shape_revision import _packet


def public_packet(tmp_path, *, count=16):
    """Reuse the analytic scalar trajectories and add an explicit public requirement."""
    source = _packet(tmp_path / "source")
    packet = tmp_path / "public"
    spec = read_seal(source / "specification.json")
    prompt = (
        "A. Task specification\n"
        "The primary objective is to recover the following task-required mechanism:\n"
        "- accumulation of supplied forcing.\n\nB. Available data\n"
        + spec["public_prompt"]
    )
    seal(
        packet / "specification.json",
        {
            **spec,
            "public_prompt": prompt,
            "noise_sd_fraction": 0,
            "initial_observation_noise": 0,
        },
    )
    (packet / "proposer_prompt.txt").write_text(prompt)
    train = read_seal(source / "train.json")
    seal(packet / "train.json", {**train, "rows": train["rows"][:count]})
    return packet


def test_no_edit_is_minimum_and_exhaustive_control_agrees(tmp_path, monkeypatch):
    packet = public_packet(tmp_path)
    root = tmp_path / "run"
    summary = run.experiment(root, packet, radius=4, verify=True)
    plan = sealed_read(root / "plan.json")
    proof = sealed_read(root / "decision.json")
    control = sealed_read(root / "verification.json")
    parent_id = summary["parent"]["id"]
    catalogue = sealed_read(root / "catalogue.json")
    entries = catalogue["entries"]
    scalar_carriers = {
        entry["carrier"] for entry in entries.values() if entry["kind"] == "scalar"
    }
    assert len(scalar_carriers) > 1
    for carrier in scalar_carriers:
        companion = carrier + ("|refit" if carrier == parent_id else "|warm")
        assert entries[companion] == entries[carrier]
    assert summary["registered_candidates"] - summary["registered_structures"] == len(
        scalar_carriers
    )
    assert (
        summary["plan"] == plan["artifact_sha256"] == control["plan"] == proof["plan"]
    )
    assert plan["use_equal_history_bound"]
    assert len(set(plan["fit"] + plan["selection"] + plan["confirmation"])) == 16
    assert [len(plan[k]) for k in ("fit", "selection", "confirmation")] == [8, 4, 4]
    assert control["minimum_cost"] == proof["minimum_cost"] == 0
    assert (
        control["minimum_repairs"]
        == proof["adequate"]
        == [
            parent_id,
            parent_id + "|refit",
        ]
    )
    assert summary["minimum_structure_count"] == 1
    strict = summary["strict_decision"]
    assert strict["certified"] and strict["minimum_cost"] == 0
    assert strict["adequate"] == proof["adequate"]
    assert set(strict["adequate"]) <= set(control["all_strictly_adequate"])
    assert proof["certified"] and proof["minimum_cost_certified"]
    assert proof["qualifications"] == 2 and proof["evaluations"] == 8
    assert proof["counts"]["higher_cost"] == summary["registered_candidates"] - 2
    assert control["qualification_evaluations"] == summary["registered_candidates"]
    assert control["selection_forecasts"] > proof["evaluations"]
    assert control["matched_extension_fits"] > 0
    assert summary["search_work"]["matched_extension_fits"] == 0
    assert summary["search_work"]["matched_scalar_fits"] == 1
    science = summary["scientific_adequacy"]
    assert science["reason"] == "missing_role_declarations"
    assert science["requirements"][0]["text"] == "accumulation of supplied forcing."
    assert not science["scientifically_certified"]
    assert set(summary["confirmation"][parent_id]["events"]) == set(
        plan["confirmation"]
    )
    assert summary["confirmation"][parent_id]["mean_nmse"] < 1e-8

    def repeated(*_args, **_kwargs):
        pytest.fail("completed optimizer call repeated during resume")

    monkeypatch.setattr(run.fixed.scalar, "search", repeated)
    monkeypatch.setattr(run.fixed, "fit_endpoint", repeated)
    monkeypatch.setattr(run.extension, "fit", repeated)
    assert run.experiment(root, packet, radius=4, verify=True) == summary
    assert sealed_read(root / "verification.json") == control


@pytest.mark.parametrize("fail_fitting_event", [False, True])
def test_strict_adequacy_checks_fitting_shapes_and_both_decisions_exclude_confirmation(
    tmp_path, monkeypatch, fail_fitting_event
):
    packet = public_packet(tmp_path)
    root = tmp_path / "separate_decisions"
    measure = run.fixed.score_event
    confirmations = {f"train_{i:03d}" for i in range(3, 16, 4)}

    def score(kind, model, row, target, scale):
        event = row["id"]
        result = measure(kind, model, row, target, scale)
        if event in confirmations:
            assert (root / "decision.json").is_file()
            assert (root / "strict-decision.json").is_file()
        if event in confirmations or (fail_fitting_event and event == "train_000"):
            result["features"]["excursion"] = False
        return result

    # At radius zero both possible vectors belong to the same scalar structure.
    monkeypatch.setattr(run.fixed, "score_event", score)
    summary = run.experiment(root, packet, radius=0, verify=True)
    selection = summary["forecast_decision"]
    strict = summary["strict_decision"]
    assert selection["certified"] and selection["minimum_cost"] == 0
    assert strict["certified"]
    if fail_fitting_event:
        assert strict["status"] == "no_adequate_repair" and strict["adequate"] == []
        assert not sealed_read(root / "verification.json")["all_strictly_adequate"]
    else:
        assert (
            strict["adequate"] == selection["adequate"] and strict["minimum_cost"] == 0
        )
    for result in summary["confirmation"].values():
        assert result["failed_features"] >= len(confirmations)


def test_matched_refit_can_rescue_parent_without_a_structural_edit(
    tmp_path, monkeypatch
):
    packet = public_packet(tmp_path)
    root = tmp_path / "refit_only"
    nominate = run.fixed.scalar.search

    def zero_start(*args, **kwargs):
        # Present the right equation with a deterministic, deliberately poor vector.
        result = nominate(*args, **kwargs)
        for term in result["models"][0]["terms"]:
            term["coefficient"] = 0.0
        return result

    monkeypatch.setattr(run.fixed.scalar, "search", zero_start)
    summary = run.experiment(root, packet, radius=1, verify=True)
    parent_id = summary["parent"]["id"]
    decision = summary["forecast_decision"]
    assert summary["parent_fit_mean_nmse"] > run.fixed.NMSE_LIMIT
    assert decision["adequate"] == [parent_id + "|refit"]
    assert decision["minimum_cost"] == 0 and decision["certified"]
    assert summary["minimum_structure_count"] == 1
    assert summary["search_work"]["matched_extension_fits"] == 0


def test_unregistered_noise_contract_leaves_prefit_screen_undetermined(
    tmp_path, monkeypatch
):
    packet = _packet(tmp_path / "public")
    root = tmp_path / "unknown_noise"

    def no_proof(*_args, **_kwargs):
        pytest.fail("exact input-history proof used without public noise contract")

    monkeypatch.setattr(run.fixed.screening, "prefit_bound", no_proof)
    summary = run.experiment(root, packet, radius=1, verify=True)
    assert not sealed_read(root / "plan.json")["use_equal_history_bound"]
    assert summary["forecast_decision"]["certified"]
    assert summary["scientific_adequacy"]["reason"] == "unparsed_requirements"


def test_reject_incompatible_interpolation_and_partition_before_fitting(tmp_path):
    packet = _packet(tmp_path / "step", interpolation="piecewise constant")
    with pytest.raises(ValueError, match="continuous piecewise-linear"):
        run.experiment(tmp_path / "wrong_input", packet)
    truncated = public_packet(tmp_path, count=15)
    with pytest.raises(ValueError, match="sixteen public training events"):
        run.experiment(tmp_path / "wrong_size", truncated)
    assert not (tmp_path / "wrong_input/parent.json").exists()
    assert not (tmp_path / "wrong_size/parent.json").exists()
