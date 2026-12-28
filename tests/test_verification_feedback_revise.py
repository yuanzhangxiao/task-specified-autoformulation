"""Public-only repair of an invented instrument with a declared and optional check."""

import json

import pytest

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.fitting.public_fitting import content_sha256
from scripts.verification_feedback import revise
from tests.test_flow_verifier_engine import reading
from tests.test_flow_verifier_public import example


def setup(root):
    root.mkdir(exist_ok=True)
    packet, request, dest = example(root)
    prompt = (packet / "proposer_prompt.txt").read_text()
    task = read_seal(packet / "task.json")
    rows = read_seal(packet / "train.json")
    law = read_seal(packet / "observation.json") | {
        "post_start_errors": "none",
        "target_sd": {"position": 0.0},
    }
    name = "packet_" + content_sha256([prompt, task, law, rows])[:16]
    target = root / name
    target.mkdir()
    (target / "proposer_prompt.txt").write_text(prompt)
    for n, value in (("observation", law), ("task", task), ("train", rows)):
        seal(target / (n + ".json"), value)
    obj = json.loads(request.read_text())
    obj["packet"] = name
    request.write_text(json.dumps(obj))
    return target, request, dest


def test_archive_free_protect_clean_public_submission(tmp_path):
    args = setup(tmp_path)
    with pytest.raises(ValueError, match="No completed"):
        revise.run(*args, verify=True)
    s = revise.run(*args)
    assert s["forecast_supported"] and s["decision"] == "supported_in_band"
    assert s["charged"] == 0 and s["action"] == "retain"
    assert s["aliases"][s["forecast"]] == ["alpha"]
    assert s["before"]["optional"][0]["status"] == "conflict"
    assert revise.run(*args, verify=True) == s
    with pytest.raises(ValueError, match="differs"):
        revise.run(*args, method="static")


def test_unrepresented_interpretation_blocks_endorsement_without_cosmetic_edit(
    tmp_path,
):
    packet, request, dest = setup(tmp_path)
    p = json.loads(request.read_text())
    p["reading"]["L2"]["remaining"] = ["An unobserved physical identity."]
    request.write_text(json.dumps(p))
    s = revise.run(packet, request, dest)
    assert s["decision"] == "interpretation_gap" and not s["forecast_supported"]
    assert s["before"]["grade"] == "supported" and s["residuals"]["L2"]
    assert s["action"] == "retain_partial_reading" and s["charged"] == 0


def test_no_matching_training_inputs_requires_data_instead_of_an_equation(tmp_path):
    packet, request, dest = setup(tmp_path)
    obj = json.loads(request.read_text())
    obj["reading"] = reading("opposing_recovery")
    request.write_text(json.dumps(obj))
    answer = revise.run(packet, request, dest)
    finding = answer["before"]["checks"][1]
    assert finding["basis"] == "no_matched_steps" and finding["status"] == "unresolved"
    assert answer["action"] == "needs_more_evidence" and answer["charged"] == 0
    assert not answer["forecast_supported"] and not (dest / "menu.json").exists()
    assert revise.run(packet, request, dest, verify=True) == answer


def test_noisy_input_and_post_forecast_fields_do_not_enter_clean_search(tmp_path):
    with pytest.raises(ValueError, match="dense clean"):
        revise.run(*example(tmp_path))
    case = setup(tmp_path / "clean")
    packet, request, _ = case
    with pytest.raises(ValueError, match="separate"):
        revise.run(packet, request, packet / "checkpoints")
    obj = json.loads(request.read_text()) | {"holdout": []}
    request.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="Expected exactly"):
        revise.run(*case)
