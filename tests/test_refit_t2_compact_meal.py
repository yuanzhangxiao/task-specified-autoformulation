"""Check post-selection refitting, sealed dependencies, and preserved counts."""

from copy import deepcopy

import pytest

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import refit_t2_compact_meal as trial
from tests.test_t2_compact_meal_response import _known_equation_rows


def test_frozen_family_and_cohort():
    rows, ref = _known_equation_rows()
    assert trial.refit("parent", ref, rows) is ref
    ep = trial.refit("compact4", ref, rows)
    ids = [r["trajectory_id"] for r in rows]
    trial.check_model("compact4", ep, ids)
    assert 0 < trial.family_count("compact4", ep) <= 8
    with pytest.raises(ValueError, match="schedules"):
        trial.check_model("compact4", ep, ids[:1])
    with pytest.raises(ValueError, match="Unknown"):
        trial.refit("larger", ref, rows)


def test_eight_event_model_checks_digest_and_frozen_choice(tmp_path):
    rows, ref = _known_equation_rows()
    ep = trial.refit("compact4", ref, rows)
    path = tmp_path / "fits" / "example" / "compact4.json"
    rec = sealed_write(path, {"inputs": {"plan": "a"}, "value": ep})
    choice = {
        "selected": "parent",
        "identity": {"compact4": rec["artifact_sha256"]},
        "endpoints": {"parent": content_sha256(ref)},
        "plan": "a",
        "fit_ids": ep["fit_ids"],
    }
    assert trial.chosen_model(tmp_path, tmp_path, "example", choice) == ref
    changed = deepcopy(choice)
    changed["endpoints"]["parent"] = "different"
    with pytest.raises(ValueError, match="differs"):
        trial.chosen_model(tmp_path, tmp_path, "example", changed)
    changed = choice | {"plan": "b"}
    with pytest.raises(ValueError, match="dependencies"):
        trial.chosen_model(tmp_path, tmp_path, "example", changed)
