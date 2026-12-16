"""Verify the temperature-memory handoff on a small synthetic training campaign."""

from copy import deepcopy
from shutil import copytree

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import memory_intake as intake
from autoformalism.research.staged_fit_search import Search
from scripts import run_candidate_revisions as run
from tests.test_candidate_fitting import _case


@pytest.fixture(scope="module")
def campaign(tmp_path_factory):
    """Generate real receipts locally, without reading a benchmark directory."""
    c, spec, rows = _case()
    c.update(targets=["T"], target_domains={"T": "nonnegative"})
    graph = spec["graph"]
    graph["initializers"] = {"T": {"mode": "observed_initial", "channel": "T"}}
    for group in (
        graph["variable_types"],
        graph["sources"],
        spec["formula"]["equations"],
    ):
        group["T"] = group.pop("y")
    for i, row in enumerate(rows):
        row["targets"] = {"T": [3, 6 + (i == 2), 8 + 2 * (i == 2), 6 + 2 * (i == 2)]}
    packet = {"contract": c, "train": rows, "candidates": [spec]}
    base = tmp_path_factory.mktemp("sealed")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run.parents.fitting_intake, "prepare", lambda *_: packet)
        patch.setattr(
            run.parents, "_identity", lambda: {"protocol": run.parents.PROTOCOL}
        )
        run.parents.run(base / "parent", ["cstr-hard"], calls_per_start=150)
        run.run(base / "parent", base / "revision")
    return base


def _load(base):
    return intake.load(base / "parent", base / "revision", "cstr-hard-00")


def test_frozen_memory_and_restart_embed_parent(campaign, tmp_path):
    data = _load(campaign)
    assert _load(copytree(campaign, tmp_path / "copy"))["identity"] == data["identity"]
    assert data["points"] == data["parent"]["feedback"]["persistent"]
    assert data["embedding"]["revisionGain0"] == 0
    assert (
        data["control_spec"]["formula"]["parameters"]
        == data["parent"]["fit"]["parameters"]
    )
    predictions = []
    for arm in ("parent", "control", "child"):
        result = data[arm]
        assert [a["start"] for a in result["attempts"] if a["stage"] == "pooled"] == [
            0,
            1,
        ]
        engine = Search(
            data["contract"],
            data[arm + "_spec"],
            data["train"],
            result["support"],
            result["seed"],
        )
        params = result["fit"]["parameters"] if arm == "parent" else result["starts"][0]
        predictions.append(
            [y for y, _ in engine.model.run(engine.records, engine.vector(params))]
        )
    for forecasts in predictions[1:]:
        np.testing.assert_array_equal(forecasts, predictions[0])


@pytest.mark.parametrize(
    "label", ["../cstr-hard-00", "cstr-hard-02", "cstr-hard-00-filter-01", "t2-hard-00"]
)
def test_label_is_validated_before_reading(tmp_path, label):
    with pytest.raises(ValueError, match="Expected cstr-hard"):
        intake.load(tmp_path, tmp_path, label)


@pytest.mark.parametrize(
    ("relative", "message"),
    [
        ("parent/summary.json", "parent training"),
        ("parent/cstr-hard-input.json", "unique train"),
        ("revision/plan.json", "revision plan"),
        ("revision/menu/cstr-hard-00.json", "revision plan"),
        ("revision/fits/cstr-hard-00-refit.json", "control receipt"),
        ("revision/fits/cstr-hard-00-filter-00.json", "child receipt"),
    ],
)
def test_resealed_wrong_scope_or_upstream_is_rejected(
    campaign, tmp_path, relative, message
):
    base = copytree(campaign, tmp_path / "copy")
    path = base / relative
    value = sealed_read(path)
    del value["artifact_sha256"]
    if "training_only" in value:
        value["training_only"] = False
    elif "train" in value:
        value["train"][0]["trajectory_id"] = "foreign_000"
    else:
        value["upstream"] = "wrong"
    path.unlink()
    sealed_write(path, value)
    with pytest.raises(ValueError, match=message):
        _load(base)


def test_nominations_formula_and_attempts_are_checked(campaign):
    data = _load(campaign)
    parent = data["parent"]
    bad = deepcopy(parent["feedback"]["persistent"])
    bad[0]["observed"] += 1
    for field in ("feedback", "decision"):
        parent[field]["persistent"] = bad
    with pytest.raises(ValueError, match="observation"):
        intake._points(data["train"], parent)
    child = data["child"]
    settings = {k: child[k] for k in ("seed", "calls_per_start")}
    child["attempts"][1]["start"] = 0
    with pytest.raises(ValueError, match="pooled"):
        intake._check_fit(data, data["child_spec"], child, settings)
    data["child_spec"]["formula"]["initializers"]["revisionZ"] = "1"
    with pytest.raises(ValueError, match="formula"):
        intake._check_fit(data, data["child_spec"], child, settings)
