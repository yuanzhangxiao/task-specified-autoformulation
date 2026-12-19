"""Checkpoint omission, substitution and domain-warning regressions."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import graph, history, reference, score, sensitivity
from scripts.graph_release import example


def test_signed_stage_count_binds_omitted_and_extra_retries(tmp_path):
    first = {"nmse": 0.4}
    second = {"nmse": 0.2}
    choice = {"id": "p01", "stages": 1, "receipts": [content_hash(first)]}
    retry = choice | {
        "stages": 2,
        "receipts": [*choice["receipts"], content_hash(second)],
    }
    folder = tmp_path / "p01"
    folder.mkdir()
    sealed_write(folder / "primary.json", {"result": first})

    def read(record):
        return history.signed_stages(tmp_path, "p01", record)

    assert read(choice) == [("primary", first)]
    with pytest.raises(ValueError, match="Missing recorded"):
        read(retry)
    sealed_write(folder / "retry.json", {"result": second})
    with pytest.raises(ValueError, match="Unexpected retry"):
        read(choice)
    assert read(retry) == [("primary", first), ("retry", second)]
    with pytest.raises(ValueError, match="Changed fit"):
        read(retry | {"receipts": [content_hash(first)] * 2})
    with pytest.raises(ValueError, match="signed history"):
        read(retry | {"id": "../p01"})


def test_protected_stages_require_recorded_decline(tmp_path):
    first = {"nmse": 0.3}
    second = {"declined_result": {"nmse": 0.4}}
    row = {
        "id": "p00",
        "original_sha256": content_hash(first),
        "recovery_sha256": content_hash(second),
    }
    (tmp_path / "fits").mkdir()
    (tmp_path / "recovery").mkdir()
    sealed_write(tmp_path / "fits/p00.json", {"result": first})

    def read(record):
        return history.protected_stages(tmp_path, "p00", record)

    with pytest.raises(ValueError, match="Missing recorded"):
        read(row)
    sealed_write(tmp_path / "recovery/p00.json", {"result": second})
    assert read(row) == [
        ("primary", first),
        ("declined_result", second["declined_result"]),
    ]
    with pytest.raises(ValueError, match="Changed fit"):
        read(row | {"recovery_sha256": content_hash({"status": "skipped"})})


def test_unparsed_clause_does_not_remove_an_explicit_sign():
    text = (
        "Predict level. Use measured initial values. "
        "level must remain nonnegative. Unknown grammar."
    )
    rows = [example._train(0), example._train(1)]
    scope = reference.roles(text, rows)
    assert scope["basis"] == "starts_only" and scope["permitted"] == {
        "level": ["level"]
    }
    assert graph.domain_issues([{"level": [1, -0.1]}], scope["domains"]) == [
        "level outside nonnegative domain"
    ]
    assert not reference.roles(text + " level must be unrestricted.", rows)["domains"]
    assert not reference.explicit_signs(
        "If allowed, level must be positive.", ["level"]
    )


def test_metrics_do_not_square_fixed_width_integers():
    a = {"x": [3, 5000000000]}
    b = {"x": [3, 0]}
    v = score.error(
        {"targets": b},
        {"status": "forecast", "predicted": a, "warnings": []},
        {"x": 5e9},
    )
    assert v["rmse"]["x"] == 5e9 and v["nmse"] == 1
    p = sensitivity.difference([0, 1], {"x": [0, 10**19]}, {"x": [0, -(10**19)]})
    assert p["x"]["signed_change"] == 2e19
