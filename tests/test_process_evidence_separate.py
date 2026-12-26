"""Two-block scoring is conditional, deterministic and never performs fits."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from scripts.feedback_paths.integrate import Data
from scripts.formal_evaluation import identity as ids
from scripts.process_evidence import balance, separate, study
from tests.test_process_evidence_coordinates import varying


def test_partition_and_profile_exclude_other_moves():
    x = np.array([[0, 0, 1, 1, 2, 3], [2, 2, 2, 2, 3, 3]])
    parts = separate.Parts.partition(x[:, :-1], x[:, 1:], 0)
    assert parts.held.tolist() == [True, False, True, False, False]
    assert parts.moving.tolist() == [False, True, False, False, True]
    y = np.array([0.2, 2.7, 0.4, 999.0, 3.3])
    matrix = np.array([[0.1], [0.2], [0.2], [0.0], [0.5]])
    proj = separate.regression(parts, y, matrix)
    assert separate.profile(proj, np.ones(2))["worst"] < 1e-25
    assert separate.profile(proj, np.zeros(2)) is None
    assert separate.regression(parts, y, -matrix) is None
    assert separate.regression(parts, y * 0, matrix) is None
    with pytest.raises(ValueError):
        separate.Parts.partition(x, x[:, 1:], 0)
    with pytest.raises(ValueError):
        separate.Parts.partition(np.full(x.shape, np.inf), x, 1)


def test_separate_ranking_uses_only_measured_values_and_falls_back():
    b, rows, _ = varying()
    for j, row in enumerate(rows):
        t = np.array(row["time"])
        u = np.where(t > 0.4, j, 0.0)
        y = np.ones(len(t))
        for k, dt in enumerate(np.diff(t)):
            y[k + 1] = 1 + ((y[k] - 1) * (1 - dt / 2) + 0.2 * (u[k + 1] - u[k])) / (
                1 + dt / 2
            )
        row["inputs"]["drive"] = u.tolist()
        row["targets"]["position"] = y.tolist()
    d = Data.prepare(b, rows)
    case = study.Case("k", b, d, rows, {}, {}, {}, "hash")
    ls = balance.shortlist(b, d, "u1", "y1")[0]
    keys = [ids.content_hash(asdict(s)) for _, s, _ in ls[:3]]
    report = separate.rank(case, "u1", "y1", keys, clean=True)
    assert report["held"] == len(rows[0]["time"]) + len(rows[1]["time"]) - 3
    assert report["moving"] == 1 and report["status"] == "common_level"
    first = report["ledger"][report["separate"][0]]
    assert first["score"]["worst"] < 1e-22
    assert report["original"][: len(keys)] == keys
    assert report == separate.rank(case, "u1", "y1", keys, clean=True)
    assert sorted(report["separate"]) == sorted(report["original"])
    reject = separate.rank(case, "u1", "y1", keys, clean=False)
    assert reject["separate"] == reject["original"] and reject["work"]["separate"] == 0
    assert (
        separate.task(replace(case, records={"unused": True}), {"options": {}})[
            "groups"
        ]
        == []
    )
    with pytest.raises(ValueError, match="Roster"):
        separate.rank(case, "u1", "y1", ["x"], clean=True)
