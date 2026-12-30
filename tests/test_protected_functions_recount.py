"""A full toy panel with a single different decision."""

from statistics import pvariance

import pytest

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.protected_functions import enrollment, recount
from tests.test_scratch_transfer_recount import _write, crossed
from tests.test_scratch_transfer_registry import prepare, write_manifest


def _setup(base, root):
    import json
    import shutil

    template = prepare(base, signal=True)
    issued = root / "issued"
    cases, files = [], []
    training, released = {}, {}
    labels = enrollment.registered()
    for k in ("first", "second"):
        item = json.loads(json.dumps(template).replace("/box/", f"/{k}/"))
        item["id"] = k
        folder = base / item["packet"]
        shutil.copytree(base / "public/box", folder.parent)
        train = p.read(folder / "train.json")["value"]["rows"]
        scale = pvariance(v for row in train for v in row["targets"]["position"])
        batch = crossed()
        q = {"packet": folder.name, "batch": batch}
        item["sha256"]["schedules"] = _write(base / item["schedules"], q)
        cases.append(item)
        released[k] = {
            "training_variance": {"position": scale},
            "family": k,
            "targets": {"position": [[1, 1]] * 4},
        }
        training[k] = {}
        for label in labels:
            positive = label == "protected.s0" and k == "second"
            training[k][label] = {
                "model": label,
                "changed": positive,
                "formal": True,
                "invitation": True,
            }
            guess = {
                "selected": "m",
                "served": "m",
                "supported": True,
                "issues": [],
                "curve": {
                    "time": [0, 1],
                    "fallback": False,
                    "targets": {"position": [1, 1 if positive else 1.1]},
                },
            }
            packet = {
                "model": label,
                "questions": ids.content_hash(q),
                "responses": {
                    row["slot"]: {
                        "design": ids.content_hash(row["schedule"]),
                        "forecast": guess,
                    }
                    for row in batch
                },
            }
            address = f"{k}/{label}/forecasts.json"
            files.append(
                {
                    "id": k,
                    "arm": label,
                    "path": address,
                    "sha256": _write(issued / address, packet),
                }
            )
    pin = write_manifest(base, *cases)
    lock = {"version": 1, "manifest_sha256": pin, "arms": labels, "records": files}
    old = p.save(root / "training/lock.json", {"manifest": pin, "arms": labels})
    receipt = ids.write(
        root / "analysis/training.json", {"training": old, "cases": training}
    )
    p.save(issued / "submission.json", {"training": old, "submission": lock})
    file = base / "released.json"
    return (
        base,
        root,
        receipt[ids.DIGEST],
        _write(issued / "lock.json", lock),
        file,
        _write(file, {"systems": released}),
    )


def test_duplicate_rows_and_omissions_or_changed_outcomes_fail_closed(tmp_path):
    root = tmp_path / "run"
    opts = _setup(tmp_path / "panel", root)
    out = recount.run(*opts)
    assert out == recount.run(*opts)
    assert out["models"] == 58
    assert out["mean_nmse"]["protected"] == pytest.approx(
        out["mean_nmse"]["library"] * 5 / 6
    )
    with pytest.raises(ValueError, match="digest"):
        recount.run(*opts[:-1], "0" * 64)
    (root / "issued/second/protected.s0/forecasts.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        recount.run(*opts)
