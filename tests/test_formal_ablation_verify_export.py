"""Verify download reconstruction without invoking the primary model or scorer."""

import hashlib
import json
from zipfile import ZipFile

import pytest

from scripts.formal_ablations import verify_export as audit


def _sample(i, measured, prediction, split="train"):
    return {
        "event": "event",
        "split": split,
        "presentation": "P",
        "target": "x",
        "time": i,
        "observed": measured,
        "a": prediction,
        "scored": str(i > 0),
    }


def test_export_uses_training_variance_and_omits_prediction_error_at_start():
    history = [
        _sample(0, 1, 111),
        _sample(1, 5, 5),
        _sample(0, 1, 999, "val"),
        _sample(1, -4, -3, "val"),
    ]
    scores, scales = audit.score_histories(iter(history), ["a"])
    assert scales == {("P", "x"): 4}
    assert scores["train", "a", "P"] == [0.0]
    assert scores["val", "a", "P"] == [0.25]


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"split": "unknown"}, "partition"),
        ({"scored": "False"}, "mask"),
        ({"time": 0}, "clock"),
        ({"a": "NaN"}, "nonfinite"),
        ({"observed": 0}, "variation"),
    ],
)
def test_inconsistent_trajectory_rejected(changes, error):
    start = _sample(0, 0, 2, changes.get("split", "train"))
    with pytest.raises(ValueError, match=error):
        audit.score_histories(iter([start, _sample(1, 3, 4) | changes]), ["a"])


def test_pinned_download_and_score_reproduction(tmp_path):
    records = {
        "summary": (
            "split,policy,presentations,panels,nmse,equal_panel_nmse,event_mean\n"
            "train,a,1,1,1,1,1\n"
            "val,a,1,1,4,4,4\n"
        ),
        "trajectories": (
            "split,presentation,event,target,scored,time,observed,a\n"
            "train,task,T,y,False,0,1,5\ntrain,task,T,y,True,1,3,2\n"
            "val,task,V,y,False,0,5,8\nval,task,V,y,True,1,9,7\n"
        ),
        "presentations": (
            "split,policy,presentation,panel,events,mean,worst\n"
            "train,a,task,A,1,1,1\nval,a,task,A,1,4,4\n"
        ),
    }
    content = {k + ".csv": v.encode() for k, v in records.items()}
    content["REPORT.html"] = b"review"
    m = {
        "cohort": {"training": "T"},
        "study": "S",
        "collection": "C",
        "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in content.items()},
        "rows": {k: v.count("\n") - 1 for k, v in records.items()},
    }
    path = tmp_path / "export.zip"
    with ZipFile(path, "w") as f:
        f.writestr("manifest.json", json.dumps(m))
        for name, raw in content.items():
            f.writestr(name, raw)
    pins = {
        "archive": hashlib.sha256(path.read_bytes()).hexdigest(),
        "html": m["sha256"]["REPORT.html"],
        "training": "T",
        "study": "S",
        "collection": "C",
    }
    assert audit.verify(path, pins)["scores_checked"] == 10
    with pytest.raises(ValueError, match="cohort"):
        audit.verify(path, pins | {"training": "wrong"})
    with pytest.raises(ValueError, match="Different comparison"):
        audit.verify(path, pins | {"archive": "wrong"})
    with ZipFile(path) as file, pytest.raises(ValueError, match="Wrong number"):
        list(audit.rows(file, "trajectories", {"rows": {"trajectories": 3}}))
    with pytest.raises(ValueError, match="Different scores"):
        audit.check(0.5, "1.0")
