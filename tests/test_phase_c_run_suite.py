"""One invocation from controlled instructions to a serialized blind forecast."""

import json
from pathlib import Path

import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts.phase_c_run import __main__ as cli
from scripts.phase_c_run import cohort, suite
from tests.test_graph_release_construct import PROMPT, records


def small(path: Path):
    path.mkdir()
    (path / "proposer_prompt.txt").write_text(
        PROMPT + " u must affect y through a hidden state. v cannot affect y."
        " y must stay positive. Error bound for y=1e-7."
    )
    rows = records(pattern="memory")
    (path / "train.json").write_text(json.dumps({"name": "train", "rows": rows}))
    return rows


def test_controlled_cli(tmp_path):
    pytest.importorskip("casadi")
    public = tmp_path / "origin"
    rows = small(public)
    root = tmp_path / "fit"
    cli.main(["run", "--root", str(root), str(public)])
    spec = cohort.manifest(root, [public])["origin"]
    directory = root / "delivery" / spec["public"]
    choice = cohort.sealed_read(directory / "recommendation.json")
    assert choice["order"][0] == "original"
    plan, scores = suite.check(root, [public])
    assert plan["public"]["origin"] == spec
    assert scores["summary"]["event_statistics"]["events"] == len(rows)
    assert scores["summary"]["event_statistics"]["mean"] < 1e-7
    assert not scores["summary"]["fallbacks"]
    request = tmp_path / "request.json"
    out = tmp_path / "response.json"
    req = inputs(rows[0])
    req["inputs"] = {k: list(reversed(v)) for k, v in req["inputs"].items()}
    request.write_text(json.dumps([req]))
    args = [
        "predict",
        "--model",
        str(directory),
        "--expected",
        choice["artifact_sha256"],
        "--requests",
        str(request),
        "--out",
        str(out),
    ]
    cli.main(args)
    issued = cohort.sealed_read(out)["predictions"][0]
    assert issued["method"] == "original"
    assert issued["model"] == choice["models"]["original"]
    assert len(issued["predicted"]["y"]) == len(rows[0]["time"])
    with pytest.raises(ValueError):
        suite.run(root, [public], 0)
    request.write_text(json.dumps(rows[:1]))
    with pytest.raises(ValueError):
        cli.main(args)
