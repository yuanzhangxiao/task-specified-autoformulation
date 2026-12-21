"""The public analysis package keeps numbers paired and suggestions inert."""

import io
import json
import zipfile

import numpy as np
import pytest

from scripts.open_expansion import analysis, novelty, report, results, simulator


def test_package_escapes_unsupported_proposals():
    text = "</script><button>fake</button><script>"
    msg = report.safe_json({"bad": text})
    assert "<" not in msg and json.loads(msg) == {"bad": text}
    assert text.encode() not in report.render(
        {"summary": {}, "models": {"text": text}}, {}
    )
    with pytest.raises(ValueError, match="free text"):
        report._csv([{"field": "=1+1"}])
    with pytest.raises(ValueError):
        report._encode(np.array([np.nan]))
    content = {"a.csv": report._csv([{"x": 0.5, "y": "pass"}])}
    assert report.archive(content) == report.archive(content)
    with zipfile.ZipFile(io.BytesIO(report.archive(content))) as z:
        assert z.testzip() is None and z.read("a.csv") == content["a.csv"]


def test_supplementary_prompt_is_paired_by_seed_and_law():
    data = {}
    for i in range(simulator.N_BLOCKS):
        for group in simulator.GROUPS:
            call = {
                "forms": ["X*Y", "asinh(X)", "tan(X)"],
                "seconds": 1.0,
                "status": "valid",
                "seed": 101,
            }
            fit = {
                "call": call,
                "20b": {"winner": {"terms": []}, "offers": [{"status": "fitted"}] * 6},
                "combined": {"winner": {"terms": []}},
            }
            scores = {"scores": {k: {"nmse": 0.1} for k in results.TARGETS}}
            main = {"scores": {k: {"nmse": 0.3} for k in results.TARGETS}}
            data[f"k{i}-{group}"] = {
                "decisions": {novelty.DRAW: fit},
                "extra": fit,
                "score": {
                    "law": {"group": group, "block": i},
                    "draws": {novelty.DRAW: main},
                    "extra": scores,
                },
            }
    summary, rows = results.extra_comparison(data)
    assert len(rows) == 72
    assert summary["overall"]["requested_profiled_extra"] == 144
    assert summary["weights"]["20b"]["difference"] == pytest.approx(-0.2)
    assert summary["operation"]["20b"]["practical"] == [24, 0, 0]
    assert analysis._operators("atan(A*X+B*Y)") == {"atan"}
    assert results._extension("arctan(X)") and results._extension("mystery(X)") is None


def test_archive_rollout_from_supplied_start():
    from scripts.open_expansion.verify import rk4

    time = np.linspace(0, 2, 21)
    start = np.array([1.0, -1.0])
    u = np.zeros((2, len(time)))
    model = {"terms": [], "beta": [0.0, 0.0, 0.0]}
    want = start[:, None] * np.exp(-0.45 * time[None, :])
    np.testing.assert_allclose(rk4(time, u, u, start, model), want, atol=1e-10)
    with pytest.raises(ValueError, match="intervals"):
        rk4(time**2, u, u, start, model)


def test_separate_replays_and_refuse_mismatch(tmp_path):
    from autoformalism.rebuttal.prefit_replay import sealed_write
    from scripts.open_expansion import arguments, domain

    original = {"nmse": 0.2}
    guarded = {"nmse": 0.1}
    arg = {"nmse": 0.3}
    item = {"models": {"20b": {"beta": [0]}}, "scores": {"20b": original}}
    base = {"summary": {"scored": "initial"}, "models": {"a": {"draws": {"0": item}}}}
    folder = tmp_path / domain.FOLDER
    folder.mkdir()
    decision = sealed_write(folder / "choices.json", {"seed": 1})
    event = {
        "case": "a",
        "draw": "0",
        "method": "20b",
        "nominal": original,
        "guarded": guarded,
        "model": {"beta": [1]},
    }
    info = sealed_write(
        folder / "audit.json",
        {
            "scores": "initial",
            "choices": decision["artifact_sha256"],
            "excluded": [],
            "changes": [event],
        },
    )
    folder = tmp_path / arguments.FOLDER
    folder.mkdir()
    decision = sealed_write(folder / "choices.json", {"seed": 2})
    row = {
        "case": "a",
        "draw": "0",
        "winner": {"beta": [2]},
        "score": arg,
        "proposed": ["log"],
    }
    sealed_write(
        folder / "audit.json",
        {
            "scores": "initial",
            "choices": decision["artifact_sha256"],
            "domain": info["artifact_sha256"],
            "rows": [row],
            "summary": {},
        },
    )
    assert sorted(report.replays(tmp_path, base)) == ["arguments.json", "domain.json"]
    assert item["scores"] == {"20b": original, "guarded_20b": guarded, "arguments": arg}
    base["summary"]["scored"] = "changed"
    with pytest.raises(ValueError, match="ledger"):
        report.replays(tmp_path, base)
