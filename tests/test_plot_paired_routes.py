"""Read only the sealed, fully aligned training diagnostic."""

import json

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import plot_paired_routes as plot


def _record():
    time = np.arange(301)
    curves = {
        name: {k: (np.sin(time / 15) * (i + 1)).tolist() for k in ("I", "Gp", "U")}
        for i, name in enumerate(
            ("observed", "protected", "blocked", "blocked_refit", "partial")
        )
    }
    return {
        "training_only": True,
        "diagnostic_only": True,
        "results": {
            "p00-both/0": {
                "signals": {"time": time.tolist(), **curves},
                "pair": {
                    "on": "train_015",
                    "off": "train_003",
                    "target": "I",
                    "peak_time": 44,
                },
                "partial": {"solver": {"success": True}, "losses": []},
            }
        },
    }


def test_render_training_deltas_and_require_intact_seal(tmp_path):
    path = tmp_path / "summary.json"
    record = sealed_write(path, _record())
    data = plot.read_signals(path)
    np.testing.assert_allclose(data["I"][:, 44], np.sin(44 / 15) * np.arange(1, 5))
    plot.render(path, tmp_path)
    assert (tmp_path / "routes.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "routes.pdf").read_bytes().startswith(b"%PDF")
    record["results"]["p00-both/0"]["signals"]["observed"]["I"][44] = 9
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="digest"):
        plot.read_signals(path)


@pytest.mark.parametrize(
    "change",
    [
        "time",
        "blocked",
        "observed",
        "truncated",
        "case",
        "training_only",
        "diagnostic_only",
    ],
)
def test_refuse_malformed_or_unverified_signals(tmp_path, change):
    record = _record()
    signals = record["results"]["p00-both/0"]["signals"]
    if change == "time":
        signals["time"][44] = 45
    elif change == "blocked":
        del signals["blocked"]["Gp"]
    elif change == "observed":
        signals["observed"]["I"][30] = "nan"
    elif change == "truncated":
        signals["blocked_refit"]["U"].pop()
    elif change == "case":
        record["results"] = {}
    else:
        record[change] = False
    path = tmp_path / "summary.json"
    sealed_write(path, record)
    with pytest.raises(ValueError):
        plot.render(path, tmp_path / "report")
    assert not (tmp_path / "report").exists()


def test_constrained_plot_rejects_a_failed_trial(tmp_path):
    row = _record()
    path = tmp_path / "summary.json"
    sealed_write(path, row)
    plot.render(path, tmp_path, shrink=True)
    assert (tmp_path / "shrink.pdf").is_file()
    row["results"]["p00-both/0"]["partial"]["losses"] = ["lost response"]
    failed = tmp_path / "failed.json"
    sealed_write(failed, row)
    with pytest.raises(ValueError):
        plot.read_signals(failed, shrink=True)
