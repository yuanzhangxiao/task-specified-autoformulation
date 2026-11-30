"""Render independent calibration and audit results only for the registered plan."""

import json
from html.parser import HTMLParser

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import report_accuracy_constrained_stopping as display
from scripts import run_accuracy_constrained_stopping as experiment


class Tables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.count = 0

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.count += 1


def test_report_verifies_seals_and_separates_guarantee_and_audit(tmp_path):
    design = json.loads(experiment.CONFIG.read_text())
    design["counts"] = {"development": 18, "calibration": 20, "audit": 16}
    design["batch_size"] = 16
    summary = experiment.run(tmp_path, design)
    page = display.render(tmp_path)
    html = page.read_text()
    assert 'src="accuracy-vs-fit-savings.png"' in html
    assert (
        (tmp_path / "accuracy-vs-fit-savings.png").read_bytes().startswith(b"\x89PNG")
    )
    reader = Tables()
    reader.feed(html)
    assert reader.count == 4
    assert "95% confidence" in html
    assert "across all policies" in html
    assert "16 independent audit tasks" in html
    assert "Upper bound on excess NMSE" in html and "Audit NMSE" in html
    assert display.render(tmp_path).read_text() == html
    (tmp_path / "summary.json").unlink()
    bad = {k: v for k, v in summary.items() if k != "artifact_sha256"}
    sealed_write(tmp_path / "summary.json", bad | {"calibration": "wrong"})
    with pytest.raises(ValueError, match="Reported calibration choice"):
        display.render(tmp_path)


def test_optional_benchmark_replay_binds_choices_and_counts_endpoints(tmp_path):
    assert display._real_replay(tmp_path) == ""
    folder = tmp_path / "transfer"
    choices = sealed_write(folder / "choices.json", {"cutoff": 0.001})
    summary = {
        "returned": 1,
        "model_changes": 0,
        "paired_assessed": 1,
        "fits": {"fit_all": 2, "score_001": 1},
        "mean_nmse_on_paired": {"fit_all": 0.001, "score_001": 0.001},
    }
    row = {
        "panel": "t2/graph/fold0",
        "fit_all": {
            "fits": ["extended", "simple"],
            "model": "extended",
            "forecast": {"status": "scored"},
        },
    }
    packet = {
        "choices": choices["artifact_sha256"],
        "summary": dict.fromkeys(
            ("basin/forecast", "basin/1mm", "t2/forecast"), summary
        ),
        "rows": {"basin/forecast": [row], "t2/forecast": [row]},
    }
    sealed_write(folder / "summary.json", packet)
    rendered = display._real_replay(tmp_path)
    assert "Disjoint training-event NMSE" in rendered
    assert "reuse 2 unique fitted endpoints" in rendered
    (folder / "summary.json").unlink()
    sealed_write(folder / "summary.json", packet | {"choices": "foreign"})
    with pytest.raises(ValueError, match="registered choices"):
        display._real_replay(tmp_path)
