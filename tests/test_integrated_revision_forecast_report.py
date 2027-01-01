"""Check issued data binding and non-selective reporting with synthetic arrays."""

from copy import deepcopy

import pytest

from scripts.discovery_llm import protocol as p
from scripts.information_revision import forecast_report as report
from scripts.information_revision import recount
from tests.test_integrated_revision_recount import synthetic


def test_honest_unchanged_and_tampered_panels(tmp_path):
    fake = synthetic(tmp_path / "public", tmp_path / "arm")
    metrics = tmp_path / "scores"
    pin = recount.run(**fake, dest=metrics)
    args = (fake["root"], metrics, pin, fake["answer"], tmp_path / "paper")
    result = report.run(*args)
    assert report.run(*args, verify=True) == result
    doc = p.load(tmp_path / "paper" / "manifest.json", result)
    assert doc["assignments"] == 2 and doc["pages"] == [] and not doc["files"]
    with pytest.raises(ValueError, match="Unreleased"):
        report.collect(*args[:3], fake["scored"])
    (fake["root"] / "issued/box/joint_fine.s0/forecasts.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed issued"):
        report.collect(*args[:4])


def test_all_four_inputs_and_both_outputs(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    truth = {name: [[2.0, 3.0, 4.0]] * 4 for name in ("angle", "height")}
    curves = {
        arm: {str(j): {k: y[j] for k, y in truth.items()} for j in range(4)}
        for arm in report.ARMS
    }
    curves["joint_fine"]["1"]["height"] = [2.0, -6.0, 0.0]
    labels = {
        arm: {
            str(j): {"errors": dict.fromkeys(truth, 0.02), "route": "primary"}
            for j in range(4)
        }
        for arm in report.ARMS
    }
    labels["joint_fine"]["1"]["route"] = "alternate"
    item = {
        "system": "box",
        "repetitions": ["s0", "s1"],
        "reported": "a" * 64,
        "actual": truth,
        "time": [0.0, 0.5, 1.0],
        "values": curves,
        "labels": labels,
    }
    from matplotlib import pyplot as plt

    # The taller single-row axes also need space for the schedule headings.
    for selected in [truth, {"angle": truth["angle"]}]:
        fig = report.page(plt, {**item, "actual": selected})
        try:
            fig.canvas.draw()
            header = fig.texts[-2].get_window_extent()
            label = fig.axes[0].texts[0].get_window_extent()
            assert label.ymax + 4 < header.ymin
        finally:
            plt.close(fig)
    monkeypatch.setattr(report, "collect", lambda *a: (3, [deepcopy(item)]))
    args = (
        tmp_path / "in",
        tmp_path / "scores",
        "a" * 64,
        tmp_path / "truth",
        tmp_path / "out",
    )
    pin = report.run(*args)
    assert report.run(*args, verify=True) == pin
    doc = p.load(args[-1] / "manifest.json", pin)
    assert doc["pages"][0]["repetitions"] == ["s0", "s1"]
    assert set(doc["files"]) == {"forecasts.pdf", "preview.png"}
    (args[-1] / "forecasts.pdf").write_bytes(b"")
    with pytest.raises(ValueError, match="Different figure"):
        report.run(*args, verify=True)
