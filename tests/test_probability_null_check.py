"""An audit reproduces old decisions before drawing any new noise."""

import pytest

from scripts.probability_challenge import final_panel, null_check, transfer


def test_small_noise_audit(tmp_path, monkeypatch):
    original = transfer.draws

    def tiny(seed):
        return (
            d
            for d in original(1220, 1)
            if d.truth["family"] == "threshold"
            and d.truth["regime"] in ("pulse", "tied")
        )

    monkeypatch.setattr(transfer, "draws", tiny)
    base = tmp_path / "base"
    x = final_panel.run("issue", base)
    y = final_panel.run("assess", base, x["issue"])
    z = final_panel.run("score", base, y["assess"])
    folder = tmp_path / "check"
    a = null_check.run(base, z["score"], folder, repeats=2)
    assert a == null_check.run(base, z["score"], folder, repeats=2)
    assert a["designs"] == 1 and a["total"] == 2
    assert all(0 <= p <= 1 for p in a["rates"])
    with pytest.raises(ValueError):
        null_check.run(base, z["score"], folder, repeats=1)
