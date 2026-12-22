"""Forecast-only artifacts can contain just one submitted primary per variant."""

import pytest

from scripts.feature_revision import delivery


def test_install_only_the_selected_rule_and_reject_wrong_base(tmp_path, monkeypatch):
    src, out = tmp_path / "before", tmp_path / "after"
    tag = "d" * 64
    monkeypatch.setattr(delivery.predict, "implementation", lambda: "numerics")
    model = delivery.sealed_write(
        src / tag / "selection.json",
        {
            "implementation": "numerics",
            "revision": "first",
            "base": "x",
            "primary": {"point": [1.0]},
            "graph": [0],
        },
    )
    item = {
        "public": tag,
        "original": "x",
        "selection": model["artifact_sha256"],
        "order": ["law"],
    }
    for name in delivery.portable._names(item):
        delivery.sealed_write(src / tag / "base" / name, {"source": name})
    selection = {"rule": {"point": [4.0]}, "graph": [1], "report": "private"}
    args = (out, src, item, selection, "second")
    given = delivery._materialize(*args)
    assert delivery._materialize(*args) == given
    copy = delivery.sealed_read(out / tag / "selection.json")
    assert copy["revision"] == "second" and copy["primary"] == selection["rule"]
    assert "report" not in copy and copy["artifact_sha256"] == given["selection"]
    with pytest.raises(ValueError, match="Inconsistent"):
        delivery._materialize(out, src, item | {"original": "y"}, selection, "second")
    with pytest.raises(ValueError, match="location"):
        delivery._materialize(out, src, item | {"public": "../a"}, selection, "second")


def test_reject_unknown_delivery_policy(tmp_path):
    with pytest.raises(ValueError, match="policy"):
        delivery.export(tmp_path, tmp_path, tmp_path, "unknown")
