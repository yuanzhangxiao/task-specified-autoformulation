"""Exercise the boundary on non-study data."""

import hashlib

import pytest

from scripts.fit_allocation import panel
from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import draws, records


def test_precommitted_draws():
    assert panel.entropy(0) == int.from_bytes(
        hashlib.sha256((panel.REG + "/0").encode()).digest()[:16], "big"
    )
    assert len({panel.entropy(k) for k in range(4)}) == 4
    with pytest.raises(ValueError, match="Unregistered"):
        panel.entropy(4)


def test_packet_and_relay_resume(tmp_path):
    row = next(draws.synthetic(8844))
    seen = set()
    pin = panel.install(tmp_path, [row], 1, {})
    assert pin == panel.install(tmp_path, [row], 1, {})
    a = panel.register(tmp_path, pin, seen)
    assert a == panel.register(tmp_path, pin, set())
    assert len(seen) == 2
    public = records.release(tmp_path, pin)
    key = next(iter(public["cases"]))
    assert "group" not in public["cases"][key]
    assert set(ids.read(tmp_path / "vault/key.json", public["custody"])["labels"]) == {
        key
    }
    with pytest.raises(ValueError, match="Duplicate public"):
        panel.register(tmp_path, pin, seen)
    with pytest.raises(ValueError, match="Duplicate training"):
        panel.install(tmp_path, [row, row], 2, {})
    with pytest.raises(ValueError, match="Missing"):
        panel.install(tmp_path, [], 1, {})
    with pytest.raises(ValueError, match="commitment"):
        panel.install(tmp_path, [row], 1, {"changed": 1})
