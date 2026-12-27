"""Reporting must not change the time grid, invent observations or score on displays."""

import base64
import gzip
import json

import numpy as np
import pytest

from scripts.independent_verifier import figures


def test_plot_traces_preserve_samples_and_scale():
    x = np.arange(123, dtype=float)
    a = np.array([[np.sin(x), 2 * x + 300, np.cos(x) * 1e-11, np.ones_like(x)]])
    e = figures.packed(a)
    code = np.frombuffer(base64.b64decode(e["values"]), "<u2").reshape(e["shape"])
    heights = np.cumsum(code, axis=-1, dtype=np.uint16)
    base = np.array(e["base"]).reshape((*a.shape[:2], 1))
    scale = np.array(e["scale"]).reshape((*a.shape[:2], 1))
    assert np.all(abs(heights * scale + base - a) <= 0.501 * scale)
    with pytest.raises(ValueError, match="Invalid"):
        figures.packed(np.array([[[np.nan]]]))
    with pytest.raises(ValueError):
        figures.packed(np.empty((2, 3, 0)))


def test_report_input_is_inert_and_deterministic():
    raw = {"label": "</script><svg onload=bad()>π"}
    s = figures.payload(raw)
    assert "<" not in s and figures.payload(raw) == s
    assert json.loads(gzip.decompress(base64.b64decode(s))) == raw
    with pytest.raises(ValueError):
        figures.payload({"not_a_score": float("inf")})
