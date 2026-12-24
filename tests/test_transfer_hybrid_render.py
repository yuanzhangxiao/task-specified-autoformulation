import json

import numpy as np
import pytest

from scripts.transfer_hybrid import modes, render, report
from scripts.transfer_hybrid.signals import MODES


def test_no_generated_text_enters_execution_or_csv_formulas():
    payload = {
        "name": "</script><script>bad()</script>",
        "op": "<script>alert()</script> & @@ANALYSIS@@",
    }
    raw = report.dashboard(payload).decode()
    assert "bad()" in raw and raw.count("</script>") == 2 and "<script>bad()" not in raw
    body = raw.split('id="payload">')[1].split("</script>")[0]
    assert json.loads(body) == payload
    with pytest.raises(ValueError):
        report.csv_data([{"kind": "  =fail()"}])
    assert report.csv_data([{"error": -0.002}])


@pytest.mark.parametrize("mode", MODES)
def test_every_mode_displays_post_and_pre_maps(mode):
    term = modes.Term("x1-x2", mode, "asinh(A*X)", False, 0.34, 2.1)
    pre = render.law(1, term)
    post = render.law(1, term.unit(after=True))
    assert "asinh((2.1)*X)" in pre and "u1 = (x1-x2)" in post
    assert "v1 = f1(u1) - f1(0)" in pre
    assert "h1 = f1(" in post and "- f1(0)" in post
    assert "z1'" in pre and ("w1'" in pre) == (term.dimension == 2)


def test_display_retains_contrast_and_both_extrema():
    y = np.sin(np.arange(1100) / 60)[None, :]
    y[0, 42] = 12
    y[0, 328] = -3
    review = {"answers": {}, "paired": {"a": {"event": 0, "tick": 65}}}
    rows = render.plot_data(y, {}, review, 90)
    assert {42 + 90, 328 + 90, 65 + 90} <= set(rows[0]["i"])
    assert len(rows[0]["i"]) <= 723
