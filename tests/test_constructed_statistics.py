"""Independent units, error audit and directional differences."""

import numpy as np
import pytest
from scipy.stats import binom

from scripts.constructed_assessment import statistics as analyses
from scripts.constructed_assessment import task


def test_registered_rule_no_multiplication_of_five_readings():
    cfg = task.settings()
    rows = []
    for i, lab in enumerate("NCH" * 16):
        rows.append(
            {
                "block": str(i // 3),
                "label": lab,
                "decisions": {
                    n: int(lab == "H" or (n == "graph" and i % 2 and lab == "C"))
                    for n in cfg["methods"]
                },
            }
        )
    r = analyses.compare(rows, cfg)
    assert r["count"] == 48 and r["blocks"] == 16
    assert r["methods"]["graph"]["units"] == 24
    assert r["primary_contrasts"]["broad"]["reward_difference"] == pytest.approx(8 / 48)
    assert r["primary_contrasts"]["energy"]["positive"]
    assert r["error_audit"]["N"]["tail"] == 1.0
    rows[-1]["block"] = rows[0]["block"]
    other = analyses.compare(rows, cfg)
    # An H record may share units with N or C. Only repeated N or C matter here.
    assert other["error_audit"]["tested"]
    rows[3]["block"] = rows[0]["block"]
    r = analyses.compare(rows, cfg)
    assert not r["error_audit"]["tested"]
    assert not r["primary_contrasts"]["broad"]["positive"]


def test_audit_upper_tail_and_no_false_claim_on_tie():
    y = np.repeat(np.arange(3), 80)
    d = y.copy()
    d[:8] = 1
    blocks = list(range(len(y)))
    a = analyses.error_audit(y, d, blocks, 0.025)
    assert a["excess"]
    assert a["N"]["tail"] == pytest.approx(binom.sf(7, 80, 0.025))
    assert analyses.contrast(y, d, d, blocks)["interval"] == [0.0, 0.0]
    assert analyses.contrast(y, d, d, [1] * len(y))["interval"] is None
