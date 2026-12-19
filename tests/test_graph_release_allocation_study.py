"""End-to-end replay from a fitted graph using the same assessment draws."""

import numpy as np

from scripts.graph_release import allocation_study as a


def test_unequal_inputs_and_changed_labels(tmp_path):
    case = a.ps.CASES["moderate"]
    train, b = a.ps.generate(case, 6)
    c = a.language.interpret(a.ps.PROMPT, train)
    d = [a.inputs(r) for r in b]
    issued = a.ca.issue(a.ca.train_bank(tmp_path, c, train), d, c)
    z = a.ca._values([r["targets"] for r in b], c["independent_gaussian_sd"])
    y = np.tile(z, (8, 1))
    report = a.evidence(d, issued, c, y, case.gain)
    assert report["require_v"] == 1.0
    assert report["challenge_u"] <= report["local_u"]
    measure = a.belief(d, issued, c, y, case.gain)
    assert measure and measure["mean_width"] < 0.1
    assert a._summary([{"tests": report, "claims": {}}])["claims"] == {"fits": 0}
