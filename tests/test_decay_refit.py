"""End-to-end blind timing repair, abstention, protections and sealed recovery."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import lsim

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import candidate_fitting, decay_refit
from scripts import run_candidate_fitting as parents
from scripts import run_candidate_revisions as revisions
from scripts import run_decay_revisions as audit
from scripts import score_candidate_revisions as scoring


def _experiment(rate=0.48):
    """Two slow exponentials in a relaxation experiment, one short external pulse."""
    c = {
        "targets": ["level"],
        "required_inputs": ["pulse"],
        "external_inputs": ["pulse"],
        "auxiliaries": [],
        "target_domains": {"level": "positive"},
        "mode": "system",
        "initialization_mode": "shared_causal_initialization",
        "requirements": [],
        "directions": [],
        "required_paths": [],
        "units": {"level": "a", "pulse": "b"},
    }
    spec = {
        "graph": {
            "variable_types": {"level": "differential", "buffer": "differential"},
            "sources": {
                "level": ["level", "buffer", "pulse"],
                "buffer": ["pulse", "buffer"],
            },
            "initializers": {
                "level": {"mode": "observed_initial", "channel": "level"},
                "buffer": {"mode": "value", "scope": "shared_training"},
            },
        },
        "formula": {
            "equations": {
                "level": "-0.06*(level-5)+buffer+gain*pulse",
                "buffer": "-0.02*buffer+gainB*pulse",
            },
            "initializers": {"buffer": "-0.04"},
            "parameters": {"gain": 0.15, "gainB": -0.005},
        },
        "evidence": {"assignments": [], "offsets": {}},
    }
    t = np.arange(101, dtype=float)
    pulse = (t == 12).astype(float)
    off = 5 + np.exp(-0.06 * t) - np.exp(-0.02 * t)
    addition = lsim(([[-rate]], [[1.0]], [[1.0]], [[0.0]]), pulse, t)[1]
    train = [
        {
            "trajectory_id": "train_" + label,
            "time": t.tolist(),
            "inputs": {"pulse": u.tolist()},
            "targets": {"level": y.tolist()},
            "covariates": {},
            "auxiliaries": {},
        }
        for label, u, y in [("ping", pulse, off + addition), ("rest", 0 * pulse, off)]
    ]
    return c, spec, train


def test_independent_pulse_repaired_without_promoting(tmp_path, monkeypatch):
    c, s, t = _experiment()
    packet = {"contract": c, "candidates": [s], "train": t}
    snapshot = deepcopy(packet)
    monkeypatch.setattr(parents.fitting_intake, "prepare", lambda *_: packet)
    source, root = tmp_path / "before", tmp_path / "after"
    baseline = parents.run(source, ["basin"], calls_per_start=60)["rows"][0]
    assert baseline["shared_decay"] == "review_shared_rates"
    summary = revisions.run(source, root)
    result = scoring.score(source, root)["cases"]["basin-00"]
    assert packet == snapshot
    assert not summary["rows"]
    assert result["action"] == baseline["decision"] and result["selected"] is None
    receipt = result["timing_review"]
    assert receipt["status"] == "review_child" and not receipt["promoted"]
    assert receipt["time_constant"] == pytest.approx(1 / 0.48, rel=2e-4)
    assert receipt["unchanged_other_events"] and receipt["nmse"] < 1e-7
    path = root / "timing" / "basin-00.json"
    child = sealed_read(path)["result"]
    assert (
        child["conflict"]["on"] == "train_ping"
        and child["conflict"]["off"] == "train_rest"
    )
    assert child["report"]["reasons"] == [] and child["lost"] == [[]]
    monkeypatch.setattr(decay_refit, "run", lambda *a: pytest.fail("refit on resume"))
    assert revisions.run(source, root) == summary
    path.write_text(path.read_text().replace("review_child", "retain"))
    with pytest.raises(ValueError, match="digest"):
        scoring.score(source, root)


def test_original_time_recovered_never_requests_split():
    c, s, t = _experiment(0.06)
    r = candidate_fitting.fit_candidate(c, s, t, calls_per_start=60)
    assert r["decay_blocks"] and "shared_decay" not in r["feedback"]
    probe = decay_refit.run(c, s, t, r["fit"])
    assert probe["status"] == "no_exclusion" and "proposal" not in probe
    with pytest.raises(ValueError, match="replay"):
        decay_refit.run(c, s, t, r["fit"] | {"graph_sha256": "stale"})


def test_trial_retains_failure_and_respects_every_reference(monkeypatch):
    c, s, t = _experiment()
    p = candidate_fitting.fit_candidate(c, s, t, calls_per_start=60)
    fit = p["fit"]

    def reject(*args):
        return ["loss of protected response"]

    monkeypatch.setattr(decay_refit.fit_protection, "violations", reject)
    result = decay_refit.run(c, s, t, fit, protections=(fit,))
    assert result["status"] == "declined" and all(result["lost"])

    def exhausted(*args):
        raise ArithmeticError("singular")

    monkeypatch.setattr(decay_refit, "_fit_local", exhausted)
    result = decay_refit.run(c, s, t, fit)
    assert result["status"] == "declined" and result["reason"] == "singular"
    assert result["conflict"]["status"] == "excluded" and not result["promoted"]


def test_bad_fit_or_window_aborts():
    with pytest.raises(ValueError, match="Separate"):
        audit.run(Path("a"), Path("b"), Path("a/new"))
    c, s, t = _experiment()
    with pytest.raises(ValueError, match="train"):
        decay_refit.run(c, s, [t[0], t[1] | {"trajectory_id": "val_2"}], {})
    y = np.zeros((1, 4))
    with pytest.raises(ValueError, match="window"):
        decay_refit.fit_gains(y, y[:, :, None], y, y, y, None, None, start=4)
