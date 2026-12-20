"""Local sensitivities on synthetic signals. No stored benchmark inputs."""

import numpy as np
import pytest

from scripts.orion_pressure.geometry import decompose


def test_envelope_and_outside():
    data = [np.tile([2.0, 0.0], (7, 1)), np.tile([0.0, 1.0], (3, 1))]
    ge = decompose(data)
    for j in data:
        result = ge.measure(j)
        assert not result["outside"] and result["gain"] == pytest.approx(np.sqrt(2.0))
    probe = ge.measure(data[0] * 3)
    assert probe["outside"] and probe["gain"] == pytest.approx(3 * np.sqrt(2.0))
    assert probe["ridge_gain"] < probe["gain"]


def test_rotation_and_rescaling():
    rng = np.random.default_rng(14)
    js = [rng.normal(size=(n, 4)) for n in (10, 40, 15)]
    matrix = rng.normal(size=(4, 4))
    probe = rng.normal(size=(9, 4))
    left = decompose(js).measure(probe)
    right = decompose([j @ matrix for j in js]).measure(probe @ matrix)
    for key in ("gain", "rms_gain"):
        assert left[key] == pytest.approx(right[key])


def test_missing_directions_and_failure():
    j = np.asarray([[1.0, 0.0, 0.0]])
    ge = decompose([j, j])
    assert ge.rank == 1 and ge.measure(j)["gain"] == pytest.approx(1.0)
    unseen = ge.measure(np.ones((1, 3)))
    assert unseen["unresolved"] and unseen["gain"] is None
    assert unseen["outside"] is None
    assert unseen["ridge_gain"] > 1.0e3
    for collection in [[], [j * 0], [j * np.nan], [j[:, :0]]]:
        with pytest.raises(ValueError):
            decompose(collection)


def synthetic():
    t = np.linspace(0.0, 8.0, 80)
    return [
        {
            "time": t.tolist(),
            "inputs": {"a": (u * np.sin(t)).tolist()},
            "initial": {"b": u},
            "auxiliaries": {},
            "covariates": {},
        }
        for u in [-1.0, 0.0, 1.0]
    ]


def test_design_is_symmetric_and_refuses_outcomes():
    from scripts.orion_pressure.audit import _design, probes

    model = {
        "input": "a",
        "target": "b",
        "scales": {
            "time": 1.0,
            "output": 1.0,
            "input": 1.0,
            "output_origin": 0.0,
            "input_origin": 0.0,
        },
    }
    rows = synthetic()
    data = _design(rows, model)
    bank = probes(data)
    assert len(bank) == 8
    np.testing.assert_array_equal(bank["held_+1.0"].u, -bank["held_-1.0"].u)
    assert bank["pulse_+0.5"].u[-1] == 0.0 and bank["held_+0.5"].u[-1] == 0.5
    rows[0]["targets"] = {"b": [0.0] * 80}
    with pytest.raises(ValueError, match="input-only"):
        _design(rows, model)


def test_comparison_reuse_and_unseen_history():
    pytest.importorskip("casadi")
    from scripts.orion_cycles import model, search
    from scripts.orion_cycles.oscillator import NAMES
    from scripts.orion_feedback.model import _seal
    from scripts.orion_pressure.audit import audit

    base = {
        "protocol": model.VERSION,
        "route": "stable",
        "equations": model.equations(),
        "orientation": [1, 1],
        "structure": {"contrast": {"decay": 0.5}},
        "optimizer": {"active": []},
        "input": "a",
        "target": "b",
        "scales": {
            "time": 1.0,
            "output": 1.0,
            "input": 1.0,
            "output_origin": 0.0,
            "input_origin": 0.0,
        },
    }
    m = _seal(
        base
        | {"parameters": dict(zip(NAMES, search.initial(True, 1, 0.5), strict=True))}
    )
    result = audit(m, m, synthetic())
    assert result["families"]["first"] == result["families"]["second"]
    assert result["disagreement"]["training_max"] == 0.0
    assert (
        result["families"]["first"]["open"]["geometry"]["dimension"] == len(NAMES) - 1
    )
    with pytest.raises(ValueError, match="sealed"):
        audit(m, {**m, "parameters": {}}, synthetic())


def test_comparison_consumer_and_receipts(tmp_path):
    from autoformalism.rebuttal.prefit_replay import sealed_write
    from autoformalism.staged_topology import content_hash
    from scripts.orion_pressure.__main__ import frozen, load_model, run

    root = tmp_path / "old"
    public = tmp_path / "sample"
    fold = {"public": "ident"}
    plan = sealed_write(
        root / "plan.json", {"config": {"public": {"sample": {"subset": fold}}}}
    )
    receipt = {"public": "ident", "models": {"stable": {"key": 33}}}
    sealed_write(
        root / "sample" / "subset" / "decision.json",
        {"plan": plan["artifact_sha256"], "value": receipt},
    )
    sealed_write(
        root / "decisions.json",
        {
            "plan": plan["artifact_sha256"],
            "records": {"sample": {"subset": content_hash(receipt)}},
        },
    )
    lock, _ = frozen(root)
    assert load_model(root, lock, "sample", "subset", fold) == {"key": 33}
    with pytest.raises(ValueError, match="model decision"):
        load_model(root, lock, "sample", "subset", {"public": "x"})
    with pytest.raises(ValueError, match="separate"):
        run([public], root, root, root / "oops")
