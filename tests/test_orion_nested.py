"""Whole-schedule selection on synthetic signed, differently named systems."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.orion_nested import blocks


def rows():
    """Two repeated starts, repeated commands and several amplitudes."""
    result = []
    for i, a in enumerate((0.0, 0.0, -0.25, 0.25, 0.5, 0.5, -0.75, 0.81, 1.0)):
        t = np.linspace(0.0, 9.0, 55)
        u = a * np.maximum(0.0, 1.0 - abs(t - 4.5) / 3.0)
        y = (
            np.sin(1.8 * t + 0.45 * u)
            + 0.2 * np.cos(3 * t + u)
            + 0.1 * i * np.exp(-0.45 * t)
        )
        result.append(
            {
                "time": t.tolist(),
                "trajectory_id": f"train_{i:03d}",
                "inputs": {"driver": u.tolist()},
                "targets": {"response": y.tolist()},
                "auxiliaries": {},
                "covariates": {},
            }
        )
    return result


def ids(data):
    part = blocks.partition(data)
    return [
        sorted(data[j]["trajectory_id"] for g in b for j in g["indices"])
        for b in part["blocks"]
    ]


def test_geometry_not_future_measurements_or_role_names():
    data = rows()
    d = blocks.partition(data)
    assert d["anchors"] == [0, 1]
    assert sorted(len(b) for b in d["blocks"]) == [2, 2, 2]
    assert any([4, 5] in [g["indices"] for g in b] for b in d["blocks"])
    copy = deepcopy(data)[::-1]
    for row in copy:
        row["inputs"] = {"psi": [-3 * v + 2 for v in row["inputs"]["driver"]]}
        row["time"] = [4 * z + 2 for z in row["time"]]
        row["targets"] = {"dial": [x**2 for x in row["targets"]["response"]]}
    assert ids(data) == ids(copy)
    copy = deepcopy(data)[::-1]
    for i, row in enumerate(copy):
        row["inputs"] = {"psi": row["inputs"]["driver"]}
        row["targets"] = {"dial": row["targets"]["response"]}
        row["trajectory_id"] = str(i)
    assert blocks.problem(data) == blocks.problem(copy)
    a = blocks.request(inputs(data[3]))
    assert set(a) == {"time", "inputs", "initial", "covariates", "auxiliaries"}
    with pytest.raises(ValueError):
        blocks.request({**inputs(data[0]), "targets": data[0]["targets"]})


def test_complete_schedule_separation_and_complements():
    data = rows()
    extra = deepcopy(data[-1])
    extra["trajectory_id"] = "extra"
    for x in [extra["time"], extra["inputs"]["driver"], extra["targets"]["response"]]:
        x.insert(1, (x[0] + x[1]) / 2)
    data.append(extra)
    plan = blocks.partition(data)
    assert any([8, 9] in [g["indices"] for g in b] for b in plan["blocks"])
    for b in plan["blocks"]:
        original = content_hash(blocks.problem(blocks.complement(data, b)))
        different = deepcopy(data)
        for g in b:
            for j in g["indices"]:
                different[j]["targets"]["response"][2] = 1.0e5
        assert blocks.partition(different) == plan
        assert content_hash(blocks.problem(blocks.complement(different, b))) == original
    with pytest.raises(ValueError, match="constant"):
        blocks.partition(data[2:])


def test_symmetric_sign_groups_follow_complete_path():
    data = rows()
    paired = []
    for i in [2, 4, 6]:
        a = deepcopy(data[i])
        b = deepcopy(a)
        b["inputs"]["driver"] = [-v for v in a["inputs"]["driver"]]
        paired.extend([a, b])
    plan = blocks.partition([data[0], *paired])
    assert sorted(g["indices"] for b in plan["blocks"] for g in b) == [
        [1, 2],
        [3, 4],
        [5, 6],
    ]


@pytest.fixture
def fast(monkeypatch):
    pytest.importorskip("casadi")
    from scripts.orion_cycles import search as cycle
    from scripts.orion_stability import search as cubic

    for module in (cycle, cubic):
        monkeypatch.setattr(module, "PATHS", module.PATHS[:1])
        monkeypatch.setattr(module, "STRENGTH", (0.0,))
        monkeypatch.setattr(module, "HORIZON", (1.0,))
        for k in ("CAP", "POLISH", "FINAL"):
            monkeypatch.setattr(module, k, 2)
    monkeypatch.setattr(cubic, "EXPAND", 2)


def test_numerical_task_has_zero_reuse_across_different_subsets(fast, tmp_path):
    from scripts.orion_nested import scratch

    plan, work = scratch.design(rows())
    k1, k2, _ = plan["problems"]
    out = scratch.train(tmp_path, {k1: work[k1]}, 1)
    assert out == scratch.train(tmp_path, {k1: work[k1]}, 1)
    assert set(out[k1]) == {"v3", "v4"}
    for method, receipt in out[k1].items():
        fit = tmp_path / k1 / method
        assert scratch.read(fit, work[k1], method)["receipt"] == receipt
        with pytest.raises(ValueError, match="Different optimizer"):
            scratch.read(fit, work[k2], method)
        stage = fit / "path-0-0.json"
        stage.write_bytes((fit / "plan.json").read_bytes())
        with pytest.raises((ValueError, KeyError)):
            scratch.read(fit, work[k1], method)


def test_group_weighting_and_failures():
    from scripts.orion_nested.model import select

    groups = {
        "g1": {"loss": {"v3": 0.01, "v4": 0.20}},
        "g2": {"loss": {"v3": 0.02, "v4": 0.15}},
        "g3": {"loss": {"v3": 1.1, "v4": 0.2}},
    }
    risks = {"v3": 0.01, "v4": 0.02}
    selected = select(groups, risks)
    assert selected["risk"] == "v3" and selected["nested"] == "v4"
    assert selected["flips"] == 1
    assert selected["remove_group"]["g3"]["selected"] == "v3"
    groups["g2"]["loss"]["v4"] = None
    assert select(groups, risks)["nested"] == "v3"
    groups["g3"]["loss"]["v3"] = None
    assert select(groups, risks)["nested"] is None
    groups["g1"]["loss"]["v3"] = np.nan
    with pytest.raises(ValueError, match="Invalid inner score"):
        select(groups, risks)


def test_boxed_scoring_omits_start_and_weights_groups_equally():
    from scripts.orion_feedback.data import prepare
    from scripts.orion_nested.model import losses, select

    data = rows()
    from scripts.orion_nested.scratch import design

    d, _ = design(data)
    ledger = {}
    for b, key in zip(d["blocks"], d["problems"], strict=True):
        sd = prepare(blocks.problem(blocks.complement(data, b)))[2]["output"]
        for g in b:
            repeated = len(g["indices"]) > 1
            for i in g["indices"]:
                y = np.asarray(data[i]["targets"]["response"])
                curve = np.r_[y[0], y[1:] + sd * (3 if repeated else 0.0)]
                ledger[str(i)] = {
                    "group": g["key"],
                    "problem": key,
                    "sd": sd,
                    "request": content_hash(blocks.request(inputs(data[i]))),
                    "forecasts": {
                        "v3": {"curve": curve.tolist()},
                        "v4": {"curve": np.r_[y[0], y[1:] + sd * 1.3].tolist()},
                    },
                }
    stats, ev = losses(data, d, ledger)
    assert len(ev) == 7 and len(stats) == 6
    z = select(stats, {"v3": 0.5, "v4": 0.2})
    assert z["scores"]["v3"] == pytest.approx(1.5)
    assert z["scores"]["v4"] == pytest.approx(1.69)
    assert z["nested"] == "v3" and z["risk"] == "v4"
    ledger["3"]["forecasts"]["v3"]["curve"][0] += 1.0
    with pytest.raises(ValueError, match="start"):
        losses(data, d, ledger)


def test_single_packet_and_failure_on_altered_checkpoint(fast, tmp_path):
    from scripts.orion_nested import fit, predict

    data = rows()
    root = tmp_path / "fit"
    bundle = fit(data, checkpoint=root)
    assert fit(data, checkpoint=root) == bundle
    assert bundle["choices"]["nested"] in ("v3", "v4")
    for method in ("v3", "v4", "nested", "risk"):
        req = inputs(data[2])
        y = predict(bundle, req, policy=method)["response"]
        assert len(y) == len(req["time"]) and req["initial"]["response"] == y[0]
    with pytest.raises(ValueError, match="input-only"):
        predict(bundle, data[2])
    with pytest.raises(ValueError, match="seal"):
        predict({**bundle, "choices": {}}, inputs(data[2]))
    ledger = root / "inner.json"
    ledger.write_text(ledger.read_text().replace("curve", "replaced"))
    with pytest.raises(ValueError, match="digest differs"):
        fit(data, checkpoint=root)


def test_locked_panel_protocol(fast, tmp_path):
    import json

    from scripts.cross_response import parents
    from scripts.orion_nested import panel, scratch

    data = rows()
    # Supply an anchor to every synthetic outer fitting complement.
    for j in range(10, 13):
        item = deepcopy(data[0])
        item["trajectory_id"] = f"train_{j:03d}"
        data.append(item)
    path = tmp_path / "synthetic"
    path.mkdir()
    (path / "proposer_prompt.txt").write_text(
        "Signed command, persistent nonlinear feedback."
    )
    (path / "train.json").write_text(json.dumps({"name": "train", "rows": data}))
    slow = tmp_path / "inner"
    original = {a: tmp_path / a for a in scratch.FAMILIES}
    for key, fold in parents.manifest([path])[path.name].items():
        _, rr = parents.complement(path, fold)
        for arm, m in scratch.FAMILIES.items():
            m.comparison(rr, checkpoint=original[arm] / path.name / key / "fits")
    scratch.run(slow, [path], 1)
    args = (tmp_path / "panel", [path], slow, original)
    with pytest.raises(FileNotFoundError):
        panel.run("select", *args)
    panel.run("inner", *args)
    decisions = panel.run("select", *args)
    with pytest.raises(FileNotFoundError):
        panel.run("score", *args)
    frozen = panel.run("freeze", *args)
    assert frozen["decisions"] == decisions["artifact_sha256"]
    scored = panel.run("score", *args)
    assert scored["predictions"] == frozen["artifact_sha256"]
    assert scored["cases"]["synthetic"]["summary"]["nested"]["scored"] == len(data)
    f = tmp_path / "panel" / "predictions.json"
    f.write_text(f.read_text().replace("predicted", "late"))
    with pytest.raises(ValueError, match="digest differs"):
        panel.run("score", *args)
