"""Compensation requires evidence on two outputs from a matched training pair."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from autoformalism.research.staged_fit_search import Search
from scripts import compensating_paths as paths
from tests.test_audit_paired_levels import fixture


def _case(names=("pulse", "storage", "display"), scale=1.0, direct=1.0):
    """Generate two noiseless events. The initial fit overstates the storage gain."""
    u, x, y = names
    params = {"gain": 0.4 * scale, "link": 0.05 / scale, "fast": 0.8}
    spec = {
        "graph": {
            "variable_types": dict.fromkeys([x, y], "differential"),
            "initializers": {
                n: {"mode": "observed_initial", "channel": n} for n in [x, y]
            },
            "sources": {x: [u], y: [x, u]},
        },
        "formula": {
            "equations": {x: f"gain*{u}", y: f"link*{x} + fast*{u}"},
            "initializers": {},
            "parameters": params,
        },
        "evidence": {},
    }
    train = [
        {
            "trajectory_id": f"train_{i}",
            "time": list(range(21)),
            "targets": {x: [0] * 21, y: [0] * 21},
            "inputs": {u: [0] + [i] * 4 + [0] * 16},
            "auxiliaries": {},
            "covariates": {},
        }
        for i in range(2)
    ]
    contract = {"target_domains": dict.fromkeys([x, y], "nonnegative")}
    support = {"fixed": {}, "unused_inputs": []}
    sim = Search(contract, spec, train, support, 1)
    truth = params | {"gain": 0.2 * scale, "fast": direct}
    for event, (out, _) in zip(
        train, sim.model.run(sim.records, sim.vector(truth)), strict=True
    ):
        event["targets"] = dict(zip(sim.names, out.tolist(), strict=True))
    engine = Search(contract, spec, train, support, 1)
    fit, result = engine.replay({"parameters": params})
    curves = result["curves"]
    on = next(r for r in curves if r["trajectory_id"] == "train_1")
    observed = np.array(on["observed"][y][1:])
    error = (on["predicted"][y][1:] - observed) / max(observed)
    pair = {
        "on": "train_1",
        "off": "train_0",
        "start": 1,
        "driver": u,
        "target": y,
        "informative": True,
        "mandatory": True,
        "adequate": True,
        "peak_time": int(np.argmax(observed)) + 1,
        "phase_errors": {
            k: {"rmse": float(np.sqrt(np.mean(error[region] ** 2)))}
            for k, region in paths.response_shape._phases(observed).items()
        },
    }
    events = {
        r["trajectory_id"]: {
            n: np.mean(
                (
                    (np.subtract(r["predicted"][n], r["observed"][n])[1:])
                    / engine.scales[n]
                )
                ** 2
            )
            for n in engine.names
        }
        for r in curves
    }
    ref = {
        "fit": fit,
        "points": [],
        "response_shape": {"pairs": [pair]},
        "events": events,
        "nmse": result["nmse"],
        "per_target": result["per_target"],
    }
    return engine, ref, curves


def test_nomination_does_not_depend_on_names_units_or_target_order():
    e, ref, curves = _case()
    f, renamed, scaled = _case(("source", "alpha", "omega"), scale=1000.0)
    a = paths.identify(e, ref, curves)
    b = paths.identify(f, renamed, scaled)
    assert a["nomination"]["other"] == "storage"
    assert b["nomination"]["other"] == "alpha"
    assert a["nomination"]["route"] == {"immediate": "fast", "upstream_gain": "gain"}
    assert a["nomination"]["fraction"] == 0.5
    for k in ("improvement", "cost"):
        assert a["nomination"][k] > paths.EPS
        assert a["nomination"][k] == pytest.approx(b["nomination"][k])
    assert paths.loss(a["diagnostics"][0]["channels"], e.scales) == pytest.approx(
        paths.loss(b["diagnostics"][0]["channels"], f.scales)
    )


def test_no_tradeoff_or_failed_probe_produces_no_revision(monkeypatch):
    engine, ref, curves = _case(direct=0.5)
    verdict = paths.identify(engine, ref, curves)
    assert verdict["nomination"] is None
    p = verdict["diagnostics"][0]["probes"]["storage"]["trials"][0]
    assert p["improvement"] > 0 and p["cost"] < 0
    monkeypatch.setattr(engine, "replay", lambda _: None)
    failed = paths.identify(engine, ref, curves)
    assert failed["nomination"] is None
    probes = failed["diagnostics"][0]["probes"]["storage"]["trials"]
    assert all(p["reason"] == "unverified replay" for p in probes)


def test_opposition_below_roundoff_does_not_count():
    scales = {"a": 1.0, "b": 1.0}
    before = {"a": {"change_rmse": 0.0}, "b": {"change_rmse": 1.0}}
    after = {"a": {"change_rmse": paths.EPS}, "b": {"change_rmse": 0.0}}
    result = paths.compensation(before, after, scales, "a", "b")
    assert result["improvement"] == 1.0 and 0 < result["cost"] < paths.EPS
    assert not result["opposed"]


def test_repeated_errors_require_distinct_events_and_consistent_sign():
    e, ref, curves = _case()
    point = {"target": "storage", "kind": "peak", "error": 2, "floor": 1}
    first = point | {"trajectory_id": "train_1"}
    second = point | {"trajectory_id": "train_0"}
    ref["response_shape"]["pairs"] = []
    for error in (-2, 1, 2):
        ref["points"] = [first, first, second | {"error": error}]
        report = paths.identify(e, ref, curves)
        assert report["nomination"] is None
        assert bool(report["repeated"]) == (error == 2)
    assert report["repeated"][0]["events"] == ["train_0", "train_1"]


def test_requires_mandatory_successful_pair_and_single_exposure():
    engine, ref, curves = _case()
    pair = ref["response_shape"]["pairs"][0]
    for flag in ("informative", "mandatory", "adequate"):
        changed = ref | {"response_shape": {"pairs": [pair | {flag: False}]}}
        assert not paths.identify(engine, changed, curves)["diagnostics"]
    for event, sample in ((0, 1), (1, 0)):
        other = deepcopy(engine.train)
        other[event]["inputs"]["pulse"][sample] = 1
        modified = Search(
            engine.contract, engine.spec, other, {"fixed": {}, "unused_inputs": []}, 1
        )
        verdict = paths.identify(modified, ref, curves)
        assert verdict["nomination"] is None
        assert "single exposure" in verdict["diagnostics"][0]["reason"]
    with pytest.raises(ValueError, match="training events"):
        paths.identify(engine, ref, [curves[0] | {"trajectory_id": "val_0"}, curves[1]])


def test_shared_or_fixed_gain_is_never_adjusted():
    e, ref, curves = _case()
    e.free[e.keys.index("gain")] = False
    assert paths.identify(e, ref, curves)["nomination"] is None
    e.free[:] = True
    e.spec["formula"]["equations"]["display"] += " + gain"
    verdict = paths.identify(e, ref, curves)
    assert verdict["nomination"] is None
    assert "no isolated" in verdict["diagnostics"][0]["probes"]["storage"]["reason"]


def test_strictest_inherited_limits_and_peak_are_retained():
    engine, ref, curves = _case()
    pair = ref["response_shape"]["pairs"][0]
    channels = paths.paired_levels.assess(curves, pair)
    earlier = deepcopy(ref)
    earlier["events"]["train_1"]["storage"] *= 0.5
    earlier["response_shape"]["pairs"][0]["phase_errors"]["rise"]["rmse"] *= 0.5
    phases, caps, changes = paths.limits([ref, earlier], pair, channels, engine)
    original = pair["phase_errors"]
    assert phases["rise"] == pytest.approx(
        paths.PER_TARGET * (original["rise"]["rmse"] / 2) ** 2 + paths.EPS
    )
    assert phases["peak"] == pytest.approx(original["peak"]["rmse"] ** 2 + paths.EPS)
    assert caps["storage"] == pytest.approx(
        earlier["events"]["train_1"]["storage"] + paths.EPS
    )
    for n in engine.names:
        assert changes[n] == pytest.approx(
            paths.PER_TARGET * channels[n]["change_rmse"] ** 2
            + paths.EPS * engine.scales[n] ** 2
        )


def test_recover_both_gains_without_moving_the_link():
    engine, ref, curves = _case()
    evidence = paths.identify(engine, ref, curves)
    for start in range(2):
        fit = paths.solve(engine, [ref], evidence, True, start)
        assert fit["success"] and 0 < fit["calls"] <= paths.POLICY["calls_per_start"]
        assert fit["parameters"]["link"] == ref["fit"]["parameters"]["link"]
        assert fit["parameters"]["fast"] == pytest.approx(1.0, abs=2e-5)
        assert fit["parameters"]["gain"] == pytest.approx(0.2, abs=1e-5)
        restricted = paths.solve(engine, [ref], evidence, False, start)
        assert restricted["keys"] == ["fast"]
        assert restricted["initial"]["gain"] == ref["fit"]["parameters"]["gain"]
        # The worst exposed event is already at the upstream cap. A numerical
        # reserve must still allow equality when only the direct gain can move.
        assert restricted["success"]
        assert restricted["parameters"]["gain"] == ref["fit"]["parameters"]["gain"]
        assert restricted["parameters"]["fast"] > ref["fit"]["parameters"]["fast"]
        protected = paths.solve(engine, [ref], evidence, True, start, protect_all=True)
        assert protected["success"]
        _, replay = engine.replay({"parameters": protected["parameters"]})
        record = evidence["diagnostics"][0]
        after = paths.paired_levels.assess(replay["curves"], record["pair"])
        assert paths.collateral(record["channels"], after, engine.scales) == []


def test_limits_search_and_recognizes_optional_filter(monkeypatch):
    e, ref, curves = _case()
    evidence = paths.identify(e, ref, curves)
    monkeypatch.setitem(paths.POLICY, "calls_per_start", 1)
    stop = paths.solve(e, [ref], evidence, True, 0)
    assert (
        not stop["success"] and stop["calls"] == 1 and stop["reason"] == "TimeoutError"
    )
    spec, pair = fixture()
    e.spec, e.names = spec, ["x", "y"]
    e.keys = list(spec["formula"]["parameters"])
    e.free = np.ones(len(e.keys), dtype=bool)
    coords = paths._coordinates(e, pair, "x")
    assert coords == {
        "immediate": "a",
        "filtered": "c",
        "log_rate": "r",
        "upstream_gain": "b",
    }
    spec["formula"]["initializers"]["z"] = "1"
    assert paths._coordinates(e, pair, "x") == {"immediate": "a", "upstream_gain": "b"}


def test_collateral_detects_peak_and_full_window_damage_in_both_directions():
    metric = {
        "observed_at_focal_peak": 2.0,
        "predicted_at_focal_peak": 2.1,
        "change_rmse": 1.0,
    }
    before = dict.fromkeys(["beta", "alpha", "tiny"], metric)
    scales = {"beta": 1.0, "alpha": 1.0, "tiny": 1e-3}
    after = {
        "alpha": metric | {"predicted_at_focal_peak": 1.8, "change_rmse": 0.9},
        "beta": metric | {"predicted_at_focal_peak": 2.0, "change_rmse": 1.1},
        "tiny": metric
        | {"observed_at_focal_peak": 0.0, "predicted_at_focal_peak": 0.0},
    }
    before["tiny"] = after["tiny"]
    assert paths.collateral(before, after, scales) == ["alpha", "beta"]
    tolerance = np.sqrt(paths.EPS) * scales["tiny"]
    for factor, damaged in ((0.5, []), (2.0, ["tiny"])):
        tiny = before["tiny"] | {"predicted_at_focal_peak": -factor * tolerance}
        assert paths.collateral(before, before | {"tiny": tiny}, scales) == damaged


def _readouts():
    spec, pair = fixture()
    graph, formula = spec["graph"], spec["formula"]
    for name, source in (
        ("relay", "x"),
        ("meter", "relay"),
        ("second", "x"),
        ("independent", "u"),
    ):
        graph["variable_types"][name] = "algebraic"
        graph["sources"][name] = [source]
        formula["equations"][name] = source
    formula["equations"]["meter"] = "sharedResponseGain*relay"
    formula["parameters"]["sharedResponseGain"] = 1.0
    names = ["x", "y", "meter", "second", "independent"]
    engine = SimpleNamespace(
        spec=spec,
        names=names,
        keys=list(formula["parameters"]),
        contract={"external_inputs": ["u"], "targets": names},
    )
    route = paths.audit._routes(spec, names, pair, "x")
    evidence = {
        "nomination": {"index": 0, "route": route, "other": "x"},
        "diagnostics": [{"pair": pair}],
    }
    return engine, evidence


def test_extend_only_one_terminal_output_and_reuse_an_existing_filter():
    engine, evidence = _readouts()
    original = deepcopy(engine.spec)
    spec, edit = paths.extend(engine, evidence, ["y", "meter", "independent"])
    assert engine.spec == original
    assert edit == {"output": "meter", "state": "z", "key": "sharedResponseGainx"}
    assert spec["graph"]["sources"]["meter"] == ["relay", "z"]
    assert spec["graph"]["initializers"] == original["graph"]["initializers"]
    assert spec["formula"]["parameters"] == original["formula"]["parameters"] | {
        edit["key"]: 0.0
    }
    assert spec["formula"]["equations"] == original["formula"]["equations"] | {
        "meter": "(sharedResponseGain*relay)+sharedResponseGainx*z"
    }
    paths.Family(spec, engine.names)
    engine.spec = spec
    assert paths.extend(engine, evidence, ["meter"]) is None


def test_extend_rejects_forbidden_ambiguous_unrelated_or_nonterminal_outputs():
    engine, evidence = _readouts()
    for invalid in ([], ["x"], ["relay"], ["independent"], ["meter", "second"]):
        assert paths.extend(engine, evidence, invalid) is None
    engine.contract["forbidden_paths"] = [{"source": "u", "target": "meter"}]
    assert paths.extend(engine, evidence, ["meter"]) is None
    engine.contract.pop("forbidden_paths")
    del evidence["nomination"]["route"]["log_rate"]
    assert paths.extend(engine, evidence, ["meter"]) is None


def test_extension_does_not_guess_between_filters_with_shared_rate():
    engine, evidence = _readouts()
    graph, formula = engine.spec["graph"], engine.spec["formula"]
    graph["variable_types"]["extra"] = "differential"
    graph["initializers"]["extra"] = graph["initializers"]["z"]
    graph["sources"]["extra"] = ["u", "extra"]
    formula["initializers"]["extra"] = "0"
    formula["equations"]["extra"] = "exp(r)*(u-extra)"
    assert paths.extend(engine, evidence, ["meter"]) is None
