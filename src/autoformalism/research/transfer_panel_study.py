"""Prospective controls for a frozen delayed-path diagnostic.

This study receives public training rows and a role contract. No simulator
identity or future observations enter construction, fitting or recovery.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np

from autoformalism.research import (
    candidate_fitting,
    common_construction,
    decay_refit,
    discovery_systems,
    indirect_refit,
    transfer_compensation,
    transfer_design,
    transfer_recovery,
)
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.construction_parameter_audit import _affine, _names
from autoformalism.research.staged_fit_search import weights
from autoformalism.research.structural_span import Family
from autoformalism.staged_topology import content_hash

Save = Callable[[str, Callable[[], dict]], dict]
POLICY = {
    "protocol": "transfer-panel-1",
    "recovery": transfer_recovery.PROTOCOL,
    "compensation": transfer_compensation.PROTOCOL,
    "common_limit": 24,
    "routes": ["direct", "filtered"],
    "source_weights": {"equal": 1.0, "emphasis": 4.0},
    "calls_per_start": 1500,
    "substeps": 4,
    "stress": {"source_factor": 1.06, "gain_factor": 0.72},
    "training_only": True,
    "promoted": False,
}


def _inventory(contract: dict, spec: dict, train: list) -> list[dict]:
    support = candidate_fitting.analyze_support(contract, spec, train)
    free = set(spec["formula"]["parameters"]) - set(support["fixed"])
    return transfer_design.inventory(contract, spec, free)


def propose(contract: dict, train: list[dict]) -> dict:
    """Measure existing shortlist coverage and add only required-path supports."""
    rows = solver._rows(train, "train")
    (path,) = [p for p in contract["required_paths"] if p["kind"] == "delayed_path"]
    source = path["source"]
    menu = common_construction.generate(contract, train, POLICY["common_limit"])
    common = [
        {
            "spec": content_hash(a["spec"]),
            "paths": _inventory(contract, a["spec"], train),
        }
        for a in menu["shortlist"]
    ]
    names = sorted(rows[0].targets | rows[0].inputs | rows[0].auxiliaries)
    obs, terms, times, rest = discovery_systems._calibrate(rows, names)
    # The transfer recognizer already supports a normalized positive level.
    # Centering inside a memory also changes its nonlinear descendants.
    scale = float(obs[source].mean())
    if not scale > 0 or obs[source].min() < 0:
        raise ValueError("Expected a nonnegative measured source with positive mean")
    terms[source] = discovery_systems._Term(f"({source}/{scale})", obs[source] / scale)
    specs = {}
    for route in POLICY["routes"]:
        spec = discovery_systems._build(
            contract, obs, terms, times, rest, route, 0, "zero", False
        )
        if spec:
            specs[route] = {
                "spec": spec,
                "paths": _inventory(contract, spec, train),
                "preflight": common_construction.preflight(contract, spec, train),
            }
    return {"common": common, "generated": specs}


def estimate(engine, source: str, mass: float) -> dict:
    """Use the same two starts and budget for both predeclared objectives."""
    w = weights(engine.rows, engine.names, [], [])
    w[engine.names.index(source)] *= np.sqrt(mass)
    attempts = []
    for i, x in enumerate(engine.starts):
        shot = engine.search(x, w, POLICY["calls_per_start"]) | {"start": i}
        replay = engine.replay(shot)
        if replay:
            shot["report"] = candidate_fitting._describe(engine, *replay)
        attempts.append(shot)
    ready = candidate_fitting._agreement(attempts, 2) and all(
        not a["report"]["reasons"] for a in attempts
    )
    return {"attempts": attempts, "settled": ready}


def _stress(engine, path: dict, params: dict) -> dict[str, dict]:
    """Inject calibration errors in a separate control, never an ordinary fit."""
    # The direct, zero-extra support has one gain per target, and one
    # receiver intercept in the same scaled units as the memory term.
    (bias,) = path["nuisance"]
    gain = path["gain"]
    (driver,) = path["drivers"]
    term = engine.spec["evidence"]["screen_by_target"][path["upstream"]]
    if term["terms"] != [driver]:
        raise ValueError("Expected the direct single-input control")
    f = Family(engine.spec, engine.names)
    terms = _affine(f.equations[path["upstream"]], set(f.parameters))
    private = transfer_recovery._private(engine.spec, path["upstream"])
    gains = (_names(terms[driver]) & private) - _names(terms[path["upstream"]])
    if len(gains) != 1:
        raise ValueError("Expected private source calibration")
    (source_gain,) = gains
    control = POLICY["stress"]
    change = params[gain] * (1 - control["gain_factor"])
    resting = np.median([r.targets[path["upstream"]][0] for r in engine.rows])
    weak = params | {
        gain: params[gain] - change,
        bias: float(params[bias] + change * resting / path["input_scale"]),
    }
    raised = weak | {source_gain: params[source_gain] * control["source_factor"]}
    return {"raised": raised, "original": weak}


def _source(engine, path, fits, stress):
    """Use a fixed reference per arm, never select the easier safeguards."""
    if not fits["equal"]["settled"]:
        return None
    if not stress:
        refs = {
            name: fit["attempts"][0]["report"]
            for name, fit in fits.items()
            if fit["settled"]
        }
        for r in refs.values():
            if decay_refit.replay(engine, r["fit"])[0] != r:
                raise ValueError("Changed parent fit")
        anchor = "equal"
    else:
        anchor = "raised"
        refs = {}
        params = fits["equal"]["attempts"][0]["parameters"]
        for name, p in _stress(engine, path, params).items():
            replay = engine.replay({"parameters": p})
            if not replay:
                return None
            refs[name] = candidate_fitting._describe(engine, *replay)
        if refs[anchor]["reasons"]:
            return None
    return transfer_recovery.Source(
        engine.spec, {k: v["fit"] for k, v in refs.items()}, [refs[anchor]]
    )


def _swap(spec, fit, change, label):
    """Lock donor substitutions as diagnostic comparators, never as candidates."""
    p = fit["parameters"] | change
    swapped = fit | {
        "parameters": p,
        "effective_sources": solver._effective_sources(
            spec["graph"], spec["formula"], p
        ),
    }
    return {"spec": spec, "fit": swapped, "baseline": label, "diagnostic_only": True}


def _nominees(pool: dict, records: dict, result: dict):
    """List every passing transfer and joint start, with its exact comparator."""
    for row in pool["branches"]:
        if "checkpoint" not in row:
            continue
        key = row["checkpoint"]
        (path,) = records[key]["paths"]
        options = {c["family"]: c for c in path["children"]}
        for check in row["audited"]:
            if not check["passed"] or not check["terminal_matches"]:
                continue
            family, i = check["family"], check["start"]
            child = options[family]
            trial = child["trials"][i]
            if content_hash(trial["fit"]) != check["fit_sha256"]:
                raise ValueError("Transfer fit differs from replay")
            label = f"{row['arm']}/{family}/{i}"
            yield (
                label,
                {"spec": child["spec"], "fit": trial["fit"], "baseline": row["arm"]},
            )
            if i != 0:
                continue
            for review in result["reviews"]:
                if review["receiver"] != key or review["family"] != family:
                    continue
                (swap,) = [
                    v["swap"]
                    for v in result["menu"]
                    if v["swap"]["receiver"] == key
                    and v["swap"]["family"] == family
                    and v["swap"]["donor"] == review["donor"]
                ]
                prefix = f"{label}/{review['donor']}"
                yield (
                    prefix + "/swap",
                    _swap(child["spec"], trial["fit"], swap["changed"], label),
                )
                for t in review["trials"]:
                    if (
                        t["status"] == "review_fit"
                        and t["terminal_check"]["status"] == "review_fit"
                    ):
                        tag = f"{prefix}/{t['mode']}/{t['start']}"
                        yield (
                            tag,
                            {"spec": child["spec"], "fit": t["fit"], "baseline": label},
                        )
                        again = t["repeat_swap"]
                        if again["status"] == "replayed" and again["changed"]:
                            yield (
                                tag + "/swap",
                                _swap(child["spec"], t["fit"], again["changed"], tag),
                            )


def _run_pool(contract, train, source, save):
    records = {}

    def record(name, fn):
        item = save("recovery-" + name, fn)
        if name != "pool":
            records[name] = item
        return item

    sources = {"experiment": source}
    pool = transfer_recovery.run(contract, train, sources, checkpoint=record)
    result = transfer_compensation.run(
        contract,
        train,
        sources,
        pool,
        records,
        checkpoint=lambda k, fn: save("compensation-" + k, fn),
    )
    roster = {
        name: {"spec": source.spec, "fit": fit, "baseline": None}
        for name, fit in source.fits.items()
    }
    roster.update(_nominees(pool, records, result))
    return {"status": "reviewed", "pool": pool, "diagnostic": result, "roster": roster}


def train_panel(contract: dict, train: list[dict], save: Save) -> dict:
    """Keep all ineligible cases visible and both stress and natural runs separate."""
    solver._rows(train, "train")
    proposal = save("proposals", partial(propose, contract, train))
    result = {}
    for route in POLICY["routes"]:
        candidate = proposal["generated"].get(route)
        if (
            not candidate
            or candidate["preflight"]["reasons"]
            or len(candidate["paths"]) != 1
        ):
            result[route] = {"status": "unsupported"}
            continue
        spec = candidate["spec"]
        (path,) = candidate["paths"]
        e = indirect_refit._engine(contract, spec, train, POLICY["substeps"])
        fits = {
            name: save(
                f"{route}/fit-{name}", partial(estimate, e, path["upstream"], mass)
            )
            for name, mass in POLICY["source_weights"].items()
        }
        groups = {}
        for arm in ["natural", "stress"] if route == "direct" else ["natural"]:
            src = _source(e, path, fits, arm == "stress")

            def persist(name, fn, prefix=f"{route}/{arm}"):
                return save(f"{prefix}/{name}", fn)

            groups[arm] = (
                _run_pool(contract, train, src, persist)
                if src
                else {"status": "no_admitted_anchor"}
            )
        result[route] = {"status": "fitted", "fits": fits, "groups": groups}
    return {"proposal": proposal, "routes": result}
