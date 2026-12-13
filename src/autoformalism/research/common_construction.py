"""One bounded equation search over interpreted public roles and training rows.

Each differential output competes for sparse, shifted and memory-based laws.
A required volume transfer constrains both equations together. Named totals
keep their measured additive components when another equation changes.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
from itertools import chain, combinations

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import common_balance as balance
from autoformalism.research import discovery_checks as checks
from autoformalism.research import discovery_scalar as scalar
from autoformalism.research import discovery_systems as systems
from autoformalism.research import isolated_store
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.public_freeze_policy import _ancestors
from autoformalism.staged_topology import content_hash

OPERATIONS = {
    "linear": "constant and scaled levels",
    "difference": "difference of quantities with the same reported unit",
    "square": "square of a scaled or centered level",
    "product": "product of two centered signals",
    "filter": "one or two decaying states, each with one driver",
    "joint_filter": "one decaying state with two different drivers",
    "shift": "change of coordinates by linear combination of supplied signals",
    "floor": "lower bound on a relaxation drive",
    "component": "add a named supplied component to a generated contribution",
    "threshold": "positive part of level above a supplied threshold, power 1 to 2",
    "transfer": "shared volume transfer and separate outlet, converted to rates",
}


def opportunities(contract: dict) -> dict:
    """Record mathematical applicability separately from the fitting shortlist."""
    units = contract["units"]
    signals = sorted(contract["external_inputs"] + contract["auxiliaries"])
    paths = contract["required_paths"]
    components = {
        p["target"]: p["source"]
        for p in paths
        if p["requirement_id"].startswith("composition_")
    }
    outputs = sorted(set(contract["targets"]) - components.keys())
    pairs = [
        [a, b]
        for y in outputs
        for a, b in combinations(sorted([y, *signals]), 2)
        if units[a] and units[a] == units[b]
    ]
    closed = bool(contract.get("balance"))
    reasons = {}
    if not pairs:
        reasons["difference"] = "no compatible level pair"
    if len(signals) < 2:
        reasons.update(
            dict.fromkeys(
                ("joint_filter", "product"), "fewer than two supplied signals"
            )
        )
    if not components:
        reasons["component"] = "no named supplied component of a total"
    if not closed:
        reasons.update(
            dict.fromkeys(
                ("transfer", "threshold"),
                "no declared directed balance with thresholds",
            )
        )
    return {
        "operations": {k: reasons.get(k, "available") for k in OPERATIONS},
        "signals": signals,
        "outputs": outputs,
        "components": components,
        "compatible_pairs": [list(p) for p in sorted({tuple(p) for p in pairs})],
        "constraint": "require both storage equations and a shared transfer"
        if closed
        else "check public paths after assembly",
    }


def _blocks(
    rows: list[dict], target: str, names: list[str], units: dict
) -> Iterator[dict]:
    """Produce forced response hypotheses without using other target histories."""
    data = [
        {
            "id": r["trajectory_id"],
            "time": r["time"],
            "targets": {target: r["targets"][target]},
            "supplied": r["inputs"] | r["auxiliaries"],
        }
        for r in rows
    ]
    prefix = scalar._prefix(set(units))
    observed = np.concatenate([r["targets"][target] for r in rows])
    energy = max(
        float(np.sum((observed - observed.mean()) ** 2)), len(observed) * 1e-16
    )
    yield from scalar._sparse(data, target, units, prefix, energy)
    for joint in (False, True):
        yield from scalar._memory(data, target, names, prefix, energy, joint=joint)


def _replace(base: dict, block: dict, target: str, targets: list[str]) -> dict:
    """Splice a generated equation and its internal states, removing unused terms."""
    graph, formula = base["graph"], base["formula"]
    edges = graph["sources"] | block["graph"]["sources"]
    live = set().union(*(_ancestors(t, edges)[0] for t in targets))
    new_graph = {}
    for name, body in graph.items():
        new_graph[name] = {
            k: v for k, v in (body | block["graph"][name]).items() if k in live
        }
    if target not in block["graph"]["initializers"]:
        new_graph["initializers"].pop(target, None)
    parser = RestrictedParser()
    used = set()
    new_formula = {}
    for field in ("equations", "initializers"):
        values = formula[field] | block["formula"][field]
        new_formula[field] = {n: v for n, v in values.items() if n in live}
        for n, v in new_formula[field].items():
            used.update(parser.parse(v, location=n).symbols)
    params = formula["parameters"] | block["formula"]["parameters"]
    new_formula["parameters"] = {k: v for k, v in params.items() if k in used}
    evidence = base["evidence"] | block["evidence"] | {"replacement": target}
    for field in ("memory_drivers", "screen_by_target"):
        evidence[field] = {
            k: v
            for k, v in evidence.get(field, {}).items()
            if k in live and k != target
        }
    return {
        "family": block["family"],
        "graph": new_graph,
        "formula": solver.validate_formula(new_graph, new_formula),
        "evidence": evidence,
    }


def _memory_bindings(contract: dict, block: dict, target: str) -> list[dict]:
    """Bind filters in a scalar projection only when both edges exist.

    A shifted output coordinate is not a separate internal memory. Fitted
    checks subsequently repeat the path test on the effective equations.
    """
    graph = block["graph"]
    coordinate = block["evidence"].get("coordinate")
    edges = graph["sources"]
    result = []
    for path in contract["required_paths"]:
        if path["kind"] != "delayed_path" or path["target"] != target:
            continue
        memories = sorted(
            state
            for state in graph["initializers"]
            if state not in (target, coordinate)
            and state in edges[target]
            and path["source"] in edges[state]
        )
        if memories:
            result.append(
                {"requirement_id": path["requirement_id"], "memory_states": memories}
            )
    return result


def _initial_score(
    spec: dict, parsed: list, names: list[str], truth: np.ndarray, scale: np.ndarray
) -> float | None:
    """Compare all candidate starts on the same free, whole-event rollout."""
    model = solver._Rollout(spec["graph"], spec["formula"], names, 2)
    try:
        with np.errstate(over="raise", invalid="raise"):
            values = model.run(
                [model.record(r) for r in parsed],
                [spec["formula"]["parameters"][k] for k in model.parameters],
            )
            return float(np.mean(solver._residual(values, truth, scale) ** 2))
    except ArithmeticError:
        return None


def _group(spec: dict) -> str:
    if spec["evidence"].get("transfer"):
        return "paired balance"
    family = spec["family"]
    if "replacement" in spec["evidence"]:
        return family
    route = family.split("-")[0] if spec["evidence"].get("assignments") else "base"
    return "relaxation-" + route + "-" + family.split("-")[-1]


def _rounds(buckets: dict) -> Iterator[dict]:
    """Give every viable family one turn before any family's second turn."""
    for records in buckets.values():
        records.sort(
            key=lambda r: (
                r["initial_nmse"],
                len(r["formula"]["parameters"]),
                content_hash(r["formula"]),
            )
        )
    for i in range(max(map(len, buckets.values()), default=0)):
        eligible = [r[i] for r in buckets.values() if len(r) > i]
        yield from sorted(eligible, key=lambda r: (r["initial_nmse"], _group(r)))


def preflight(contract: dict, spec: dict, rows: list[dict]) -> dict:
    """Test admissibility, keeping an unresolved required input open for repair."""
    # The older scalar preflight assumes linear response to its listed features.
    # Clipping invalidates that proof. Keep the history bound for those models.
    clipped = any("max(" in rhs for rhs in spec["formula"]["equations"].values())
    if contract.get("balance"):
        public = balance.checks(contract, rows, spec)
        reasons = public["reasons"].copy()
    elif clipped and contract["mode"] == "scalar":
        solver._rows(rows, "train")
        solver.validate_formula(spec["graph"], spec["formula"])
        public = checks.structure(contract, spec, spec["graph"]["sources"])
        reasons = public["violations"].copy()
    else:
        return checks.preflight(contract, spec, rows)
    scales = {
        n: max(float(np.std(np.concatenate([r["targets"][n] for r in rows]))), 1e-8)
        for n in contract["targets"]
    }
    histories = checks._histories(spec["graph"], rows, scales)
    if histories["post_initial_nmse_lower_bound"] > checks.MEAN_LIMIT:
        reasons.append("identical histories preclude the mean objective")
    return {
        "reasons": reasons,
        "public": public,
        "histories": histories,
        "strict_pointwise_excluded": histories["pointwise_conflict"],
    }


def generate(contract: dict, rows: list[dict], limit: int) -> dict:
    """Compose, check, rank, then diversify. No task ID or held event is used."""
    if limit < 1:
        raise ValueError("Expected positive fit limit")
    if contract.get("mode") == "isolated":
        return isolated_store.generate(contract, rows, limit)
    rows = sorted(rows, key=lambda r: r["trajectory_id"])
    parsed = solver._rows(rows, "train")
    menu = opportunities(contract)
    names = sorted(contract["targets"])
    truth = solver._targets(parsed, names)
    scale = np.maximum(truth.std(axis=1), 1e-8)
    counts = defaultdict(Counter)
    buckets = defaultdict(list)
    seen = set()

    def consider(spec: dict) -> None:
        group = _group(spec)
        count = counts[group]
        count["generated"] += 1
        key = content_hash(spec["formula"])
        if key in seen:
            count["duplicate"] += 1
            return
        seen.add(key)
        if contract.get("balance"):
            if not spec["evidence"].get("transfer"):
                count["no paired balance"] += 1
                return
        elif not checks.structure(contract, spec, spec["graph"]["sources"])["valid"]:
            count["missing public structure"] += 1
            return
        score = _initial_score(spec, parsed, names, truth, scale)
        if score is None:
            count["nonfinite start"] += 1
            return
        count["screened"] += 1
        buckets[group].append(spec | {"initial_nmse": score})

    # Run every generic constructor. A closed two-store requirement vetoes a
    # stand-alone replacement even when the observed series alone fits well.
    coupled = systems.generate(contract, rows, 24, allow_empty_paths=True)
    for spec in coupled:
        if not spec["evidence"]["memory_drivers"] and not contract["required_paths"]:
            spec["family"] = spec["family"].replace("filtered-", "relaxation-")
            if not spec["evidence"]["quiet_levels"]:
                spec["family"] = spec["family"].replace("-quiet-", "-zero-")
        consider(spec)
    if contract.get("balance"):
        for spec in balance.generate(contract, rows):
            consider(spec)
    starts = list(chain.from_iterable(buckets.values()))
    # One common context for the other equations, before the replacement search.
    context = min(starts, key=lambda s: s["initial_nmse"], default=None)
    for target in menu["outputs"]:
        for block in _blocks(rows, target, menu["signals"], contract["units"]):
            if set(names) == {target}:
                block["evidence"].update(
                    replacement=target,
                    assignments=_memory_bindings(contract, block, target),
                )
                consider(block)
            elif context is not None:
                consider(_replace(context, block, target, names))
            else:
                counts[block["family"]]["no joint starting graph"] += 1
    # Keep the 12-fit prefix comparable. In the extended budget reserve
    # remaining slots for unrepresented widths of the coupled search before
    # taking further turns. This uses the proxy ranking, never saved models.
    ranked = list(_rounds(buckets))
    index = {content_hash(s["formula"]): s for s in ranked}
    priority = [
        index[k] for s in coupled[:12] if (k := content_hash(s["formula"])) in index
    ]
    shortlist = []
    considered = set()
    for spec in chain(ranked[:12], priority, ranked[12:]):
        key = content_hash(spec["formula"])
        if key in considered:
            continue
        considered.add(key)
        audit = preflight(contract, spec, rows)
        if audit["reasons"]:
            counts[_group(spec)]["preflight failed"] += 1
            continue
        counts[_group(spec)]["selected for fit"] += 1
        shortlist.append({"spec": spec, "preflight": audit})
        if len(shortlist) == limit:
            break
    return {"menu": menu, "counts": dict(counts), "shortlist": shortlist}
