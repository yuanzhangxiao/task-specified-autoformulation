"""Diagnose compensating response errors using graph-local parameter exchanges.

All source reports come from a replayed transfer recovery pool. A controlled
swap can expose a tradeoff in this fitted model, never physiological causation.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np

from autoformalism.research import (
    candidate_fitting,
    decay_refit,
    fit_protection,
    indirect_refit,
    transfer_design,
    transfer_shapes,
)
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research import (
    transfer_joint as joint,
)
from autoformalism.research import (
    transfer_recovery as recovery,
)
from autoformalism.research import (
    transfer_revision as revision,
)
from autoformalism.staged_topology import content_hash

PROTOCOL = "transfer-compensation-1"
MARGIN = 1e-4
MODES = (
    "fixed_source",
    "local_joint",
    "retime_joint",
    "preserve_nmse",
    "restore_source",
    "both_references",
)


def _align(items: list[dict], keys: list[tuple]) -> list[dict]:
    """Never pair rows by position, time alone, or the size of the error."""
    index = {transfer_design.key(x): x for x in items}
    if len(index) != len(items) or set(index) != set(keys) or len(keys) != len(items):
        raise ValueError("Different intervention pairs")
    return [index[k] for k in keys]


def diagnose(row: dict, donor: dict, swap: dict) -> list[dict]:
    """Flag conflicts only when the source improves on the same matched pair."""
    if (
        swap["status"] != "replayed"
        or swap.get("reasons")
        or not swap.get("changed")
        or not any(
            w["family"] == swap["family"]
            and w["start"] == swap["start"]
            and w["terminal_matches"]
            and w["passed"]
            for w in row["audited"]
        )
    ):
        return []
    path = row["path"]
    if (
        path != donor["path"]
        or row["checkpoint"] != swap["receiver"]
        or donor["checkpoint"] != swap["donor"]
    ):
        raise ValueError("Inconsistent response swap")
    keys = [transfer_design.key(x) for x in row["responses"]]
    fields = ("peak", "waveform")
    findings = []
    for u, v, a, b in zip(
        *[
            _align(group, keys)
            for group in (
                row["upstream_responses"],
                donor["upstream_responses"],
                swap["before"],
                swap["after"],
            )
        ],
        strict=True,
    ):
        for left, right, target in (
            (u, v, path["upstream"]),
            (a, b, path["downstream"]),
        ):
            if (
                left["target"] != target
                or right["target"] != target
                or left["observed"] != right["observed"]
                or left["peak_time"] != right["peak_time"]
            ):
                raise ValueError("Changed observed response")
        gains = {k: u[k] - v[k] for k in fields}
        costs = {k: b[k] - a[k] for k in fields}
        if (
            not u["adequate"]
            or not v["adequate"]
            or not a["adequate"]
            or min(gains.values()) < 0
            or max(gains.values()) <= MARGIN
            or max(costs.values()) <= MARGIN
        ):
            continue
        findings.append(
            {
                **{k: a[k] for k in ("driver", "on", "off", "start")},
                "upstream_error_reduction": gains,
                "downstream_error_increase": costs,
                "lost_adequacy": not b["adequate"],
                "worsened": [k for k in fields if costs[k] > MARGIN],
            }
        )
    return findings


def _paired(report, up, down):
    return [
        x
        for group in (up, down)
        for x in _align(
            revision._responses(report, group), [transfer_design.key(p) for p in group]
        )
    ]


def _areas(guards):
    """Intersect identical windows once during search. Replay each separately."""
    areas = {}
    for g in guards.values():
        a = g.area
        key = (
            a.channel,
            a.samples.start,
            a.samples.stop,
            a.on.start,
            a.off.start,
            a.observed,
            tuple(a.weights),
        )
        if key not in areas or areas[key].limit > a.limit:
            areas[key] = a
    return list(areas.values())


@dataclass
class Problem:
    """The two fits, reconstructed child and common protections for one swap."""

    engine: candidate_fitting._Engine
    path: dict
    option: dict
    active: list[str]
    origin: dict
    donor: dict
    refs: list[dict]
    guards: dict
    baseline: list[dict]
    alternative: list[dict]
    upstream: list[str]
    rates: list[str]
    donor_signal: str
    baseline_prefix: dict


def _problem(contract, train, sources, record, row, donor, swap):
    src = sources[row["source"]]
    old = src.fits[row["arm"]]
    e = indirect_refit._engine(contract, src.spec, train, old["rk4_substeps"])
    path = row["path"]
    family = swap["family"]
    if family == "erlang_three":
        option = transfer_shapes.propose_three(
            contract,
            src.spec,
            upstream=path["upstream"],
            memory=path["memory"],
            input_scale=path["input_scale"],
            parameters=old["parameters"],
        )
    else:
        option = next(
            o
            for o in revision._options(e, path, old["parameters"])
            if o["family"] == family
        )
    (entry,) = record["paths"]
    (child,) = [c for c in entry["children"] if c["family"] == family]
    trial = child["trials"][swap["start"]]
    if not option or child["spec"] != option["spec"] or entry["path"] != path:
        raise ValueError("Different transfer equations")
    spec = child["spec"]
    engine = indirect_refit._engine(contract, spec, train, old["rk4_substeps"])
    report, curves = decay_refit.replay(engine, trial["fit"])
    if (
        content_hash(curves) != trial["curves_sha256"]
        or trial["status"] != "review_child"
    ):
        raise ValueError("Different compensated fit")
    p = trial["fit"]["parameters"]
    private = recovery._private(spec, path["upstream"])
    alternative = sources[donor["source"]].fits[donor["arm"]]["parameters"]
    change = {
        k: alternative[k]
        for k in private
        if k in alternative and p[k] != alternative[k]
    }
    if not change or change != swap["changed"]:
        raise ValueError("Unverified upstream block")
    up = row["upstream_responses"]
    down = row["responses"]
    baseline = _paired(report, up, down)
    if baseline != up + swap["before"]:
        raise ValueError("Different reference responses")
    switched = engine.replay({"parameters": p | change})
    if switched is None:
        raise ValueError("Invalid upstream exchange")
    other = candidate_fitting._describe(engine, *switched)
    signal = content_hash(
        [x["predicted"][path["upstream"]] for x in switched[1]["curves"]]
    )
    if (
        other["reasons"]
        or signal != donor["upstream_sha256"]
        or _paired(other, up, down)
        != _align(donor["upstream_responses"], list(map(transfer_design.key, up)))
        + swap["after"]
    ):
        raise ValueError("Different exchanged responses")
    refs = {content_hash(a): a for src in sources.values() for a in src.anchors}
    guards = {k: v.exposure for k, v in sources.items() if v.exposure}
    active = [
        path["gain"],
        path["rate_parameter"],
        *path["nuisance"],
        *option["new_parameters"],
    ]
    free = {k for k, x in zip(engine.keys, engine.free, strict=True) if x}
    if (
        active != child["active"]
        or set(active) & private
        or not set(active + list(change)) <= free
    ):
        raise ValueError("Invalid transfer coordinates")
    return Problem(
        engine,
        path,
        option,
        active,
        p,
        p | change,
        [*(refs[k] for k in sorted(refs)), report],
        guards,
        baseline,
        _paired(other, up, down)[: len(up)],
        sorted(change),
        joint.log_rates(spec, path, free),
        signal,
        _prefix(curves, guards),
    )


def _search(m: Problem, mode: str):
    """Keep bounds and starts common across comparisons with the same freedom."""
    origin = m.donor if mode == "fixed_source" else m.origin
    active = set(m.active)
    if mode != "fixed_source":
        active.update(m.upstream)
    rates = set(m.rates) | {m.path["rate_parameter"]}
    if m.option.get("cascade_rate_parameter"):
        rates.add(m.option["cascade_rate_parameter"])
    if mode not in {"fixed_source", "local_joint"}:
        active.update(rates)
    limits = joint.targets(mode, m.baseline, m.alternative)
    cap = m.refs[-1]["nmse"] if mode == "preserve_nmse" else None
    search = joint.JointSearch(
        m.engine,
        sorted(active),
        m.refs,
        m.baseline,
        limits,
        _areas(m.guards),
        origin,
        cap,
    )
    search.bound(
        rates, set(m.upstream) | {m.path["gain"]}, m.option.get("shape_parameter")
    )
    other = dict(m.donor)
    if mode == "fixed_source":
        rate = m.path["rate_parameter"]
        other[rate] -= np.log(2.0)
    encoded = search.encode(m.engine.vector(other))
    # A donor outside the local box can only supply a projected starting point.
    bounded = np.clip(encoded, search.lo, search.hi)
    if not np.array_equal(bounded, encoded):
        other = dict(zip(m.engine.keys, search.decode(bounded).tolist(), strict=True))
    return search, [origin, other]


def _relative(u: list[dict], down: list[dict], new: list[dict]) -> dict:
    """Keep absolute goals and comparisons to both upstream fits distinct."""

    def meets(ref):
        return all(
            x["adequate"] and x["peak"] <= p and x["waveform"] <= w
            for x, (p, w) in zip(new, ref, strict=True)
        )

    return {
        mode: meets(joint.targets(mode, u, down))
        for mode in ("retime_joint", "restore_source", "both_references")
    }


def _prefix(curves: list[dict], exposures: dict) -> dict:
    """Track excess and deficit before the receiver extremum, in native units."""
    by_id = {x["trajectory_id"]: x for x in curves}
    result = {}
    for label, g in exposures.items():
        pair = g.pair
        y = []
        for k in ("predicted", "observed"):
            y.append(
                np.subtract(*[by_id[pair[j]][k][pair["target"]] for j in ("on", "off")])
            )
        delta = (y[0] - y[1])[g.area.samples]
        weights = g.area.weights
        result[label] = {
            "excess": float(weights @ np.maximum(0, delta)),
            "deficit": float(weights @ np.maximum(0, -delta)),
            "relative_absolute_error": float(
                (weights @ abs(delta)) / (weights @ abs(y[1][g.area.samples]))
            ),
        }
    return result


def _repeat_swap(m: Problem, p: dict, new: list[dict]) -> dict:
    """Restore the original donor, including any newly optimized private rates."""
    name = m.path["upstream"]
    private = recovery._private(m.option["spec"], name)
    change = {k: m.donor[k] for k in sorted(private) if p[k] != m.donor[k]}
    row = {"diagnostic_only": True, "changed": change, "status": "unresolved"}
    result = m.engine.replay({"parameters": p | change})
    if result is None:
        return row
    curves = result[1]["curves"]
    if content_hash([c["predicted"][name] for c in curves]) != m.donor_signal:
        return row | {"status": "incomplete_upstream_swap"}
    report = candidate_fitting._describe(m.engine, *result)
    if report["reasons"]:
        return row | {"reasons": report["reasons"]}
    n = len(m.alternative)
    after = _paired(report, new[:n], new[n:])
    return row | {
        "status": "replayed",
        "responses": after,
        "receiver_adequate": all(q["adequate"] for q in after[n:]),
        "source_no_worse": all(
            a[k] <= b[k]
            for a, b in zip(after[:n], new[:n], strict=True)
            for k in ("peak", "waveform")
        ),
    }


def _inspect(m: Problem, mode: str, active: list, shot: dict) -> dict:
    """Check a new feasible parameterization against the same historical gates."""
    out = {"status": "unresolved", "search": shot}
    p = shot.get("parameters")
    if p is None:
        return out
    origin = m.donor if mode == "fixed_source" else m.origin
    if set(p) != set(origin) or any(p[n] != origin[n] for n in p if n not in active):
        raise ValueError("Changed frozen compensation parameter")
    point = {"parameters": p}
    replay = m.engine.replay(point)
    if not replay:
        return out | {"reasons": point["replay_reasons"]}
    fit, data = replay
    report = candidate_fitting._describe(m.engine, fit, data)
    size = len(m.alternative)
    new = _paired(report, m.baseline[:size], m.baseline[size:])
    lost = [fit_protection.violations(a, report) for a in m.refs]
    cut = revision._cut(m.engine, m.path, p, m.baseline[size:], m.option)
    guards = recovery._check_exposures(m.engine, p, m.guards)
    passed = bool(
        not report["reasons"]
        and not any(lost)
        and all(q["adequate"] for q in new)
        and cut["passed"]
        and all(v["path"]["passed"] and v["area_preserved"] for v in guards.values())
    )
    checks = _relative(m.baseline, m.alternative, new)
    nmse_ok = report["nmse"] <= m.refs[-1]["nmse"]
    goal = {
        "fixed_source": checks["restore_source"],
        "local_joint": checks["retime_joint"],
        "preserve_nmse": checks["retime_joint"] and nmse_ok,
        **checks,
    }[mode]
    return out | {
        "status": "review_fit" if passed and goal else "declined",
        "prior_checks_passed": passed,
        "feature_goals": checks,
        "nmse_preserved": nmse_ok,
        "fit": fit,
        "nmse": report["nmse"],
        "per_target": report["per_target"],
        "lost": lost,
        "cut": cut,
        "exposures": guards,
        "prefix": _prefix(data["curves"], m.guards),
        "responses": new,
        "repeat_swap": _repeat_swap(m, p, new),
        "reasons": report["reasons"],
        "grid_gap": report["grid_gap"],
        "curves_sha256": content_hash(data["curves"]),
    }


def _audit(m: Problem, mode: str, search: joint.JointSearch, shot: dict) -> dict:
    """Replay the retained and successful terminal points independently."""

    def check(p):
        if p is not None:
            z = search.encode(m.engine.vector(p))
            if not np.all((search.lo - 1e-10 <= z) & (z <= search.hi + 1e-10)):
                raise ValueError("Compensation point outside search bounds")
        try:
            return _inspect(m, mode, search.names, shot | {"parameters": p})
        except (RuntimeError, ArithmeticError, np.linalg.LinAlgError) as error:
            return {"status": "unresolved", "reason": str(error)[:150]}

    result = check(shot["parameters"]) | {"search": shot}
    if not shot["success"] or shot["terminal"] is None:
        return result | {"terminal_check": {"status": "no_converged_terminal"}}
    terminal = (
        result if shot["terminal"] == shot["parameters"] else check(shot["terminal"])
    )
    fields = (
        "status",
        "nmse",
        "responses",
        "curves_sha256",
        "reason",
        "prior_checks_passed",
    )
    return result | {
        "terminal_check": {k: terminal[k] for k in fields if k in terminal}
    }


def _test(m: Problem, key: str, checkpoint) -> list[dict]:
    trials = []
    seen = set()
    for mode in MODES:
        search, starts = _search(m, mode)
        # When the equation has no additional private decay clocks, the
        # second joint comparison would exactly repeat the first.
        if mode == "retime_joint" and set(search.names) == set(m.active + m.upstream):
            continue
        for index, start in enumerate(starts):
            identity = {
                "mode": mode,
                "active": search.names,
                "start": index,
                "parameters": start,
                "goal": [list(v) for v in search.goals],
                "budget": search.limit,
            }
            marker = content_hash([mode, start])
            if marker in seen:
                continue
            seen.add(marker)
            name = content_hash([key, identity])
            shot = (
                checkpoint(name, partial(search.run, start))
                if checkpoint
                else search.run(start)
            )
            trials.append(identity | _audit(m, mode, search, shot))
    return trials


def run(
    contract: dict,
    train: list[dict],
    sources: dict[str, recovery.Source],
    pool: dict,
    records: dict[str, dict],
    *,
    checkpoint: recovery.Checkpoint | None = None,
) -> dict:
    """Consume a replayed pool and test every detected conflict without promotion."""
    solver._rows(train, "train")
    if (
        pool["protocol"] != recovery.PROTOCOL
        or pool["training_only"] is not True
        or pool["promoted"] is not False
        or pool["fold"] != content_hash([contract, train])
    ):
        raise ValueError("Expected the original training pool")
    rows = {b["checkpoint"]: b for b in pool["branches"] if "checkpoint" in b}
    if records.keys() != rows.keys() or any(
        content_hash(records[k]) != rows[k]["search"]["result_sha256"] for k in rows
    ):
        raise ValueError("Changed recovery results")
    refs = sorted({content_hash(a) for s in sources.values() for a in s.anchors})
    inputs = {
        name: {
            "spec": content_hash(s.spec),
            "anchors": [content_hash(a) for a in s.anchors],
            "fits": {k: content_hash(f) for k, f in s.fits.items()},
            "policy": s.exposure.policy if s.exposure else None,
        }
        for name, s in sources.items()
    }
    if refs != pool["anchors"] or inputs != pool["sources"]:
        raise ValueError("Changed recovery references")
    for src in sources.values():
        if (g := src.exposure) and (
            g.edit["spec"] != src.spec
            or g.policy["limit"] != g.area.limit
            or g.policy["observed"]["signed"] != g.area.observed
            or g.policy["downstream"] != g.edit["downstream"]
            or any(g.policy[k] != g.pair[k] for k in ("on", "off", "driver", "target"))
        ):
            raise ValueError("Changed exposure protection")
    menu = []
    for swap in pool["swaps"]:
        row = rows[swap["receiver"]]
        donor = rows[swap["donor"]]
        findings = diagnose(row, donor, swap)
        if findings:
            menu.append({"swap": swap, "findings": findings})
    plan = {
        "protocol": PROTOCOL,
        "training_only": True,
        "promoted": False,
        "pool_sha256": content_hash(pool),
        "menu": menu,
    }
    if checkpoint and checkpoint("conflicts", lambda: plan) != plan:
        raise ValueError("Changed compensation menu")
    reviews = []
    for item in menu:
        sw = item["swap"]
        k = sw["receiver"]
        m = _problem(
            contract, train, sources, records[k], rows[k], rows[sw["donor"]], sw
        )
        trials = _test(m, content_hash([plan, item]), checkpoint)
        ok = sorted({t["mode"] for t in trials if t["status"] == "review_fit"})
        reviews.append(
            {
                "family": sw["family"],
                "receiver": k,
                "donor": sw["donor"],
                "path": m.path,
                "baseline": m.baseline,
                "donor_responses": m.alternative,
                "baseline_nmse": m.refs[-1]["nmse"],
                "baseline_prefix": m.baseline_prefix,
                "upstream_coordinates": m.upstream,
                "private_log_rates": m.rates,
                "trials": trials,
                "passing": ok,
                "status": "review_fit" if ok else "no_witness",
            }
        )
    return plan | {"reviews": reviews}
