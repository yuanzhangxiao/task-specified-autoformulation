"""Recover isolated delayed transfers across a frozen set of training fits."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from autoformalism.research import (
    candidate_fitting,
    decay_refit,
    fit_contrasts,
    fit_protection,
    indirect_refit,
    indirect_route,
    response_area,
    transfer_design,
    transfer_revision,
    transfer_shapes,
)
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.construction_parameter_audit import _names
from autoformalism.research.structural_span import Family
from autoformalism.staged_topology import content_hash

PROTOCOL = "transfer-recovery-1"
ARMS = ("downstream", "amplitude_joint")
Checkpoint = Callable[[str, Callable[[], dict]], dict]


@dataclass(frozen=True)
class Exposure:
    """A signed upstream integral and its mediated path on one training pair."""

    edit: dict
    pair: dict
    area: response_area.Area
    policy: dict


@dataclass(frozen=True)
class Source:
    """One lineage's settled alternatives and its replayed protection history."""

    spec: dict
    fits: dict[str, dict]
    anchors: list[dict]
    exposure: Exposure | None = None


def structure(spec: dict) -> str:
    """Starting values may differ. Equations, graph, initializers and names may not."""
    f = spec["formula"]
    return content_hash(spec | {"formula": f | {"parameters": sorted(f["parameters"])}})


def _agreement(trials: list[dict], edit: dict) -> bool:
    """Retain one representative per settled arm, before scoring any edits."""
    if len(trials) != 2 or [t["search"]["start"] for t in trials] != [0, 1]:
        return False
    if trials[0]["search"].get("starting_parameters") == trials[1]["search"].get(
        "starting_parameters"
    ):
        return False
    for t in trials:
        if not (
            t["search"].get("terminal_matches")
            and t.get("area_preserved")
            and t["path"]["passed"]
            and not t["reasons"]
            and (t["arm"] != "downstream" or t["upstream_fixed"])
        ):
            return False
    a, b = trials
    for name in (edit["target"], edit["downstream"]):
        x, y = a["response"][name], b["response"][name]
        if abs(x["at_observed_time"] - y["at_observed_time"]) > 1e-4 * abs(
            x["observed"]
        ):
            return False
    return all(
        abs(a["response"][n][k] - b["response"][n][k]) <= 1e-4
        for n in (edit["target"], edit["downstream"])
        for k in ("peak", "waveform")
    )


def mediated(
    contract: dict, parent: dict, train: list, timing: dict, record: dict
) -> Source | None:
    """Recover training arms after shortcut removal. Ignore all later revisions."""
    if (
        record["timing_sha256"] != content_hash(timing)
        or record["protocol"] != indirect_refit.PROTOCOL
        or any(
            r["training_only"] is not True or r["promoted"] is not False
            for r in (record, timing)
        )
        or timing["status"] != "review_child"
    ):
        raise ValueError("Inconsistent mediated training receipts")
    action = (indirect_refit.summary(record).get("feedback") or {}).get("action")
    if action != "investigate_delayed_transfer":
        return None
    pair = timing["conflict"]
    edit = indirect_route.propose(
        contract,
        timing["proposal"]["spec"],
        driver=pair["driver"],
        target=pair["target"],
        parameters=timing["report"]["fit"]["parameters"],
    )
    if not edit or edit != record["edit"]:
        raise ValueError("Changed mediated equations")
    refs = indirect_refit._references(contract, parent, train, timing)
    e = indirect_refit._engine(
        contract, edit["spec"], train, refs[-1]["fit"]["rk4_substeps"]
    )
    area, policy = response_area.prepare(e, timing, edit["downstream"])
    if area is None or policy != record["area_policy"]:
        raise ValueError("Changed exposure protection")
    fits = {}
    for arm in ARMS:
        trials = [t for t in record["trials"] if t["arm"] == arm]
        if not _agreement(trials, edit):
            continue
        for t in trials:
            check = indirect_refit._evaluate(
                e, edit, refs, timing, t["search"], arm, area=area
            )
            if check != t:
                raise ValueError("Changed mediated fit on replay")
        fits[arm] = trials[0]["fit"]
    # Even a lineage with no eligible starts still supplies its guardrails.
    return Source(edit["spec"], fits, refs, Exposure(edit, pair, area, policy))


def _frozen_losses(ref: dict, parent: dict, dst: str) -> set[str]:
    """A receiver can improve totals or its own response, never another target."""
    caps = fit_protection.limits(ref)
    lost = set()

    def floor(values):
        return sum(v for k, v in values.items() if k != dst) / len(values)

    if floor(parent["per_target"]) > caps["nmse"] + fit_protection.ROUND_OFF:
        lost.add("overall")
    for event, cap in caps["total_by_event"].items():
        if floor(parent["events"][event]) > cap + fit_protection.ROUND_OFF:
            lost.add(event)
    for name, limit in caps["per_target"].items():
        if name == dst:
            continue
        if parent["per_target"][name] > limit + fit_protection.ROUND_OFF:
            lost.add(name)
        for event, row in caps["events"].items():
            if parent["events"][event][name] > row[name] + fit_protection.ROUND_OFF:
                lost.add(f"{event}/{name}")
    for a, b in zip(ref["landmarks"], parent["landmarks"], strict=True):
        if any(a[k] != b[k] for k in ("trajectory_id", "target")):
            raise ValueError("Different protection fold")
        if (
            a["target"] != dst
            and a.get("reversal_retained")
            and not b.get("reversal_retained")
        ):
            lost.add(f"reversal/{a['trajectory_id']}/{a['target']}")
    for p in fit_contrasts.regressions(ref["contrasts"], parent["contrasts"]):
        if p["target"] != dst:
            lost.add("/".join(p[k] for k in ("driver", "target", "on", "off")))
    return lost


def _check_exposures(e, params: dict, exposures: dict[str, Exposure]) -> dict:
    """Recheck every original window and cut on both integration grids."""
    result = {}
    for label, g in exposures.items():
        path = indirect_refit.path_check(e, g.edit, params, g.pair, area=g.area)
        result[label] = {
            "limit": g.area.limit,
            "path": path,
            "area_preserved": all(row["area"]["preserved"] for row in path["checks"]),
        }
    return result


def _inventory(e, report, curves, anchors, exposures):
    params = report["fit"]["parameters"]
    free = {name for name, flag in zip(e.keys, e.free, strict=True) if flag}
    if any(params[k] != v for k, v in e.formula["parameters"].items() if k not in free):
        raise ValueError("Changed fixed coordinate")
    for path in transfer_design.inventory(e.contract, e.spec, free):
        if any(
            (path["upstream"], path["downstream"], path["memory"])
            != (g.edit["target"], g.edit["downstream"], g.edit["memory"])
            for g in exposures.values()
        ):
            continue
        pairs = transfer_design.contrasts(path, report)
        row = {
            "path": path,
            "status": "screened",
            "nmse": report["nmse"],
            "curves_sha256": content_hash(curves),
            "fit_sha256": content_hash(report["fit"]),
            "passing": [],
            "frozen_losses": [],
            "reasons": report["reasons"],
            "responses": transfer_revision._responses(report, pairs),
        }
        if not pairs or report["reasons"]:
            yield row
            continue
        checks = _check_exposures(e, params, exposures)
        lost = set().union(
            *(_frozen_losses(a, report, path["downstream"]) for a in anchors)
        )
        for name, check in checks.items():
            if not check["area_preserved"]:
                lost.add(f"area/{name}")
        upstream = path["upstream"]
        row.update(
            upstream_sha256=content_hash([r["predicted"][upstream] for r in curves]),
            exposures=checks,
            frozen_losses=sorted(lost),
            upstream_responses=transfer_revision._responses(
                report, [p | {"target": upstream} for p in pairs]
            ),
        )
        if lost:
            row["status"] = "incompatible_frozen_upstream"
        elif all(c["path"]["passed"] for c in checks.values()):
            row["status"] = "eligible"
        else:
            row["reasons"] = ["mediated_path_check_failed"]
        yield row


def _certify(src, arm, contract, train, anchors, exposures, review):
    """Rebuild nominated options and independently rerun all original gates."""
    witnesses = []
    audited = []
    base = src.fits[arm]
    engine = indirect_refit._engine(contract, src.spec, train, base["rk4_substeps"])
    parent, curves = decay_refit.replay(engine, base)
    params = base["parameters"]
    for entry in review["paths"]:
        path = entry["path"]
        pairs = transfer_design.contrasts(path, parent)
        if transfer_revision._responses(parent, pairs) != entry["responses"]:
            raise ValueError("Changed transfer response set")
        options = {
            o["family"]: o for o in transfer_revision._options(engine, path, params)
        }
        if entry.get("extension"):
            extra = transfer_shapes.propose_three(
                contract,
                src.spec,
                upstream=path["upstream"],
                memory=path["memory"],
                input_scale=path["input_scale"],
                parameters=params,
            )
            if extra:
                options[extra["family"]] = extra
        for child in entry["children"]:
            option = options.get(child["family"])
            if option is None or option["spec"] != child["spec"]:
                raise ValueError("Changed transfer equations")
            for i, t in enumerate(child["trials"]):
                if t["status"] != "review_child":
                    continue
                fit = t["fit"]
                e = indirect_refit._engine(
                    contract, child["spec"], train, base["rk4_substeps"]
                )
                check = transfer_revision._evaluate(
                    e, path, option, pairs, anchors, parent, curves, t["search"]
                )
                if (
                    check != t
                    or t["search"]["starting_parameters"] != option["starts"][i]
                ):
                    raise ValueError("Changed transfer witness on replay")
                checks = _check_exposures(e, fit["parameters"], exposures)
                passed = all(
                    x["path"]["passed"] and x["area_preserved"] for x in checks.values()
                )
                audited.append(
                    {
                        "family": child["family"],
                        "start": i,
                        "terminal_matches": t["search"]["terminal_matches"],
                        "fit_sha256": content_hash(fit),
                        "curves_sha256": t["curves_sha256"],
                        "lost": check["lost"],
                        "exposures": checks,
                        "passed": passed,
                    }
                )
                if passed:
                    witnesses.append(child["family"])
    return {"passing": sorted(set(witnesses)), "audited": audited}


def _private(spec: dict, name: str) -> set[str]:
    """Parameters used only in the upstream dynamical and initialization block."""
    graph = spec["graph"]
    f = Family(spec, [name])
    block = set()
    todo = [name]
    while todo:
        state = todo.pop()
        if state in block or state not in f.equations:
            continue
        block.add(state)
        todo.extend(graph["sources"][state])
        todo.extend(f.rules.get(state, {}).get("state_initials", ()))
    inside, outside = set(), set()
    for expressions in (f.equations, f.initial):
        for node, rhs in expressions.items():
            (inside if node in block else outside).update(_names(rhs))
    return inside.intersection(f.parameters) - outside


def _swaps(contract, train, sources, branches, records) -> list[dict]:
    """Swap the upstream block only. Never select, optimize or score a new candidate."""
    comparisons = []
    for row in branches:
        if "checkpoint" not in row:
            continue
        path = row["path"]
        name = path["upstream"]
        children = records[row["checkpoint"]]["paths"][0]["children"]
        for alt in branches:
            if (
                "checkpoint" not in alt
                or path != alt["path"]
                or row["upstream_sha256"] == alt["upstream_sha256"]
            ):
                continue
            donor = sources[alt["source"]].fits[alt["arm"]]["parameters"]
            for child in children:
                family = child["family"]
                if family not in set(row["passing"]) | set(alt["passing"]):
                    continue
                if (
                    not child["trials"]
                    or not child["trials"][0]["search"]["terminal_matches"]
                ):
                    continue
                trial = child["trials"][0]
                if "fit" not in trial:
                    continue
                spec = child["spec"]
                fit = trial["fit"]
                p = fit["parameters"]
                change = {
                    k: donor[k]
                    for k in sorted(_private(spec, name))
                    if k in donor and p[k] != donor[k]
                }
                out = {
                    "receiver": row["checkpoint"],
                    "donor": alt["checkpoint"],
                    "family": family,
                    "start": 0,
                    "changed": change,
                    "before": trial["responses"],
                    "status": "unresolved",
                    "diagnostic_only": True,
                }
                comparisons.append(out)
                if not change:
                    continue
                e = indirect_refit._engine(contract, spec, train, fit["rk4_substeps"])
                result = e.replay({"parameters": p | change})
                if result is None:
                    continue
                curves = result[1]["curves"]
                if (
                    content_hash([r["predicted"][name] for r in curves])
                    != alt["upstream_sha256"]
                ):
                    out["status"] = "incomplete_upstream_swap"
                    continue
                after = candidate_fitting._describe(e, *result)
                out.update(
                    status="replayed",
                    reasons=after["reasons"],
                    after=transfer_revision._responses(after, row["responses"]),
                )
    return comparisons


def run(
    contract: dict,
    train: list[dict],
    sources: dict[str, Source],
    *,
    checkpoint: Checkpoint | None = None,
) -> dict:
    """Freeze a comparable pool, then search every distinct feasible route.

    Anchors are previously certified reports, never minima over arbitrary
    attempts. Use the union of the sign and accuracy obligations for search.
    Final qualification requires the intersection of every source's guards.
    """
    solver._rows(train, "train")
    labels = sorted(sources)
    if not labels or any(not src.anchors for src in sources.values()):
        raise ValueError("Expected protected transfer sources")
    if len({structure(src.spec) for src in sources.values()}) != 1:
        raise ValueError("Different transfer structures")
    refs = {content_hash(a): a for k in labels for a in sources[k].anchors}
    anchors = [refs[k] for k in sorted(refs)]
    steps = anchors[-1]["fit"]["rk4_substeps"]
    if any(a["fit"]["rk4_substeps"] != steps for a in anchors):
        raise ValueError("Different replay resolutions")
    exposures = {k: sources[k].exposure for k in labels if sources[k].exposure}
    rows = []
    seen = {}
    inputs = {}
    for label in labels:
        src = sources[label]
        inputs[label] = {
            "spec": content_hash(src.spec),
            "anchors": [content_hash(a) for a in src.anchors],
            "fits": {k: content_hash(t) for k, t in src.fits.items()},
            "policy": src.exposure.policy if src.exposure else None,
        }
        e = indirect_refit._engine(contract, src.spec, train, steps)
        for arm, fit in sorted(src.fits.items()):
            parent, curves = decay_refit.replay(e, fit)
            for row in _inventory(e, parent, curves, anchors, exposures):
                row.update(source=label, arm=arm)
                rows.append(row)
                if row["status"] != "eligible":
                    continue
                key = content_hash(
                    [row["path"], row["curves_sha256"], fit["parameters"]]
                )
                if key in seen:
                    row.update(status="duplicate", duplicate_of=seen[key])
                else:
                    seen[key] = [label, arm]
    plan = {
        "protocol": PROTOCOL,
        "training_only": True,
        "promoted": False,
        "fold": content_hash([contract, train]),
        "sources": inputs,
        "anchors": sorted(refs),
        "branches": rows,
    }
    digest = content_hash(plan)
    if checkpoint and checkpoint("pool", lambda: plan) != plan:
        raise ValueError("Changed frozen transfer pool")
    decisions = []
    records = {}
    for row in rows:
        if row["status"] != "eligible":
            decisions.append(row)
            continue
        src = sources[row["source"]]
        params = src.fits[row["arm"]]["parameters"]
        compute = partial(
            transfer_revision.run,
            contract,
            src.spec,
            train,
            params,
            anchors,
            only_path=row["path"],
        )
        name = content_hash([digest, row])
        review = checkpoint(name, compute) if checkpoint else compute()
        if (
            review.get("curves_sha256") != row["curves_sha256"]
            or review.get("inputs_sha256")
            != content_hash(
                [
                    content_hash([contract, src.spec, train, params, anchors]),
                    row["path"],
                ]
            )
            or [p["path"] for p in review["paths"]] != [row["path"]]
        ):
            raise ValueError("Changed frozen transfer replay")
        detail = transfer_revision.summary(review)
        records[name] = review
        checks = _certify(src, row["arm"], contract, train, anchors, exposures, review)
        decisions.append(
            row
            | checks
            | {
                "status": "review_child" if checks["passing"] else "no_witness",
                "checkpoint": name,
                "search": detail,
            }
        )
    return plan | {
        "pool_sha256": digest,
        "branches": decisions,
        "swaps": _swaps(contract, train, sources, decisions, records),
        "status": "review_child"
        if any(row["passing"] for row in decisions)
        else "no_witness",
    }


def ordinary(contract: dict, spec: dict, train: list, record: dict) -> Source | None:
    """Collect settled terminals even if the graph had no prior timing edit."""
    fit = record["fit"]
    if not (
        fit
        and record.get("numerical_agreement")
        and record["decision"]["action"]
        in {"review_equations", "review_input", "retain"}
        and len(contract["targets"]) >= 2
    ):
        return None
    steps = fit["rk4_substeps"]
    e = indirect_refit._engine(contract, spec, train, steps)
    free = {name for name, flag in zip(e.keys, e.free, strict=True) if flag}
    if not transfer_design.inventory(contract, spec, free):
        return None
    selected, curves = decay_refit.replay(e, fit)
    if curves != record["curves"]:
        raise ValueError("Different selected transfer replay")
    fits = {"selected": fit}
    for i, a in enumerate(record["attempts"]):
        if (
            not a.get("terminal_matches")
            or a.get("violations")
            or not a.get("report")
            or a.get("eligible") is False
            or a["stage"] not in {"pooled", "protected", "joint"}
            or a["report"]["reasons"]
        ):
            continue
        saved = a["report"]["fit"]
        if saved["parameters"] == fit["parameters"]:
            continue
        original = indirect_refit._engine(contract, spec, train, saved["rk4_substeps"])
        decay_refit.replay(original, saved)
        common = e.replay({"parameters": saved["parameters"]})
        if common is not None:
            fits[f"{a['stage']}-{i}"] = common[0]
    refs = [selected]
    if "before" in record:
        refs.insert(0, decay_refit.replay(e, record["before"]["fit"])[0])
    return Source(spec, fits, refs)
