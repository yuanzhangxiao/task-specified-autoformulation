"""Test input-product corrections that preserve the scalar response to one input."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import scalar_input_correction as correction
from autoformalism.research.isolated_input_nomination import active_on_intervals
from scripts import run_intervention_edit_search as previous

old, paths, check = previous.old, previous.paths, previous.check


def decay_schedule(rates, anchor: float, count: int) -> list[float]:
    """Cover the inherited positive decay envelope and include the F-only anchor."""
    decays = np.asarray([p[1] for p in rates], dtype=float)
    if (
        not len(decays)
        or not np.isfinite(decays).all()
        or decays.min() <= 0
        or not decays.min() <= anchor <= decays.max()
        or count < 3
    ):
        raise ValueError("Invalid bounded decay schedule")
    low, high = float(min(decays)), float(max(decays))
    if low == high:
        return [low]
    if anchor in (low, high):
        return np.geomspace(low, high, count).tolist()
    share = np.log(anchor / low) / np.log(high / low)
    left = max(1, min(count - 2, round((count - 1) * share)))
    return np.r_[
        np.geomspace(low, anchor, left + 1),
        np.geomspace(anchor, high, count - left)[1:],
    ].tolist()


def nominate(problem, focus, nomination, scalar_panel):
    """Choose the best supported witness-breaking mixed term and square control."""
    names = problem.model["names"]
    if focus not in names or sorted(problem.events) != nomination["fitting_events"]:
        raise ValueError("Focus or fitting-event roster differs")
    families = {}
    catalogue = []
    for item in nomination["candidates"]:
        term = item["term"]
        inputs = term["inputs"]
        idx = [names.index(n) for n in inputs]
        active = sorted(
            k
            for k, event in problem.events.items()
            if active_on_intervals(event.signals, idx, term["centers"])
        )
        kind = "square" if inputs[0] == inputs[1] else "mixed"
        if all(n == focus for n in inputs):
            reason = "could_change_protected_response"
        elif kind == "mixed" and focus not in inputs:
            reason = "outside_focused_mixed_family"
        elif not item["nominated"]:
            reason = "no_registered_witness_support"
        else:
            reason = "supported"
        row = {
            "term": term,
            "kind": kind,
            "reason": reason,
            "active_fitting": active,
            "signature_class": item["signature_class"],
            "witness_prefix": item["evidence"],
            "inactive_nmse_floor": sum(
                s["nmse"] for k, s in scalar_panel["events"].items() if k not in active
            )
            / len(problem.events),
        }
        catalogue.append(row)
        if reason == "supported":
            families.setdefault(kind, []).append(row)
    selected = {
        kind: min(rows, key=lambda r: (-len(r["active_fitting"]), r["term"]["inputs"]))
        for kind, rows in families.items()
    }
    return catalogue, selected


def panel(model, data, target, scale):
    """Forecast with initial observed target and supplied signals, then score."""
    if "correction" not in model:
        return paths._panel(model, data, target, scale)
    events, curves = {}, {}
    for row in data:
        key = row["id"]
        try:
            y = correction.forecast(
                model, **paths.prior.fixed.pilot.inputs(row, target)
            )
            score = paths.prior.fixed.shapes.measure_shape(
                row["time"], row["targets"][target], y, scale
            )
            events[key] = {k: score[k] for k in ("features", "nmse")}
            curves[key] = y
        except paths.prior.fixed.FIT_ERRORS as exc:
            events[key] = {"error": str(exc)}
    if len(events) != len(curves):
        return {"events": events, "status": "forecast_failure"}, curves
    return {
        "events": events,
        "mean_nmse": fmean(e["nmse"] for e in events.values()),
    }, curves


def event_effects(events, term, scalar_curves, curves):
    """Cross-check structural silence on complete piecewise-linear input histories."""
    delta = {}
    for row in events:
        idx = row["id"]
        signals = np.column_stack([row["supplied"][n] for n in term["inputs"]])
        active = active_on_intervals(signals, [0, 1], term["centers"])
        if idx not in curves:
            continue
        difference = float(np.max(np.abs(curves[idx] - scalar_curves[idx])))
        if not active:
            check(difference <= 1e-9, "Frozen scalar changed on an inactive event")
        delta[idx] = {"forcing_active": active, "max_change": difference}
    return delta


def assess(result, problem, fitting, target, term, protections, parent, scalar_curves):
    """Independently audit the joint fit and evaluate the original fitting gate."""
    info = {"status": result["status"], "eligible": False}
    if "model" not in result:
        return info, None
    m = result["model"]
    score, curves = panel(m, fitting, target, problem.scale)
    audits = old.protected._audit(
        problem,
        curves,
        protections["endpoints"],
        protections["ranges"],
        protections["contrast_bounds"],
    )
    check(
        old.protected._passed(audits)
        and np.isclose(result["train_nmse"], score["mean_nmse"], rtol=1e-11, atol=1e-14)
        and m["terms"] == parent["model"]["terms"],
        "Fitting loss, scalar coefficients or protections differ on replay",
    )
    row = {
        "model": m,
        "start": "incumbent",
        "kind": "lag",
        "cost": 3,
        "turns_reproduced": True,
        "fitting": score,
    }
    reason = paths.previous.base._fitting_exclusion(row, parent["fitting"], True)
    return info | {
        "eligible": reason == "evaluate_selection",
        "reason": reason,
        "fitting": score,
        "event_effects": event_effects(fitting, term, scalar_curves, curves),
    }, row


def experiment(root, public, history, source, reference, *, replay=False):
    """Freeze nominations and fitting results before selecting whole-event forecasts."""

    def freeze(name, value):
        p = root / (name + ".json")
        if replay and not p.is_file():
            raise ValueError(f"Missing strict replay receipt {p}")
        return sealed_write(p, value)

    ancestor, upstream = old.prior._verify_sources(public, history, source)
    original = sealed_read(reference / "plan.json")
    source_roster = sealed_read(reference / "fitting-roster.json")
    original_group = original["group"]
    stored = sealed_read(source / original_group / "fitting.json")
    check(
        original["protocol"] == "isolated-input-revision-1"
        and original["train_sha256"] == ancestor["public_train_sha256"]
        and source_roster["plan"] == original["artifact_sha256"]
        and stored["plan"] == ancestor["artifact_sha256"],
        "Conflicting public training or fitting lineage",
    )
    plan = freeze(
        "plan",
        {
            "protocol": "frozen-scalar-input-correction-1",
            "train_sha256": original["train_sha256"],
            "group": original_group,
            "source": stored["artifact_sha256"],
            "reference": source_roster["artifact_sha256"],
            "code": old.local._code(
                correction, previous, old.protected, paths.previous.nomination
            )
            | {Path(__file__).name: old.prior._hash(Path(__file__))},
            "budget": previous.BUDGET,
            "nomination": "Compare one supported mixed product with the focus and "
            "one non-focus square. Maximize active fitting-event count in "
            "each class, breaking ties by input name.",
            "schedule": "Divide the fit allowance equally, with common log decays "
            "including the inherited fitting bounds and previous fitting anchor.",
            "model": "Freeze scalar coefficients. Fit an immediate and a delayed gain "
            "on each product with zero initial correction memory.",
        },
    )
    data = paths.prior.fixed.pilot.load_rows(public, "train")
    rec, fitting, rates, parent, _ = paths._source(
        history, upstream, original_group, data
    )
    group = stored["group"]
    target = upstream["structure"]["target"]
    ids = sorted(data)
    fitting_ids = sorted(e["id"] for e in fitting)
    parity = {"even": 0, "odd": 1}[original_group]
    check(
        len(ids) == 16
        and fitting_ids == ids[parity::2] == source_roster["fitting_events"]
        and rec["artifact_sha256"] == group["source_receipt"]
        and group["rates"] == rates,
        "Mismatched fitting events",
    )
    problem = paths.solver.prepare(
        parent["model"], fitting, group["turns"], group["quiet"]
    )
    contrasts = [
        paths.capacity.prepare_contrast(fitting, target, w) for w in group["witnesses"]
    ]
    protections = {
        "endpoints": old.local.ep.endpoint_constraints(problem, parent["fitting"]),
        "ranges": old.protected.range_constraints(problem, parent["fitting"]),
        "contrast_bounds": old.prior.signed_bounds(
            contrasts, target, original["fraction"]
        ),
    }
    check(
        protections == source_roster["controls"], "Original fitting constraints differ"
    )
    focus_names = set(source_roster["nomination"]["selected"]["inputs"])
    check(len(focus_names) == 1, "A single protected input is required")
    focus = next(iter(focus_names))
    nom = paths.previous.nomination.nominate_terms(
        fitting, target, problem.model["names"]
    )
    check(nom == group["nomination"], "Training witness nomination differs")
    catalogue, families = nominate(problem, focus, nom, parent["fitting"])
    decays = (
        decay_schedule(
            rates,
            source_roster["incumbent"]["rates"][1],
            previous.BUDGET // len(families),
        )
        if families
        else []
    )
    roster = freeze(
        "roster",
        {
            "plan": plan["artifact_sha256"],
            "target": target,
            "focus": focus,
            "events": fitting_ids,
            "families": families,
            "catalogue": catalogue,
            "decays": decays,
            "protections": protections,
            "scale": problem.scale,
        },
    )
    _, scalar_curves = panel(parent["model"], fitting, target, problem.scale)
    outcomes, rows, best = {}, {}, {}
    for family, item in families.items():
        for i, decay in enumerate(decays):
            key = f"{family}/{i:02}"
            identity = paths.digest(
                [roster["artifact_sha256"], key, item["term"], decay]
            )
            result = old.local._checkpoint(
                root / "fits" / key,
                identity,
                replay,
                lambda d=decay, term=item["term"]: correction.fit_cell(
                    problem, d, term, **protections
                ),
            )
            info, row = assess(
                result,
                problem,
                fitting,
                target,
                item["term"],
                protections,
                parent,
                scalar_curves,
            )
            outcomes[key] = info | {"decay": decay}
            if row is not None:
                rows[key] = row
        for category in ("verified", "eligible"):
            ids_now = [
                k
                for k in rows
                if k.startswith(family + "/")
                and (category == "verified" or outcomes[k]["eligible"])
            ]
            if ids_now:
                best[f"{family}_{category}"] = min(
                    ids_now, key=lambda k: (rows[k]["fitting"]["mean_nmse"], k)
                )
    evidence = freeze(
        "fitting",
        {
            "roster": roster["artifact_sha256"],
            "parent": parent,
            "outcomes": outcomes,
            "representatives": best,
        },
    )
    rows["parent"] = parent
    eligible = {k for k, r in outcomes.items() if r["eligible"]}
    fixed = set(best.values()) | {"parent"}
    folds = {}
    for j, name in enumerate(("a", "b")):
        select, confirm = (
            ids[1 - parity + 2 * j :: 4],
            ids[1 - parity + 2 * (1 - j) :: 4],
        )
        evaluated = {
            k: rows[k]
            | {
                "selection": panel(
                    rows[k]["model"], [data[e] for e in select], target, problem.scale
                )[0]
            }
            for k in sorted(eligible | fixed)
        }
        menus = {
            f: previous.choose(
                evaluated, {k for k in eligible if k.startswith(f + "/")}
            )
            for f in families
        }
        menus["all"] = previous.choose(evaluated, eligible)
        folds[name] = {
            "events": {"selection": select, "confirmation": confirm},
            "menus": menus,
            "fixed_comparisons": {k: evaluated[k]["selection"] for k in sorted(fixed)},
        }
    choice = freeze("choice", {"fitting": evidence["artifact_sha256"], "folds": folds})
    confirmations = {}
    for name, fold in folds.items():
        events = [data[k] for k in fold["events"]["confirmation"]]
        chosen = {m["selected"] for m in fold["menus"].values()} | {"parent"}
        cases = {
            k: rows[k]
            | {"selection": panel(rows[k]["model"], events, target, problem.scale)[0]}
            for k in sorted(chosen | fixed)
        }
        checks = {
            k: previous.choose(cases, {k})["diagnostics"][k] for k in sorted(chosen)
        }
        confirmations[name] = {
            "panels": {k: r["selection"] for k, r in cases.items()},
            "chosen_diagnostics": checks,
        }
    arms = {}
    for family in families:
        arm = [o for k, o in outcomes.items() if k.startswith(family + "/")]
        arms[family] = {
            "attempts": len(arm),
            "verified": sum("fitting" in o for o in arm),
            "eligible": sum(o["eligible"] for o in arm),
            "statuses": dict(Counter(o["status"] for o in arm)),
        }
    return freeze(
        "summary",
        {
            "plan": plan["artifact_sha256"],
            "roster": roster["artifact_sha256"],
            "fitting": evidence["artifact_sha256"],
            "choice": choice["artifact_sha256"],
            "arms": arms,
            "requests": len(outcomes),
            "confirmation": confirmations,
            "selected": {
                n: {k: m["selected"] for k, m in f["menus"].items()}
                for n, f in folds.items()
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "history", "source", "reference"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    with _lock(args.root):
        summary = experiment(**vars(args))
    print(
        json.dumps(
            {
                k: summary[k]
                for k in ("arms", "requests", "selected", "artifact_sha256")
            },
            indent=2,
        )
    )
