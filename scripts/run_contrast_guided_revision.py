"""Allocate a fixed fitting budget to independently acting intervention corrections."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import contrast_revision_plan as planner
from autoformalism.research import independent_input_corrections as solver
from autoformalism.research.isolated_input_nomination import active_on_intervals
from scripts import run_scalar_intervention_correction as prior

paths, check = prior.paths, prior.check
BUDGET = prior.previous.BUDGET


def allocate(policy: dict, archived_decays: list[float], budget: int) -> list[float]:
    """Give every possible family the same distinct, spread-out archived decays."""
    n = len(policy["families"]) + int(policy["followup"] is not None)
    decays = np.asarray(archived_decays, dtype=float)
    if (
        not len(decays)
        or not np.isfinite(decays).all()
        or (np.any(decays <= 0) or np.any(np.diff(decays) <= 0) or budget < n)
    ):
        raise ValueError("Invalid decay roster or budget")
    if not n:
        return []
    n = min(len(decays), budget // n)
    idx = np.rint(np.linspace(0, len(decays) - 1, n)).astype(int)
    return decays[idx].tolist()


def next_action(outcomes: dict, followup: dict | None) -> str:
    """Stop on fitting admission, otherwise try the predeclared independent union."""
    if any(row["eligible"] for row in outcomes.values()):
        return "stop_with_fitting_admission"
    return "fit_union" if followup else "stop_exhausted"


def measure(model: dict, events: list, target: str, scale: float) -> tuple:
    """Replay a saved forecast and assess the original training features."""
    if "corrections" not in model:
        return prior.panel(model, events, target, scale)
    curves, scores = {}, {}
    for e in events:
        args = paths.prior.fixed.pilot.inputs(e, target)
        y = solver.forecast(model, **args)
        s = paths.prior.fixed.shapes.measure_shape(
            e["time"], e["targets"][target], y, scale
        )
        curves[e["id"]] = y
        scores[e["id"]] = {k: s[k] for k in ("nmse", "features")}
    return {
        "events": scores,
        "mean_nmse": fmean(s["nmse"] for s in scores.values()),
    }, curves


def event_effects(data, terms, baseline, predicted):
    """Verify scalar invariance where every term is silent on interpolated inputs."""
    changes = {}
    for e in data:
        key = e["id"]
        active = []
        for term in terms:
            names = term["inputs"]
            x = np.column_stack([e["supplied"][k] for k in names])
            if active_on_intervals(x, list(range(len(names))), term["centers"]):
                active.append(names)
        delta = float(max(abs(predicted[key] - baseline[key])))
        if not active:
            check(delta <= 1e-9, "Protected scalar forecast changed")
        changes[key] = {"active": active, "max_change": delta}
    return changes


def assess(result, problem, data, terms, protections, parent, baseline):
    """Apply all original numerical and shape protections to a candidate."""
    info = {"status": result["status"], "eligible": False}
    if "model" not in result:
        info["reason"] = result.get("reason", result["status"])
        conflict = result.get("conflict")
        if conflict:
            info["conflict"] = conflict["status"]
        return info, None
    model = result["model"]
    measured, curves = measure(model, data, problem.model["target"], problem.scale)
    audit = prior.old.protected._audit(
        problem,
        curves,
        protections["endpoints"],
        protections["ranges"],
        protections["contrast_bounds"],
    )
    check(
        prior.old.protected._passed(audit)
        and model["terms"] == parent["model"]["terms"]
        and np.isclose(
            result["train_nmse"], measured["mean_nmse"], atol=1e-14, rtol=1e-11
        ),
        "Scalar coefficients, fitting loss or protections differ on replay",
    )
    row = {
        "model": model,
        "start": "incumbent",
        "kind": "lag",
        "cost": 2 * len(terms) + 1,
        "turns_reproduced": True,
        "fitting": measured,
    }
    reason = paths.previous.base._fitting_exclusion(row, parent["fitting"], True)
    losses = [
        [e, f]
        for e, s in measured["events"].items()
        for f, v in s["features"].items()
        if v is False and parent["fitting"]["events"][e]["features"][f] is True
    ]
    return info | {
        "eligible": reason == "evaluate_selection",
        "reason": reason,
        "fitting": measured,
        "lost": losses,
        "event_effects": event_effects(data, terms, baseline, curves),
    }, row


def assess_separate(rows, keys, data, target, scale, families):
    """Score separate training events and retain their physical-unit forecasts."""
    baseline = prior.panel(rows["parent"]["model"], data, target, scale)[1]
    panels, curves = {}, {}
    for key in sorted(keys):
        model = rows[key]["model"]
        result, y = measure(model, data, target, scale)
        panels[key] = result
        if key != "parent":
            termset = families[key.split("/")[0]]["terms"]
            event_effects(data, termset, baseline, y)
        curves[key] = {e: c.tolist() for e, c in y.items()}
    return panels, curves


def run(root: Path, public: Path, source: Path, reference: Path, *, replay=False):
    """Seal support decisions and fits before using separate training interventions."""

    def freeze(name, body):
        path = root / (name + ".json")
        if replay and not path.is_file():
            raise ValueError(f"Missing replay artifact {path}")
        return sealed_write(path, body)

    old_plan = sealed_read(reference / "plan.json")
    old_roster = sealed_read(reference / "roster.json")
    old_fits = sealed_read(reference / "fitting.json")
    group = sealed_read(source / old_plan["group"] / "fitting.json")
    check(
        old_plan["protocol"] == "frozen-scalar-input-correction-1"
        and old_plan["source"] == group["artifact_sha256"]
        and old_plan["train_sha256"] == prior.old.prior._hash(public / "train.json")
        and old_fits["roster"] == old_roster["artifact_sha256"]
        and old_roster["plan"] == old_plan["artifact_sha256"]
        and "mixed" in old_roster["families"],
        "Training/previous fitting lineage differs",
    )
    plan = freeze(
        "plan",
        {
            "protocol": "contrast-guided-independent-corrections-1",
            "train_sha256": old_plan["train_sha256"],
            "prior_fitting": old_fits["artifact_sha256"],
            "source": group["artifact_sha256"],
            "budget": BUDGET,
            "code": prior.old.local._code(planner, solver, prior)
            | {Path(__file__).name: prior.old.prior._hash(Path(__file__))},
            "search": "Fit minimal expansions first. If none qualify on F, fit "
            "their union when the extra forcing is independent. Stop otherwise.",
            "evaluation": "Compare each family and the combined menu to the scalar "
            "on the same two training selection and confirmation rotations.",
        },
    )
    data = paths.prior.fixed.pilot.load_rows(public, "train")
    keys = sorted(data)
    parity = {"even": 0, "odd": 1}[old_plan["group"]]
    f = old_roster["events"]
    target, focus = old_roster["target"], old_roster["focus"]
    protected = old_roster["protections"]
    parent = old_fits["parent"]
    check(
        len(keys) == 16 and keys[parity::2] == f == group["group"]["events"],
        "Fitting partition differs",
    )
    events = [data[k] for k in f]
    problem = paths.solver.prepare(
        parent["model"], events, group["group"]["turns"], group["group"]["quiet"]
    )
    ref_panel, baseline = prior.panel(parent["model"], events, target, problem.scale)
    check(
        problem.scale == old_roster["scale"] and ref_panel == parent["fitting"],
        "Scalar replay differs",
    )
    initial = old_roster["families"]["mixed"]["term"]
    policy = planner.plan_revisions(
        problem, focus, initial, protected["contrast_bounds"], baseline
    )
    families = dict(policy["families"])
    first = list(families)
    union = policy["followup"]
    if union:
        check(union["id"] not in families and first, "Invalid nested family")
        families[union["id"]] = union
    decays = allocate(policy, old_roster["decays"], BUDGET)
    roster = freeze(
        "roster",
        {
            "plan": plan["artifact_sha256"],
            "focus": focus,
            "events": f,
            "target": target,
            "scale": problem.scale,
            "protections": protected,
            "families": families,
            "decays": decays,
            "policy": policy,
            "prior_fitting_statuses": dict(
                Counter(o["status"] for o in old_fits["outcomes"].values())
            ),
        },
    )

    outcomes, rows, stages = {}, {"parent": parent}, []

    def fit_stage(arms, stage, predecessor):
        tried = []
        for family in arms:
            terms = families[family]["terms"]
            for i, decay in enumerate(decays):
                key = f"{family}/{i:02}"
                identity = paths.digest(
                    [roster["artifact_sha256"], predecessor, key, terms, decay]
                )
                result = prior.old.local._checkpoint(
                    root / "fits" / key,
                    identity,
                    replay,
                    lambda d=decay, ts=terms: solver.fit_cell(
                        problem, d, ts, **protected
                    ),
                )
                info, row = assess(
                    result, problem, events, terms, protected, parent, baseline
                )
                outcomes[key] = info | {"decay": decay, "stage": stage}
                if row is not None:
                    rows[key] = row
                tried.append(key)
        action = next_action(outcomes, union if stage == 1 else None)
        record = freeze(
            f"fit-stage-{stage}",
            {
                "roster": roster["artifact_sha256"],
                "predecessor": predecessor,
                "families": arms,
                "outcomes": {k: outcomes[k] for k in tried},
                "attempts": len(tried),
                "action": action,
            },
        )
        stages.append(
            {
                k: record[k]
                for k in ("families", "attempts", "action", "artifact_sha256")
            }
        )
        return record

    stage1 = fit_stage(first, 1, roster["artifact_sha256"])
    if stage1["action"] == "fit_union":
        fit_stage([union["id"]], 2, stage1["artifact_sha256"])
    best, arms = {}, {}
    for family in families:
        subset = {k: o for k, o in outcomes.items() if k.split("/")[0] == family}
        verified = [k for k in subset if k in rows]
        passing = [k for k in verified if subset[k]["eligible"]]
        for cat, ids in (("verified", verified), ("eligible", passing)):
            if ids:
                best[family + "_" + cat] = min(
                    ids, key=lambda k: (subset[k]["fitting"]["mean_nmse"], k)
                )
        arms[family] = {
            "attempts": len(subset),
            "verified": len(verified),
            "eligible": len(passing),
            "statuses": dict(Counter(o["status"] for o in subset.values())),
            "dispositions": dict(Counter(o["reason"] for o in subset.values())),
        }

    fit = freeze(
        "fitting",
        {
            "roster": roster["artifact_sha256"],
            "stages": stages,
            "outcomes": outcomes,
            "parent": parent,
            "representatives": best,
        },
    )
    eligible = {k for k, o in outcomes.items() if o["eligible"]}
    fixed = set(best.values()) | {"parent"}
    folds, selection_forecasts = {}, {}
    for j, fold in enumerate(("a", "b")):
        s, c = keys[1 - parity + 2 * j :: 4], keys[1 - parity + 2 * (1 - j) :: 4]
        scored, forecasts = assess_separate(
            rows,
            eligible | fixed,
            [data[k] for k in s],
            target,
            problem.scale,
            families,
        )
        evaluated = {k: rows[k] | {"selection": v} for k, v in scored.items()}
        menus = {
            a: prior.previous.choose(
                evaluated, {k for k in eligible if k.split("/")[0] == a}
            )
            for a in arms
        }
        menus["all"] = prior.previous.choose(evaluated, eligible)
        folds[fold] = {
            "events": {"selection": s, "confirmation": c},
            "menus": menus,
            "fixed_comparisons": {k: scored[k] for k in sorted(fixed)},
        }
        selection_forecasts[fold] = {
            k: forecasts[k]
            for k in sorted(
                fixed | {m["selected"] for m in menus.values() if m["selected"]}
            )
        }
    choice = freeze("choice", {"fitting": fit["artifact_sha256"], "folds": folds})
    confirmations, confirmation_forecasts = {}, {}
    for fold, d in folds.items():
        chosen = {"parent"} | {
            m["selected"] for m in d["menus"].values() if m["selected"]
        }
        scored, forecasts = assess_separate(
            rows,
            chosen | fixed,
            [data[k] for k in d["events"]["confirmation"]],
            target,
            problem.scale,
            families,
        )
        evaluated = {k: rows[k] | {"selection": v} for k, v in scored.items()}
        confirmations[fold] = {
            "panels": scored,
            "chosen_diagnostics": {
                k: prior.previous.choose(evaluated, {k})["diagnostics"][k]
                for k in sorted(chosen)
            },
        }
        confirmation_forecasts[fold] = forecasts
    _, fitting_curves = assess_separate(
        rows, fixed, events, target, problem.scale, families
    )
    forecasts = freeze(
        "forecasts",
        {
            "choice": choice["artifact_sha256"],
            "fitting": fitting_curves,
            "selection": selection_forecasts,
            "confirmation": confirmation_forecasts,
        },
    )
    return freeze(
        "summary",
        {
            "plan": plan["artifact_sha256"],
            "roster": roster["artifact_sha256"],
            "fitting": fit["artifact_sha256"],
            "choice": choice["artifact_sha256"],
            "forecasts": forecasts["artifact_sha256"],
            "arms": arms,
            "stages": stages,
            "requests": len(outcomes),
            "confirmation": confirmations,
            "selected": {
                f: {a: m["selected"] for a, m in d["menus"].items()}
                for f, d in folds.items()
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "source", "reference"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    with _lock(args.root):
        result = run(**vars(args))
    print(
        json.dumps(
            {k: result[k] for k in ("requests", "arms", "selected", "artifact_sha256")},
            indent=2,
        )
    )
