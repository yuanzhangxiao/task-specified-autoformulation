"""Keep the same single-memory equations and fit quiet and turning events together."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import quiet_memory_fit as solver
from scripts import run_memory_shape_shortlist as baseline

trial, prior = baseline.trial, baseline.prior
require = baseline._check


def _code(*modules):
    paths = [Path(m.__file__) for m in modules]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def _lineage(public, source, previous, upstream):
    """Verify the comparison uses the same upstream policies and public data."""
    original = sealed_read(upstream / "plan.json")
    trial.prior_replay._verify_inputs(public, original)
    turn = sealed_read(previous / "plan.json")
    old = sealed_read(source / "plan.json")
    require(
        turn["protocol"] == "turn-constrained-memory-1"
        and old["protocol"] == "memory-shape-shortlist-1"
        and turn["upstream_plan"] == original["artifact_sha256"]
        and old["upstream_plan"] == turn["artifact_sha256"]
        and turn["code"]
        == _code(
            trial,
            trial.prior_replay,
            trial.capacity,
            trial.profile,
            trial.constraints,
            trial.concentration_profile,
        )
        and old["code"] == _code(baseline, baseline.shortlist),
        "Different upstream fitting plan or code",
    )
    return turn, old


def _fit_family(parent, f, turns, quiet, rates, cells, certified):
    """Return one audited endpoint per rate pair, with explicit solver disposition."""
    fit = trial.profile
    model = parent["model"]
    matrix, original, events, driver, scale = fit._problem(model, f, turns)
    fa, fd = fit._rate_grid(model, events, matrix, original, trial.RATE_POINTS)
    require(
        [(a, d) for a in fa for d in fd]
        == [(v["feedback"], v["decay"]) for v in rates],
        "Rate grid changed",
    )
    previous = {(r["feedback"], r["decay"]): r for r in cells}
    result = []
    target = model["target"]
    quiet_ids = {item["event"] for item in quiet}
    quiet_rows = [r for r in f if r["id"] in quiet_ids]
    for ref in rates:
        a, d = ref["feedback"], ref["decay"]
        info = {"feedback": a, "decay": d}
        if certified:
            require(
                (a, d) not in previous, "Turn certificate contradicts a verified fit"
            )
            result.append(
                info | {"operation": "family_exclusion", "status": "turns_impossible"}
            )
            continue
        old = previous.get((a, d))
        candidate = None
        if old is not None:
            data = {
                r["id"]: trial._forecast(old["model"], r, target) for r in quiet_rows
            }
            audit = solver.audit_quiet(quiet, data)
            if audit["passed"] and old["turns_reproduced"]:
                candidate = {
                    "model": old["model"],
                    "train_nmse": old["train_nmse"],
                    "quiet_audit": audit,
                }
                if ref["constrained"]["status"] in {
                    "conditional_optimum",
                    "unconstrained_optimum_feasible",
                }:
                    result.append(
                        info
                        | candidate
                        | {
                            "operation": "reuse_optimum",
                            "status": "verified_previous_optimum",
                        }
                    )
                    continue
        cell = solver.fit_quiet_cell(
            model, events, turns, driver, matrix, original, scale, a, d, quiet
        )
        status = cell["status"]
        recovery = {
            k: cell[k]
            for k in ("primary_status", "primary_reason", "fallback_status")
            if k in cell
        }
        if candidate is not None and (
            "model" not in cell or candidate["train_nmse"] < cell["train_nmse"]
        ):
            cell = candidate | {"status": "retained_feasible_vector"}
        result.append(
            info | cell | recovery | {"operation": "fit", "solver_status": status}
        )
    return result


def _controls(source, previous, upstream, turn, old):
    evidence = sealed_read(previous / "evidence.json")
    parents = sealed_read(previous / "choice.json")
    menu = sealed_read(source / "shortlists.json")
    choice = sealed_read(source / "choice.json")
    audit = sealed_read(source / "grid-audit.json")
    roster = sealed_read(upstream / "roster.json")
    require(
        evidence["plan"] == turn["artifact_sha256"]
        and parents["evidence"] == evidence["artifact_sha256"]
        and evidence["source_receipts"]["roster"] == roster["artifact_sha256"]
        and menu["plan"] == old["artifact_sha256"]
        and menu["sources"]
        == {
            "choice": parents["artifact_sha256"],
            "evidence": evidence["artifact_sha256"],
        }
        and choice["shortlists"] == menu["artifact_sha256"]
        and audit["choice"] == choice["artifact_sha256"],
        "Mismatched source receipts",
    )
    return evidence, parents, menu, audit, roster["roster"]["starts"]


def _prior_cells(source, previous, old_plan, menu, parents, family):
    ref = parents["fits"][family]
    old = sealed_read(previous / ref["receipt"])
    require(old["artifact_sha256"] == ref["digest"], "Different turn-only fit")
    sig = baseline.digest([old_plan["artifact_sha256"], ref["digest"], family])
    saved = sealed_read(source / "profiles" / f"{sig}.json")
    require(
        saved["upstream"] == sig
        and saved["artifact_sha256"] == menu["coefficients"][family],
        "Different saved turn-only coefficients",
    )
    return old["result"]["profiles"], saved["result"]["constrained"]


def experiment(
    root: Path,
    public: Path,
    source: Path,
    previous: Path,
    upstream: Path,
    *,
    replay: bool = False,
) -> dict:
    """Fit on F, use the protected selector on S, then audit and describe C."""

    def seal(file, value):
        if replay and not (root / file).exists():
            raise ValueError(f"Replay requires {file}")
        return sealed_write(root / file, value)

    turn_plan, old_plan = _lineage(public, source, previous, upstream)
    plan = seal(
        "plan.json",
        {
            "protocol": "quiet-turn-memory-1",
            "source": old_plan["artifact_sha256"],
            "code": _code(solver)
            | {
                Path(__file__).name: hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest()
            },
            "fit": "same rates and shared coefficients, protect quiet events on F",
            "reuse": "exclude impossible drivers and reuse feasible unpadded optima",
            "select": "retain eligible controls and score fitting survivors on S",
            "audit": "score other S forecasts and display C only after sealing choice",
        },
    )
    spec = read_seal(public / "specification.json")
    units, unsupported = prior.contract(
        spec, (public / "proposer_prompt.txt").read_text()
    )
    info = {
        "plan": plan["artifact_sha256"],
        "task": spec.get("benchmark_id", public.name),
    }
    if unsupported:
        return seal(
            "summary.json", info | {"status": "unsupported", "reason": unsupported}
        )
    data = prior.fixed.pilot.load_rows(public, "train")
    if len(data) != 16:
        return seal(
            "summary.json",
            info
            | {"status": "unsupported", "reason": "requires_sixteen_training_events"},
        )
    ids = trial._panels(data)
    f = [data[k] for k in ids["fitting"]]
    target = spec["targets"][0]
    scale = float(np.std(np.concatenate([r["targets"][target] for r in f])))
    if not np.isfinite(scale) or scale <= 0:
        return seal(
            "summary.json",
            info
            | {"status": "unsupported", "reason": "requires_positive_fitting_variance"},
        )
    evidence, parents, menu, old_audit, starts = _controls(
        source, previous, upstream, turn_plan, old_plan
    )
    turns = trial.constraints.turn_constraints(f, target, evidence["trigger"])
    capacity = trial.capacity.one_lag_turn_capacity(
        f,
        target,
        supplied_names=spec["external_inputs"],
        interpolation="continuous_piecewise_linear",
        exact_observations=True,
        min_uniform_error=0.5
        * scale
        * prior.fixed.shapes.SHAPE_POLICY["absolute_floor_training_sd"],
    )
    require(
        turns == evidence["bounds"] and capacity == evidence["capacity"],
        "Different fitting witnesses",
    )
    retained = {
        k: r for k, r in parents["candidates"].items() if r["method"] == "archived"
    }
    parent_by_start = {
        r["start"]: r for r in retained.values() if r["kind"] == "retain"
    }
    minima = sorted(k for k, v in starts.items() if "minimum" in v["roles"])
    quiet = {
        k: solver.quiet_constraints(f, target, row["fitting"], scale)
        for k, row in parent_by_start.items()
    }
    control = old_audit["decisions"]["constrained"]["full"]
    stored_ids = set(control["strict"] + control["improvements"])
    matched = old_audit["decisions"]["constrained"]["single"]["diagnostic"]
    if matched:
        stored_ids.add(matched)
    rows, old_rows, families, joint_map = {}, {}, {}, {}
    counts, exclusions, recoveries = Counter(), Counter(), Counter()
    for family in sorted(parents["fits"]):
        parent = retained[family]
        start, driver = parent["start"], parent["drivers"][0]
        rates, cells = _prior_cells(source, previous, old_plan, menu, parents, family)
        fields = {
            key: parent[key] for key in ("start", "drivers", "cost", "kind", "carrier")
        }
        for c in cells:
            if c["id"] in stored_ids:
                old_rows[c["id"]] = fields | c | {"source": family}
        sig = baseline.digest([plan["artifact_sha256"], menu["coefficients"][family]])
        path = root / "fits" / f"{sig}.json"
        if replay and not path.exists():
            raise ValueError(f"Missing fit receipt for {family}")
        certified = capacity["drivers"][driver]["strict_turns_impossible"]

        def fit_family(m=parent, q=quiet[start], rr=rates, cc=cells, proof=certified):
            return _fit_family(m, f, turns, q, rr, cc, proof)

        fits = prior.fixed.pilot.checkpoint(path.parent, sig, sig, fit_family)
        statuses, operations, reasons, solves = (
            Counter(),
            Counter(),
            Counter(),
            Counter(),
        )
        require(len(fits) == len(rates), "Incomplete joint fit ledger")
        for i, cell in enumerate(fits):
            key = f"{family}|joint|{i:03d}"
            statuses[cell["status"]] += 1
            operations[cell["operation"]] += 1
            if "solver_status" in cell:
                solves[cell["solver_status"]] += 1
            if "fallback_status" in cell:
                recoveries[cell["fallback_status"]] += 1
            if "model" not in cell:
                continue
            model = cell["model"]
            panel = prior.assess(model, f, target, scale)
            require(
                panel.get("mean_nmse") is not None
                and np.isclose(
                    panel["mean_nmse"], cell["train_nmse"], rtol=1e-12, atol=0
                ),
                "Fitting loss replay differs",
            )
            forecasts = {r["id"]: trial._forecast(model, r, target) for r in f}
            turn_audit = trial.constraints.audit_turns(turns, forecasts)
            quiet_audit = solver.audit_quiet(quiet[start], forecasts)
            require(
                turn_audit["passed"]
                and quiet_audit["passed"]
                and quiet_audit == cell["quiet_audit"],
                "Fitted vector violates original-equation replay",
            )
            row = fields | {
                "source": family,
                "feedback": cell["feedback"],
                "decay": cell["decay"],
                "model": model,
                "fitting": panel,
                "turns_reproduced": True,
                "quiet_audit": quiet_audit,
            }
            reason = baseline._fitting_exclusion(
                row, parent_by_start[start]["fitting"], start in minima
            )
            reasons[reason] += 1
            rows[key] = row | {"fitting_disposition": reason}
            joint_map[family, cell["feedback"], cell["decay"]] = key
        families[family] = {
            "start": start,
            "driver": driver,
            "rate_pairs": len(rates),
            "operations": dict(operations),
            "statuses": dict(statuses),
            "solver_statuses": dict(solves),
            "screen": dict(reasons),
            "receipt": str(path.relative_to(root)),
            "digest": sealed_read(path)["artifact_sha256"],
        }
        counts.update(operations)
        exclusions.update(reasons)
    if matched:
        require(matched in old_rows, "Earlier diagnostic is missing")
    survivors = sorted(
        k for k, r in rows.items() if r["fitting_disposition"] == "evaluate_selection"
    )
    screen = seal(
        "fitting-screen.json",
        {
            "plan": info["plan"],
            "source_menu": menu["artifact_sha256"],
            "families": families,
            "quiet": quiet,
            "survivors": survivors,
            "dispositions": dict(exclusions),
        },
    )
    s = [data[k] for k in ids["selection"]]

    def evaluate(table, keys):
        for k in keys:
            table[k]["selection"] = prior.assess(table[k]["model"], s, target, scale)

    evaluate(old_rows, sorted(old_rows))
    incumbents = retained | {
        k: r
        for k, r in old_rows.items()
        if k in set(control["strict"] + control["improvements"])
    }
    require(
        baseline._qualified(baseline._decision([], {}, incumbents, minima, len(s)))
        == baseline._qualified(control),
        "Earlier turn-only selection differs",
    )
    evaluate(rows, survivors)
    joint = baseline._decision(survivors, rows, incumbents, minima, len(s))
    closest = joint["diagnostic"]
    display = {}
    if joint["selected"]:
        display["Selected"] = joint["selected"]
    if control["selected"]:
        display["Previous selection"] = control["selected"]
    if matched:
        old = old_rows[matched]
        display["Scalar parent"] = next(
            k
            for k, r in retained.items()
            if r["kind"] == "retain" and r["start"] == old["start"]
        )
        display["Earlier turn-only fit"] = matched
        same = joint_map.get((old["source"], old["feedback"], old["decay"]))
        if same:
            display["Quiet + turn at matched rates"] = same
    if closest:
        display["Closest joint fit on selection"] = closest
    comparison = {
        "turn_only": baseline._qualified(control),
        "joint": baseline._qualified(joint),
    }
    choice = seal(
        "choice.json",
        {
            "screen": screen["artifact_sha256"],
            "comparison": comparison,
            "display": display,
        },
    )
    remaining = sorted(set(rows) - set(survivors))
    evaluate(rows, remaining)
    full = baseline._decision(sorted(rows), rows, incumbents, minima, len(s))
    require(
        baseline._qualified(full) == baseline._qualified(joint),
        "Fitting screen changed the exhaustive decision",
    )
    selected_pool = retained | old_rows | rows
    c = [data[k] for k in ids["confirmation"]]
    scored = {
        k: selected_pool[k]
        | {"confirmation": prior.assess(selected_pool[k]["model"], c, target, scale)}
        for k in sorted(set(display.values()))
    }
    selection_failures = {
        k: [
            [e, feat]
            for e, result in rows[k]["selection"]["events"].items()
            for feat, v in result.get("features", {}).items()
            if v is False
        ]
        for k in survivors
    }
    summary = seal(
        "summary.json",
        info
        | {
            "status": "complete",
            "choice": choice["artifact_sha256"],
            "target": target,
            "unit": units[target],
            "scale": scale,
            "events": ids,
            "starts": starts,
            "comparison": comparison,
            "display": display,
            "rows": scored,
            "families": families,
            "quiet": quiet,
            "bounds": turns,
            "failures": selection_failures,
            "exclusions": dict(exclusions),
            "work": {
                "rate_pairs": sum(counts.values()),
                "skipped_by_proof": counts["family_exclusion"],
                "reused_optima": counts["reuse_optimum"],
                "joint_fit_calls": counts["fit"],
                "numerical_fallbacks": dict(recoveries),
                "verified_endpoints": len(rows),
                "advanced": len(survivors),
                "new_selection_forecasts": len(survivors) * len(s),
                "audit_only_selection_forecasts": len(remaining) * len(s),
                "control_rescore_forecasts": len(old_rows) * len(s),
                "confirmation_forecasts": len(scored) * len(c),
                "agrees_with_exhaustive": True,
            },
        },
    )
    if replay:
        sealed_write(
            root / "replay.json",
            {
                "summary": summary["artifact_sha256"],
                "optimizer_calls": 0,
                "status": "verified",
            },
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("public", "source", "previous", "upstream", "root"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    with _lock(args.root):
        result = experiment(
            args.root,
            args.public,
            args.source,
            args.previous,
            args.upstream,
            replay=args.replay,
        )
        if args.report:
            from scripts.report_quiet_turn_memory import render

            render(args.root, args.public, result)
    print(
        json.dumps(
            {k: result.get(k) for k in ("status", "task", "work", "comparison")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
