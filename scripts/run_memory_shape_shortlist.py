"""Test fitting-shape shortlists against all verified single-lag rate profiles."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import memory_shape_shortlist as shortlist
from scripts import run_turn_constrained_memory as trial

prior = trial.prior
digest = prior.fixed.content_hash
POLICIES = ("single", "loss_only", "shape", "full", "safe")


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _predictive_id(model: dict) -> str:
    fields = (
        "target",
        "kind",
        "names",
        "terms",
        "drivers",
        "input_centers",
        "gain",
        "decay",
        "latent_initial",
    )
    return digest({k: model[k] for k in fields})


def _recover(source_id, model, fitting, bounds, trigger, archive):
    """Repeat the original numerical cells, checking every status and fitted loss."""
    p = trial.profile
    matrix, original, events, driver, scale = p._problem(model, fitting, bounds)
    a_grid, decay_grid = p._rate_grid(
        model, events, matrix, original, archive["policy"]["rate_points"]
    )
    grid = [(a, d) for a in a_grid for d in decay_grid]
    _check(
        grid == [(r["feedback"], r["decay"]) for r in archive["profiles"]],
        "Upstream rate grid differs",
    )
    rows = {arm: [] for arm in trial.ARMS}
    for index, ((a, decay), old) in enumerate(
        zip(grid, archive["profiles"], strict=True)
    ):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                cells = p._fit_cell(
                    model, events, bounds, driver, matrix, original, scale, a, decay
                )
        except p.NUMERIC_ERRORS as exc:
            cells = [{"status": "unresolved", "reason": str(exc)}] * 2
        for arm, cell in zip(trial.ARMS, cells, strict=True):
            ref = old[arm]
            _check(
                cell["status"] == ref["status"]
                and cell.get("train_nmse") == ref.get("train_nmse"),
                "A repeat of a rate cell differs from its archived outcome",
            )
            if "model" not in cell:
                continue
            fitted = cell["model"]
            winner = archive["winners"][arm]
            is_single = (a, decay) == (winner["feedback"], winner["decay"])
            if is_single:
                _check(
                    fitted == winner["model"], "Previous single-profile model differs"
                )
            key = (
                f"{source_id}|{arm}" if is_single else f"{source_id}|{arm}|{index:03d}"
            )
            panel = prior.assess(fitted, fitting, fitted["target"], scale)
            holds = prior.held_forecast(fitted, fitting, fitted["target"], trigger)
            rows[arm].append(
                {
                    "id": key,
                    "model": fitted,
                    "model_sha256": _predictive_id(fitted),
                    "feedback": a,
                    "decay": decay,
                    "train_nmse": cell["train_nmse"],
                    "fitting": panel,
                    "turns_reproduced": all(h["reproduces_both"] for h in holds),
                }
            )
    return rows


def _fitting_exclusion(cell, parent_panel, eligible):
    """Check fitting conditions required for either type of promotion."""
    if not eligible:
        return "original_comparison_only"
    if not cell["turns_reproduced"]:
        return "misses_fitting_turn"
    scores = cell["fitting"]["events"]
    if any("error" in e for e in scores.values()):
        return "failed_fitting_forecast"
    mean = sum(Fraction.from_float(float(e["nmse"])) for e in scores.values()) / len(
        scores
    )
    if mean > Fraction.from_float(prior.fixed.NMSE_LIMIT):
        return "exceeds_fitting_nmse"
    for event, score in scores.items():
        kept = parent_panel["events"][event]["features"]
        if any(
            value is False and kept[f] is True for f, value in score["features"].items()
        ):
            return "loses_protected_fitting_shape"
    return "evaluate_selection"


def _decision(ids, candidates, archived, minima, selection_size):
    pool = archived | {k: candidates[k] for k in ids}
    result = prior.selection_policy.select_forecasts(pool, minima)
    # Rank illustrations separately from the promotion decision.
    eligible = [
        k
        for k in ids
        if candidates[k]["start"] in minima
        and all("mean_nmse" in candidates[k][p] for p in ("fitting", "selection"))
    ]

    def rank(k):
        r = result["diagnostics"][k]
        failures = r["failed_features"]
        s_events = candidates[k]["selection"]["events"]
        return (
            not r["turns_reproduced"],
            sum(e in s_events for e, _ in failures),
            len(r["lost"]),
            len(failures),
            sum(r["mean_nmse"].values()),
            k,
        )

    return {
        "reason": result["reason"],
        "selected": result["selected"],
        "strict": result["strict"],
        "improvements": result["eligible_improvements"],
        "profile_ids": sorted(ids),
        "diagnostic": min(eligible, key=rank, default=None),
        "selection_events": len(ids) * selection_size,
    }


def _qualified(decision):
    return {k: decision[k] for k in ("selected", "reason", "strict", "improvements")}


def experiment(
    root: Path, public: Path, source: Path, upstream: Path, *, replay: bool = False
) -> dict:
    """Seal F-only nominations, select on S, then audit the full grid and score C."""

    def seal(file, data):
        if replay and not (root / file).is_file():
            raise ValueError(f"Replay requires the sealed {file}")
        return sealed_write(root / file, data)

    memory_plan = sealed_read(upstream / "plan.json")
    trial.prior_replay._verify_inputs(public, memory_plan)
    baseline = sealed_read(source / "plan.json")
    _check(
        baseline.get("protocol") == "turn-constrained-memory-1"
        and baseline["upstream_plan"] == memory_plan["artifact_sha256"],
        "Wrong upstream profile plan",
    )
    dependencies = [
        trial,
        trial.prior_replay,
        trial.capacity,
        trial.profile,
        trial.constraints,
        trial.concentration_profile,
    ]
    files = [Path(module.__file__) for module in dependencies]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    _check(
        hashes == baseline["code"],
        "Code differs from original constrained fitting protocol",
    )
    files = [Path(__file__), Path(shortlist.__file__)]
    plan = seal(
        "plan.json",
        {
            "protocol": "memory-shape-shortlist-1",
            "upstream_plan": baseline["artifact_sha256"],
            "code": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "nomination": shortlist.PROTOCOL,
            "cap": shortlist.MAX_PROFILES,
            "controls": list(POLICIES),
            "single": "reproduce the original lowest-F loss model per arm/driver/start",
            "breadth_control": "use equal counts per family for loss-only and shape",
            "full": "audit every distinct verified endpoint, including control parents",
            "safe": "exclude control-only, turn, fitting loss or protection failures",
            "selection": "reuse original F/S gate and stable IDs for prior winners",
            "confirmation": "score archived fits and nominees after decision seal",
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
    target = spec["targets"][0]
    fitting = [data[k] for k in ids["fitting"]]
    scale = float(np.std(np.concatenate([r["targets"][target] for r in fitting])))
    if not np.isfinite(scale) or scale <= 0:
        return seal(
            "summary.json",
            info
            | {"status": "unsupported", "reason": "requires_positive_fitting_variance"},
        )
    evidence = sealed_read(source / "evidence.json")
    original = sealed_read(source / "choice.json")
    roster = sealed_read(upstream / "roster.json")
    _check(
        evidence["plan"] == baseline["artifact_sha256"]
        and original["evidence"] == evidence["artifact_sha256"]
        and roster["artifact_sha256"] == evidence["source_receipts"]["roster"],
        "Mismatched forecast evidence",
    )
    starts = roster["roster"]["starts"]
    minima = {k for k, r in starts.items() if "minimum" in r["roles"]}
    old = {k: v for k, v in original["candidates"].items() if v["method"] == "archived"}
    parents = {v["start"]: v["fitting"] for v in old.values() if v["kind"] == "retain"}
    trigger = evidence["trigger"]
    bounds = trial.constraints.turn_constraints(fitting, target, trigger)
    _check(bounds == evidence["bounds"], "Recorded fitting constraints differ")
    policies = {arm: {pol: [] for pol in POLICIES} for arm in trial.ARMS}
    profile_rows, families, receipts = {}, {}, {}
    dispositions = {arm: Counter() for arm in trial.ARMS}
    for family, ref in sorted(original["fits"].items()):
        record = sealed_read(source / ref["receipt"])
        _check(record["artifact_sha256"] == ref["digest"], "Wrong profile receipt")
        sig = digest([plan["artifact_sha256"], record["artifact_sha256"], family])
        relative = Path("profiles") / f"{sig}.json"
        if replay and not (root / relative).exists():
            raise ValueError(
                f"Replay requires the saved profile coefficients for {family}"
            )
        ancestor = old[family]

        def recover(row=ancestor, key=family, archive=record):
            return _recover(
                key, row["model"], fitting, bounds, trigger, archive["result"]
            )

        ledger = prior.fixed.pilot.checkpoint(root / "profiles", sig, sig, recover)
        receipts[family] = sealed_read(root / relative)["artifact_sha256"]
        start = ancestor["start"]
        submitted = {}
        for arm, cells in ledger.items():
            short = shortlist.shortlist_profiles(cells, parents[start])
            expected = original["candidates"][f"{family}|{arm}"]
            want = [f"{family}|{arm}"] if "model" in expected else []
            _check(
                short["single"] == want,
                "Shortlist did not preserve its previous single choice",
            )
            short["full"] = list(short["aliases"])
            short["safe"] = []
            for c in cells:
                k = c["id"]
                if k not in short["aliases"]:
                    continue
                reason = _fitting_exclusion(c, parents[start], start in minima)
                dispositions[arm][reason] += 1
                if reason == "evaluate_selection":
                    short["safe"].append(k)
                profile_rows[k] = {
                    key: ancestor[key]
                    for key in ("start", "cost", "kind", "drivers", "carrier")
                } | {
                    "model": c["model"],
                    "source": family,
                    "method": arm,
                    "fitting": c["fitting"],
                    "turns_reproduced": c["turns_reproduced"],
                    "feedback": c["feedback"],
                    "decay": c["decay"],
                }
            for pol in POLICIES:
                policies[arm][pol].extend(short[pol])
            submitted[arm] = short
        families[family] = {
            "start": start,
            "driver": ancestor["drivers"][0],
            "arms": submitted,
        }
    menu = seal(
        "shortlists.json",
        {
            "plan": plan["artifact_sha256"],
            "coefficients": receipts,
            "families": families,
            "sources": {
                "choice": original["artifact_sha256"],
                "evidence": evidence["artifact_sha256"],
            },
        },
    )
    selection = [data[k] for k in ids["selection"]]
    bounded = {
        k
        for arm in policies.values()
        for p in ("single", "loss_only", "shape")
        for k in arm[p]
    }

    def score_profiles(keys):
        for k in sorted(keys):
            row = profile_rows[k]
            row["selection"] = prior.assess(row["model"], selection, target, scale)

    score_profiles(bounded)
    results = {
        arm: {
            p: _decision(groups[p], profile_rows, old, sorted(minima), len(selection))
            for p in ("single", "loss_only", "shape")
        }
        for arm, groups in policies.items()
    }
    for arm in trial.ARMS:
        old_dec = original["decisions"][arm]
        _check(
            all(
                results[arm]["single"][k] == old_dec[n]
                for k, n in (
                    ("reason", "reason"),
                    ("selected", "selected"),
                    ("strict", "strict"),
                    ("improvements", "eligible_improvements"),
                )
            ),
            "Prior single-profile decision differs",
        )
    locked = seal(
        "choice.json",
        {"shortlists": menu["artifact_sha256"], "bounded_decisions": results},
    )
    score_profiles(set(profile_rows) - bounded)
    audits = {}
    for arm, groups in policies.items():
        for p in ("full", "safe"):
            results[arm][p] = _decision(
                groups[p], profile_rows, old, sorted(minima), len(selection)
            )
        full = _qualified(results[arm]["full"])
        safe = _qualified(results[arm]["safe"]) == full
        _check(
            safe,
            "Fitting-only exclusions changed the exhaustive qualification decision",
        )
        admitted = set(full["strict"] + full["improvements"])
        shape = results[arm]["shape"]
        audits[arm] = {
            "full_fits": len(groups["full"]),
            "safe_fits": len(groups["safe"]),
            "safe_matches_full": safe,
            "shape_matches_full": _qualified(shape) == full,
            "loss_matches_full": _qualified(results[arm]["loss_only"]) == full,
            "missed_by_shape": sorted(
                admitted - set(shape["strict"] + shape["improvements"])
            ),
            "screen_dispositions": dict(dispositions[arm]),
        }
    audit = seal(
        "grid-audit.json",
        {"choice": locked["artifact_sha256"], "audit": audits, "decisions": results},
    )
    conf = [data[k] for k in ids["confirmation"]]
    scored = {}
    for k, row in (old | {k: profile_rows[k] for k in sorted(bounded)}).items():
        scored[k] = row | {
            "confirmation": trial._scores(
                row.get("model"), row.get("error", "failed fit"), conf, target, scale
            )
        }
    result = seal(
        "summary.json",
        info
        | {
            "status": "complete",
            "target": target,
            "unit": units[target],
            "events": ids,
            "starts": starts,
            "families": families,
            "audit": audits,
            "policies": results,
            "rows": scored,
            "grid_audit": audit["artifact_sha256"],
            "work": {
                "parent_driver_families": len(families),
                "refitted_rate_pairs": sum(
                    len(sealed_read(source / r["receipt"])["result"]["profiles"])
                    for r in original["fits"].values()
                ),
                "distinct_profile_endpoints": len(profile_rows),
                "bounded_union": len(bounded),
                "audit_extra_selection_events": (len(profile_rows) - len(bounded))
                * len(selection),
            },
        },
    )
    if replay:
        sealed_write(
            root / "replay.json",
            {
                "summary": result["artifact_sha256"],
                "status": "verified",
                "optimizer_calls": 0,
            },
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("public", "source", "upstream", "root"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    with _lock(args.root):
        result = experiment(
            args.root, args.public, args.source, args.upstream, replay=args.replay
        )
        if args.report:
            from scripts.report_memory_shape_shortlist import render

            render(args.root, args.public, result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "task": result["task"],
                "audit": result.get("audit"),
                "work": result.get("work"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
