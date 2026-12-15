"""Freeze the two new T2 panels and run the existing training-only readout search."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.research import readout_discovery as d
from autoformalism.research import terminal_diagnostic as diagnostic
from autoformalism.research.revision_feasibility import removals
from scripts import discover_readout as original
from scripts import fit_cascade_disposal as study
from scripts import readout_transfer_parents as upstream
from scripts import run_double_peak as f
from scripts.run_revision_search import prepare

ROOT = Path("output/orion-readout-transfer-20261214")
POLICY = Path("docs/PHASE_C_READOUT_TRANSFER.md")
FROZEN = {
    "readout_discovery.py": (
        "6e88fddff6bdef6d869ae7abc7b708a11d1eb407f182edae2b99e8f157d704a1"
    ),
    "readout_direction.py": (
        "f4ecf12d4c66c9dde5be6a8a19251fec62339d9f5684a22c923bdcb225dea39a"
    ),
    "initial_order_witness.py": (
        "86aefba1edcce09f4b13ccb3c8cf75d7facdb6870cc7e1cee78a9cbfdca8a836"
    ),
    "terminal_diagnostic.py": (
        "9cbf7ff3c44f6def7f47101b2940b494bf90145c65eb840678d487630aa16efe"
    ),
    "cascade_disposal.py": (
        "94cf84a8dd6beb592befb2f07b3850598ac771c69b080e77cb5ae3b0a90996df"
    ),
    "discover_readout.py": (
        "db080bbc8a071fd7c6d0ae77f37fcb83835b0580f019a7c98efab681098674a6"
    ),
    "fit_cascade_disposal.py": (
        "34b05a82517979f0154396feedb802ed0319d9ca6ec7013a4b0a685e36e0451a"
    ),
}


def identity() -> dict:
    """Bind the original deterministic code and every input to this experiment."""
    modules = (
        d,
        original.readout_direction,
        original.initial_order_witness,
        diagnostic,
        study.model,
        original,
        study,
        study.checks,
        study.features,
        study.metrics,
        study.peaks,
        study.feasible_readout,
        upstream,
    )
    code = f.identity() | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), POLICY, *(Path(m.__file__) for m in modules))
    }
    if any(code.get(k) != v for k, v in FROZEN.items()):
        raise ValueError("The frozen deterministic readout experiment changed")
    return code


def branch(case: tuple, shot: dict):
    """Use the original parent's limits and the new start's frozen upstream curves."""
    data, _ = f.dp.edit(case, upstream.FAMILY)
    obj = prepare(*data, 100)
    e = obj.engine
    ctx = d.context(e)
    parent = list(f.original._curves(case, case[1]["fit"]["parameters"]).values())
    point = {"parameters": shot["parameters"]}
    e.set_resolution(8)
    outcome = e.replay(point)
    if outcome is None:
        raise ArithmeticError("Upstream replay failed: " + str(point["replay_reasons"]))
    current = outcome[1]["curves"]
    caps = study.budgets(parent, current, e.scales)
    if not np.isfinite(caps).all() or min(caps) < 0:
        raise ArithmeticError("No additional readout budget on one or more events")
    e.set_resolution(16)
    extras = removals(obj)
    if (
        len(e.rows) != 12
        or len(extras) != 9
        or set(case[1]["fit_ids"]) != {r.trajectory_id for r in e.rows}
    ):
        raise ValueError("Wrong training schedules")
    args = e, shot["parameters"], extras, caps
    return args, ctx, parent, current, data[1]


def _screen(case, shot, mode):
    args, ctx, parent, _, _ = branch(case, shot)
    e = args[0]
    reference = study.checks.error(parent, e.scales)[1][ctx.target]
    diag = diagnostic.diagnose(e, ctx.target, *args[1:], reference=reference)
    initial = None
    if mode == "common":
        initial = float(np.median([r.targets[ctx.source][0] for r in e.rows]))
    probe = d.screen(*args, initial=initial, omit_groups=initial is None, ordered=True)
    return {"diagnosis": diag, "screen": probe}


def _job(job):
    root, signature, name, start, mode, case, shot = job
    label = f"{name}-{start}-{mode}"
    result = f.checkpoint(
        root / "screens",
        label,
        f.content_hash([signature, label]),
        partial(_screen, case, shot, mode),
    )
    print(
        label,
        result["diagnosis"]["action"],
        len(result["screen"]["ordered"]),
        flush=True,
    )
    return label, result


def assess(case: tuple, shots: dict) -> dict:
    """Check both starts before constructing a numerical readout diagnostic."""
    try:
        for shot in shots.values():
            branch(case, shot)
    except ArithmeticError as exc:
        return {"eligible": False, "reason": str(exc)}
    result = study.peaks.assess(case, upstream.FAMILY, {"joint": shots})["modes"][
        "joint"
    ]
    return {
        "eligible": True,
        "issues": result["issues"],
        "paired_stop": result["paired_stop"],
        "starts": {
            k: {
                field: r.get(field)
                for field in (
                    "passed",
                    "reasons",
                    "solver",
                    "nmse",
                    "per_target",
                    "regressions",
                )
            }
            for k, r in result["branches"].items()
        },
    }


def _replay(case, shot, table, key):
    (e, params, _, _), *_ = branch(case, shot)
    spec, point = d.materialize(e, params, table | {"eligible": table["ordered"]}, key)
    return review(case, shot, spec, table["ordered"][key] | {"parameters": point})


def review(case, shot, spec, best):
    """Require the original audit and retain the exact diagnostic curves."""
    (e, _, _, _), ctx, parent, current, item = branch(case, shot)
    child = d.build(e, spec)
    row = study.review(child, best, item, parent, current, f.setup(case).meals)
    if not row["curves"]:
        return row
    row["initial"] = d.initial_diagnostic(
        child, best["parameters"], ctx.target, row["curves"]
    )
    row["sign"] = original.readout_direction.check(
        child, best["parameters"], ctx.source, ctx.target, [d.LAG]
    )
    if row["initial"]["margin_misses"]:
        row["issues"] = sorted(set(row["issues"]) | {"initial_order"})
    return row


def screens(results, name, mode):
    return [results[f"{name}-{start}-{mode}"]["screen"] for start in f.STARTS]


def _report(root, signature, name, case, shots, results, check):
    observed = screens(results, name, "observed")
    diagnoses = {s: results[f"{name}-{s}-observed"]["diagnosis"] for s in f.STARTS}
    summary = {
        "upstream": check,
        "diagnoses": diagnoses,
        "triggered": not check["issues"]
        and all(v["action"] == "probe_structure" for v in diagnoses.values()),
        "stability": original.stability(observed),
        "original_menu": original.shortlist([s["eligible"] for s in observed]),
    }
    for mode in ("observed", "common"):
        tables = screens(results, name, mode)
        profiles = [t["ordered"] for t in tables]
        key = d.choose(profiles)
        result = {
            "key": key,
            "exclusions": original.exclusions(profiles, key),
            "starts": {},
        }
        if key is not None:
            for start, t in zip(f.STARTS, tables, strict=True):
                label = f"{name}-{mode}-{start}"
                result["starts"][start] = f.checkpoint(
                    root / "anchors",
                    label,
                    f.content_hash([signature, label, t, key]),
                    partial(_replay, case, shots[start], t, key),
                )
        summary[mode] = result
    return summary


def _inputs():
    cases = {k: v[0] for k, v in upstream.inputs().items()}
    shots = upstream.load()
    plan = {
        "revision": "58cfbc1",
        "code": identity(),
        "parents": list(upstream.PARENTS),
        "source": f.content_hash([cases, shots]),
        "starts": list(f.STARTS),
        "extensions_per_arm": 3,
        "grid_count": 25,
        "panel": upstream.DIGEST,
    }
    return cases, shots, plan


def run(root: Path, workers: int):
    if not 1 <= workers <= 4:
        raise ValueError("Use one to four workers")
    cases, shots, plan = _inputs()
    with f._lock(root):
        signature = f.sealed_write(root / "plan.json", plan)["artifact_sha256"]
        reports = {}
        jobs = []
        for name, case in cases.items():
            check = f.checkpoint(
                root / "checks",
                name,
                f.content_hash([signature, name]),
                partial(assess, case, shots[name]),
            )
            reports[name] = {"upstream": check}
            print(name, check, flush=True)
            if check["eligible"]:
                jobs.extend(
                    (root, signature, name, start, mode, case, shots[name][start])
                    for mode in ("common", "observed")
                    for start in f.STARTS
                )
        with ProcessPoolExecutor(workers) as pool:
            results = dict(pool.map(_job, jobs))
        for name, case in cases.items():
            check = reports[name]["upstream"]
            if check["eligible"]:
                reports[name] = _report(
                    root, signature, name, case, shots[name], results, check
                )
        if identity() != plan["code"]:
            raise ValueError("Changed screening code")
        return f.sealed_write(
            root / "screen.json",
            {
                "plan": signature,
                "parents": reports,
                "results": {k: f.content_hash(v) for k, v in results.items()},
            },
        )


def load(root: Path):
    """Rebind the two starts, the plan and individual lag profiles for reuse."""
    cases, shots, plan = _inputs()
    recorded = f.sealed_read(root / "plan.json")
    signature = recorded["artifact_sha256"]
    summary = f.sealed_read(root / "screen.json")
    if (
        recorded != plan | {"artifact_sha256": signature}
        or summary["plan"] != signature
    ):
        raise ValueError("Changed screen identity")
    results = {}
    for label, digest in summary["results"].items():
        trial = f.sealed_read(root / "screens" / f"{label}.json")
        if (
            trial["upstream"] != f.content_hash([signature, label])
            or f.content_hash(trial["result"]) != digest
        ):
            raise ValueError("Changed lag profiles")
        results[label] = trial["result"]
    return cases, shots, summary, results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
