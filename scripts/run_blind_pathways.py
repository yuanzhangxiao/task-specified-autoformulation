"""Freeze a blind route experiment before scoring synthetic or public controls."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.signal import lsim

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import blind_pathways as study
from autoformalism.research import public_signal_equations
from autoformalism.staged_topology import content_hash
from scripts import run_automatic_construction as base
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/blind-pathways-20261217")
START = "shared_causal_initialization"


def mask(rows):
    """Replace every public channel name with its role and index only."""
    aliases = {}
    anonymous = []
    for k, prefix in [
        ("targets", "y"),
        ("inputs", "u"),
        ("auxiliaries", "a"),
        ("covariates", "w"),
    ]:
        aliases.update({n: f"{prefix}{i}" for i, n in enumerate(sorted(rows[0][k]))})
    for r in rows:
        anonymous.append(
            {"trajectory_id": r["trajectory_id"], "time": r["time"]}
            | {
                k: {aliases[n]: v for n, v in r[k].items()}
                for k in ("targets", "inputs", "auxiliaries", "covariates")
            }
        )
    return anonymous, {v: k for k, v in aliases.items()}


def control(seed: int, form: str, *, confounded=False):
    """Factorial forcing with a randomized sham driver. Simulate independently."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 12, 121)
    decay, pole = rng.uniform(0.35, 1.7, 2)
    sign = (-1) ** seed
    b, c = {
        "direct": (sign, 0.0),
        "mediated": (0.0, sign),
        "both": (sign, -2 * sign * pole),
    }[form]
    a = np.array([[-decay, 1.0], [0.0, -pole]])
    x, sham = rng.permutation(["u0", "u1"]).tolist()
    rows = []
    # The same active schedule is repeated with different sham schedules.
    for j in range(4):
        drive = np.zeros_like(t)
        if j:
            t0 = rng.uniform(0.5, 4)
            drive = np.maximum(0, 1 - np.abs(t - t0) / rng.uniform(0.5, 2)) * j
        for k in range(2):
            other = drive if confounded else k * np.maximum(0, 1 - np.abs(t - 6) / 2)
            _, y, _ = lsim(
                (a, np.array([[b], [c]]), np.array([[1.0, 0.0]]), 0.0),
                drive,
                t,
                interp=True,
            )
            rows.append(
                {
                    "trajectory_id": f"train_{2 * j + k:02}",
                    "time": t.tolist(),
                    "targets": {"y0": y.tolist()},
                    "inputs": {x: drive.tolist(), sham: other.tolist()},
                    "auxiliaries": {},
                    "covariates": {},
                }
            )
    return rows, {
        "active": x,
        "sham": sham,
        "form": form,
        "confounded": confounded,
        "seed": seed,
        "decay": decay,
        "pole": pole,
        "b": b,
        "c": c,
    }


def _packets():
    packets, public, truth = {}, {}, {}
    for path in sorted(base.PUBLIC.glob("phase_c_*")):
        if not path.is_dir():
            continue
        rows, names = mask(base.events(path, "train"))
        key = content_hash(rows)
        packets[key] = rows
        public[path.name] = {"key": key, "names": names}
    for seed in range(8):
        for form in ("direct", "mediated", "both"):
            rows, reference = control(seed, form)
            key = content_hash(rows)
            packets[key] = rows
            truth[key] = reference
        rows, reference = control(seed, "mediated", confounded=True)
        key = content_hash(rows)
        packets[key] = rows
        truth[key] = reference
    return packets, public, truth


def _job(job):
    root, key, rows, plan, refine = job
    cohort = checkpoint(
        root / "fits",
        key,
        content_hash([plan, key]),
        partial(study.construct, rows, initialization=START, refine=refine),
    )
    return key, content_hash(cohort)


def _freeze(root, packets, refine, workers):
    sources = [Path(__file__)] + [
        Path(m.__file__)
        for m in (
            study,
            study.clauses,
            study.lag,
            study.routes,
            public_signal_equations,
            base,
        )
    ]
    plan = sealed_write(
        root / "plan.json",
        {
            "inputs": sorted(packets),
            "policy": study.POLICY,
            "refine": refine,
            "initialization": START,
            "runtime": _runtime(),
            "code": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
            },
        },
    )
    jobs = [
        (root, k, v, plan["artifact_sha256"], refine)
        for k, v in sorted(packets.items())
    ]
    if workers == 1:
        branches = dict(map(_job, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            branches = dict(executor.map(_job, jobs))
    return sealed_write(
        root / "frozen.json", {"plan": plan["artifact_sha256"], "branches": branches}
    )


def read_branch(root, frozen, key):
    r = sealed_read(root / "fits" / f"{key}.json")
    if (
        r["upstream"] != content_hash([frozen["plan"], key])
        or content_hash(r["result"]) != frozen["branches"][key]
    ):
        raise ValueError("Unverified branch")
    return r["result"]


def _score(root, locked, public, truth):
    """Reference labels can only enter after all proposals and decisions freeze."""
    stats = Counter()
    public_results = {}
    controls = []
    for key, reference in sorted(truth.items()):
        for e in read_branch(root, locked, key)["entries"]:
            decision = e["decision"]
            expected = (
                reference["form"] if reference["active"] == e["driver"] else "omit"
            )
            if reference["confounded"]:
                expected = "abstain"
                good = (
                    decision["confidence"] == "unresolved" and not decision["preferred"]
                )
            else:
                good = decision["preferred"] == [expected]
            controls.append(
                {
                    "key": key,
                    "driver": e["driver"],
                    "truth": reference,
                    "expected": expected,
                    "decision": decision,
                    "exact": good,
                }
            )
    for task, ref in public.items():
        case = read_branch(root, locked, ref["key"])
        entries = []
        for e in case["entries"]:
            d = e["decision"]
            stats[d["confidence"]] += 1
            entries.append(
                {
                    "driver": ref["names"][e["driver"]],
                    "target": ref["names"][e["target"]],
                    "evidence": e["evidence"],
                    "decision": d,
                    "scores": {
                        k: m["omitted_nmse"] for k, m in e["alternatives"].items()
                    },
                }
            )
        public_results[task] = ref | {"entries": entries}
    totals = {
        "public": len(public),
        "routes": sum(stats.values()),
        "decisions": dict(stats),
        "controls": {
            k: [
                sum(r["exact"] for r in controls if r["expected"] == k),
                sum(r["expected"] == k for r in controls),
            ]
            for k in (*study.FORMS, "abstain")
        },
    }
    return sealed_write(
        root / "review.json",
        {
            "frozen": locked["artifact_sha256"],
            "totals": totals,
            "controls": controls,
            "public": public_results,
        },
    )


def run(root: Path, *, refine=False, workers=1):
    with _lock(root):
        packets, public, truth = _packets()
        locked = _freeze(root, packets, refine, workers)
        return _score(root, locked, public, truth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    default = ROOT.with_name(ROOT.name + ("-refined" if args.refine else "-grid"))
    print(run(args.root or default, refine=args.refine, workers=args.workers)["totals"])
