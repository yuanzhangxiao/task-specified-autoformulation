"""Build resumable training diagnostics against an immutable rehearsal lock."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import feedback_advice, feedback_windows
from autoformalism.staged_topology import content_hash
from scripts import check_feedback_probes as review
from scripts import focus_feedback_routes as local
from scripts import load_feedback_fit as adapter
from scripts import refit_feedback as solver
from scripts.run_public_cstr_discovery import checkpoint


def _implementation() -> str:
    """Pin numerical code separately from downstream interpretation."""
    repo = Path(__file__).resolve().parents[1]
    modules = [
        "scripts/refit_feedback.py",
        "scripts/load_feedback_fit.py",
        "scripts/protected_response.py",
        "scripts/continue_guarded_response.py",
    ]
    files = [repo / m for m in modules] + list(
        (repo / "src/autoformalism").rglob("*.py")
    )
    return content_hash(
        {
            str(f.relative_to(repo)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in files
            if f.name not in {"feedback_advice.py"}
        }
    )


def _run(job):
    root, pin, packet, evidence, arm, start, budget = job
    name = f"{arm}-{start}"
    key = content_hash([pin, arm, start, solver.start_for(packet, start)])
    return checkpoint(
        root, name, key, lambda: solver.solve(packet, evidence, arm, start, budget)
    )


def _fit(directory, packet, budget, pool, implementation):
    evidence = feedback_windows.assess(
        packet["report"],
        packet["curves"],
        packet["fit"]["scales"],
        train=packet["train"],
    )
    if evidence["status"] != "selected":
        return evidence, []
    pin = content_hash(
        [
            implementation,
            _runtime(),
            packet["choice_sha256"],
            packet["train"],
            packet["spec"],
            packet["parent"],
            packet["fit"],
            evidence,
            budget,
        ]
    )
    with _lock(directory):
        sealed_write(directory / "window.json", {"pin": pin, "evidence": evidence})
        jobs = [
            (directory, pin, packet, evidence, arm, start, budget)
            for arm, start in product(solver.ARMS, solver.STARTS)
        ]
        return evidence, list(pool.map(_run, jobs))


def _local(job):
    directory, pin, packet, evidence, arm, start, budget = job
    key = content_hash([pin, arm, start, budget])
    return checkpoint(
        directory,
        content_hash([arm, start]),
        key,
        lambda: local.solve(packet, evidence, arm, start, budget),
    )


def probe(directory, packet, evidence, results, pool):
    """Automatically try a smaller block when the protected search is unresolved."""
    if not results:
        return {}
    wide = review.inspect(packet, evidence, results)
    paths = review.paths(packet, evidence)
    experiment = {"all_free": wide, "paths": paths}
    if wide["strict"]["agreement"]:
        return experiment
    e = solver.engine_for(packet)
    coords = local.coordinates(e, evidence["selection"])
    if not coords or len(coords) >= int(e.free.sum()):
        return experiment
    pin = content_hash(
        [
            results,
            evidence,
            packet["choice_sha256"],
            coords,
            hashlib.sha256(Path(local.__file__).read_bytes()).hexdigest(),
            hashlib.sha256(
                Path(local.audit_paired_levels.__file__).read_bytes()
            ).hexdigest(),
        ]
    )
    small = directory / "local"
    with _lock(small):
        jobs = [
            (small, pin, packet, evidence, arm, start, 480)
            for arm, start in product(local.arms(e.names), ("locked", "reduced"))
        ]
        trials = list(pool.map(_local, jobs))
        experiment["local"] = review.inspect(packet, evidence, trials)
    return experiment


def diagnose(
    packet: dict, directory: Path, pool, implementation: str, budget: int
) -> dict:
    """Only the current training complement can contribute to its feedback."""
    row = {
        k: packet[k]
        for k in (
            "label",
            "choice_sha256",
            "action",
            "status",
            "reason",
            "numerical_agreement",
        )
    }
    row["event_count"] = len(packet["events"])
    if row["status"] != "ready":
        return row | {"feedback_action": "withhold"}
    evidence, results = _fit(directory, packet, budget, pool, implementation)
    study = probe(directory, packet, evidence, results, pool)
    with _lock(directory):
        record = sealed_write(
            directory / "assessment.json",
            {"study": study, "choice": packet["choice_sha256"]},
        )
        advice = feedback_advice.compose(evidence, study)
        feedback = sealed_write(
            directory / "feedback.json",
            {
                "choice": packet["choice_sha256"],
                "assessment": record["artifact_sha256"],
                "evidence": content_hash(evidence),
                "advice": advice,
            },
        )
    return row | {
        "feedback_action": advice["action"],
        "receipt": feedback["artifact_sha256"],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--joint", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", action="append")
    ap.add_argument("--budget", type=int, default=240)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    all_labels = adapter.labels(args.source)
    labels = args.label or all_labels
    if (
        not set(labels) <= set(all_labels)
        or len(labels) != len(set(labels))
        or min(args.budget, args.workers) < 1
    ):
        ap.error("Choose unique locked fits and positive resources")
    implementation = _implementation()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for label in labels:
            packet = adapter.load(args.source, label, joint=args.joint)
            print(label, packet["status"], flush=True)
            row = diagnose(packet, args.out / label, pool, implementation, args.budget)
            rows.append(row)
            if row["status"] == "ready":
                print(label, row["feedback_action"], flush=True)
    if not args.label:
        summary = {
            "training_only": True,
            "changes_decisions": False,
            "rows": rows,
            "counts": dict(Counter(row["status"] for row in rows)),
        }
        with _lock(args.out):
            sealed_write(args.out / "coverage.json", summary)
        print(summary["counts"])


if __name__ == "__main__":
    main()
