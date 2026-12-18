"""Authenticate the training locks that exhausted the existing block search."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import run_coupled_refits as previous
from scripts.run_public_cstr_discovery import checkpoint


def validate_sources(plan: dict, tab: dict, windows: dict, coverage: dict) -> None:
    """Check historical receipts without confusing new code with the old solver."""
    if (
        not all(
            a["training_only"] is True and a["changes_decisions"] is False
            for a in (plan, windows)
        )
        or coverage["artifact_sha256"] != plan["coverage"]
        or any(v != tab[k] for k, v in plan.items() if k != "artifact_sha256")
        or windows["source"] != tab["artifact_sha256"]
        or windows["extra_epsilon"] != 1e-11
    ):
        raise ValueError("Unverified training study")


def prepare(args: argparse.Namespace) -> dict:
    """Replay the parent loader once per subset and bind packets to old screens."""
    plan = sealed_read(args.source / "plan.json")
    tab = sealed_read(args.source / "summary.json")
    windows = sealed_read(args.windows / "summary.json")
    coverage = sealed_read(args.feedback / "coverage.json")
    validate_sources(plan, tab, windows, coverage)
    parents = {}
    records = {}
    with _lock(args.out):
        for label, result in sorted(windows["results"].items()):
            if not result["agreement"] or result["step_verified"]:
                continue
            tag, variant = label.rsplit("/", 1)
            if (
                variant not in ("original", "expanded")
                or tag.startswith("/")
                or ".." in Path(tag).parts
            ):
                raise ValueError("Unknown training parent")
            old = sealed_read(args.windows / label / "comparison.json")["result"]
            screen = sealed_read(args.source / label / "screen.json")
            choice = screen["result"]
            if (
                result["comparison"] != content_hash(old)
                or not old["agreement"]
                or old["step_verified"]
                or content_hash(choice) != tab["results"][label]["screen"]
                or choice["status"] != "nominated"
            ):
                raise ValueError("Unverified training endpoint")
            if tag not in parents:
                original = previous.load_feedback_fit.load(args.locks, tag)
                item = next(r for r in coverage["rows"] if r["label"] == tag)
                evidence, advice = previous._verify(args.feedback / tag, original, item)
                parents[tag] = original, evidence, advice
            original, evidence, advice = parents[tag]
            packet = (
                original
                if variant == "original"
                else previous.load_coupled_fit.expanded(original, args.expanded)
            )
            key = content_hash(
                [
                    {k: v for k, v in plan.items() if k != "artifact_sha256"},
                    label,
                    packet,
                    original,
                    evidence,
                    advice,
                    plan["budget"],
                ]
            )
            if screen["upstream"] != key:
                raise ValueError("Parent packet differs from the screened lock")
            data = {
                "original": original,
                "packet": packet,
                "evidence": evidence,
                "choice": choice,
                "budget": plan["budget"],
            }
            digest = content_hash(data)
            saved = checkpoint(args.out / label, "packet", key, lambda d=data: d)
            if content_hash(saved) != digest:
                raise ValueError("Training snapshot changed")
            records[label] = digest
            print(label, "verified", flush=True)
        return sealed_write(
            args.out / "parents.json",
            {
                "training_only": True,
                "changes_decisions": False,
                "windows": windows["artifact_sha256"],
                "records": records,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "windows", "feedback", "locks", "expanded", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    prepare(parser.parse_args())
