"""Lock supplemental forecasts from each original training complement."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import matched_locks, recovery_branches, recovery_feedback
from scripts import recovery_envelope as envelope
from scripts.recovery_archive import identity, register


def choose(arms: dict, reference: dict | None):
    """An existing forecast must improve both mean and worst event error."""
    pool = []
    for name, arm in arms.items():
        if arm["reasons"] or not arm.get("model"):
            continue
        value = arm["nmse"]
        if reference is not None:
            if value >= reference["nmse"] or arm["worst"] >= envelope.worst(reference):
                continue
            value = 0.75 * value + 0.25 * arm["worst"]
        pool.append((value, len(arm["model"]["fit"]["parameters"]), name))
    return min(pool)[-1] if pool else None


def _work(root: Path, source: Path, plan: dict, label: str):
    packet = matched_locks.load(source, label)
    path = root / label
    prior = sealed_read(source / label / "choice.json")
    if prior["artifact_sha256"] != plan["labels"][label]:
        raise ValueError("Changed source choice")
    protect = plan["policy"] == "feedback"
    arms = {}
    if packet["status"] == "abstain" and packet["action"] != "insufficient_excitation":
        key = content_hash([plan["rescue"], packet["packet_sha256"]])
        arms = recovery_branches.recover(source, path, label, key, protect)
    elif packet["route"] == "warning":
        arms = envelope.recover(
            root, packet, plan["artifact_sha256"], control_only=protect
        )
        if protect:
            arms.update(
                recovery_feedback.recover(root, packet, plan["artifact_sha256"])
            )
    name = choose(arms, packet.get("report"))
    selected = arms[name] if name else prior
    receipt = {
        "plan": plan["artifact_sha256"],
        "source": prior["artifact_sha256"],
        "label": label,
        "omitted": prior["omitted"],
        "route": selected["route"],
        "model": selected["model"],
        "selected": name,
        "candidates": {
            k: {f: r.get(f) for f in ("nmse", "worst", "route", "reasons")}
            | {"sha256": content_hash(r)}
            for k, r in arms.items()
        },
        "prior_training": (
            {
                "nmse": packet["report"]["nmse"],
                "worst": envelope.worst(packet["report"]),
            }
            if "report" in packet
            else None
        ),
    }
    out = sealed_write(path / "choice.json", receipt)
    print(label, selected["route"], name or "unchanged", flush=True)
    return out["artifact_sha256"]


def run(root: Path, source: Path, workers: int = 1, policy: str = "feedback"):
    """Complete and seal every full-training and fold choice before scoring."""
    if root.resolve().is_relative_to(
        source.resolve()
    ) or source.resolve().is_relative_to(root.resolve()):
        raise ValueError("Separate the source and training output directories")
    if workers < 1:
        raise ValueError("Expected positive worker count")
    if policy not in ("projection", "feedback"):
        raise ValueError("Unknown recovery policy")
    with _lock(root):
        prior = matched_locks.index(source)
        stage = register(root, source, policy)
        plan = sealed_write(
            root / "plan.json",
            identity(
                source,
                (
                    "recovery_envelope",
                    "scalar_recovery_terms",
                    "run_recovery_panel",
                    "recovery_feedback",
                ),
            )
            | {
                "protocol": "recovery-panel-1",
                "training_only": True,
                "policy": policy,
                "labels": prior["choices"],
                "rescue": stage,
            },
        )
        with ProcessPoolExecutor(workers) as pool:
            jobs = {
                label: pool.submit(_work, root, source, plan, label)
                for label in prior["labels"]
            }
            choices = {label: j.result() for label, j in jobs.items()}
        return sealed_write(
            root / "locked.json", {"plan": plan["artifact_sha256"], "choices": choices}
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--policy", choices=("feedback", "projection"), default="feedback"
    )
    print(run(**vars(parser.parse_args()))["artifact_sha256"])
