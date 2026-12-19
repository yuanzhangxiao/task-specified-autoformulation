"""Training-only rescue of a withheld forecast when a matched response exists."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import (
    conditional_coefficients,
    matched_locks,
    recovery_admission,
    recovery_polish,
    recovery_response,
)
from scripts import recovery_search as search
from scripts.run_public_cstr_discovery import checkpoint


def menu(source: Path, label: str):
    """Locate the broadest jointly affine block among the sealed constructors."""
    plan, lock = matched_locks.receipts._index(source)
    old = sealed_read(source / label / "choice.json")
    if old["artifact_sha256"] != lock["choices"][label] or old["plan"] != lock["plan"]:
        raise ValueError("Unbound source choice")
    if old["model"] or old["joint"] is None:
        return None
    cov = sealed_read(source / label / "coverage.json")
    if cov["artifact_sha256"] != old["coverage"] or cov["plan"] != lock["plan"]:
        raise ValueError("Unbound coverage")
    c, t = matched_locks._input(label.split("/")[0], cov["input"], cov["screen"])
    folder, d, _ = matched_locks.receipts._source(source, None, label, plan, old, cov)
    specs = sealed_read(folder / "roster.json")["result"]["candidates"]
    pool = []
    for branch, spec in zip(d["branches"], specs, strict=True):
        if content_hash(spec) != branch["parent"]["spec_sha256"]:
            raise ValueError("Constructor does not match the recorded parent")
        support = search.checks.fit.analyze_support(c, spec, t)
        if (
            support["missing"]
            or support["missing_inputs"]
            or not support["rare_events"]
        ):
            continue
        keys = sorted(set(spec["formula"]["parameters"]) - support["fixed"].keys())
        n = len(conditional_coefficients.choose(spec, keys))
        if n:
            pool.append((-n, branch["parent"]["id"], spec))
    for _, name, spec in sorted(pool, key=lambda x: x[:2]):
        variants = list(search.alternatives(c, t, spec, 100))
        if len(variants) > 1:
            return c, t, name, variants
    return None


def _solve(e, anchor, i):
    try:
        return recovery_polish.Objective(e, anchor).solve(i, 400)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        return {"failure": str(exc)}


def _margin(e, shot, i):
    try:
        return recovery_response.project(e, shot["parameters"], bool(i))
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        return {"failure": str(exc)}


def run(path: Path, pin: str, c, t, name, spec, protect):
    """Match the rate scan and local optimizer across parent and lag edits."""
    reasons, proof = recovery_admission.screen(c, spec, t)
    if reasons:
        return {"reasons": reasons}
    e = search.checks._engine(c, spec, t, 100, 2)
    support = search.checks.fit.analyze_support(c, spec, t)
    seed = spec["formula"]["parameters"] | support["fixed"]
    run = search.scan(e, seed, path / "projection")
    sealed_write(path / "start.json", {"pin": pin, "spec": spec, "run": run})
    if not run["best"]:
        return {"reasons": ["no feasible projection"]}
    anchor = run["best"]["parameters"]
    shots = [
        checkpoint(
            path,
            f"terminal-{i}",
            content_hash([pin, anchor, i]),
            lambda i=i: _solve(e, anchor, i),
        )
        for i in (0, 1)
    ]
    e.set_resolution(8)
    warm = search.replay(e, anchor)
    attempts = [recovery_admission.attempt(e, x, i) for i, x in enumerate(shots)]
    sealed_write(
        path / "attempts.json", {"pin": pin, "warm": warm, "attempts": attempts}
    )
    if protect and recovery_admission.agree(attempts):
        # Preserve the two independent terminal vectors. Never use a good
        # direction score to waive a failed first-stage rollout.
        updated = [
            checkpoint(
                path,
                f"margin-{i}",
                content_hash([pin, i, x]),
                lambda i=i, x=x: _margin(e, x, i),
            )
            for i, x in enumerate(shots)
        ]
        attempts = [recovery_admission.attempt(e, x, i) for i, x in enumerate(updated)]
        sealed_write(path / "margin.json", {"pin": pin, "attempts": attempts})
    return recovery_admission.confirm(e, attempts, proof, pin, name)


def recover(source: Path, path: Path, label: str, pin: str, protect: bool):
    """Persist each arm independently, including a failing unchanged control."""
    inputs = menu(source, label)
    if inputs is None:
        return {}
    c, t, parent, variants = inputs
    arms = {}
    for tag, spec in variants:
        key = content_hash([pin, parent, tag, spec, t])
        directory = path / tag
        arms[tag] = checkpoint(
            directory,
            "decision",
            key,
            lambda spec=spec, key=key, tag=tag, directory=directory: run(
                directory, key, c, t, tag, spec, protect
            ),
        )
    return arms
