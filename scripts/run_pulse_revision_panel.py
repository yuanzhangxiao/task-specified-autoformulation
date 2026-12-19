"""Follow up confirmed response recoveries using only their training complements."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import (
    matched_locks,
    recovery_admission,
    recovery_archive,
    recovery_pulse,
    score_recovery_panel,
)
from scripts import recovery_search as search
from scripts.recovery_envelope import worst
from scripts.run_public_cstr_discovery import checkpoint
from scripts.run_recovery_panel import choose


def _fit(directory, key, c, t, ref, name, spec):
    issues, proof = recovery_admission.screen(c, spec, t)
    if issues:
        return {"reasons": issues}
    e = search.checks._engine(c, spec, t, 100, 8)

    def solve(i):
        try:
            return recovery_pulse.fit(e, ref, i)
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            return {"failure": str(exc)}

    rows = []
    for i in range(2):
        shot = checkpoint(
            directory, f"terminal-{i}", content_hash([key, i]), lambda i=i: solve(i)
        )
        rows.append(recovery_admission.attempt(e, shot, i, ref))
    sealed_write(
        directory / "attempts.json", {"pin": key, "spec": spec, "attempts": rows}
    )
    result = recovery_admission.confirm(e, rows, proof, key, name)
    if "model" in result:
        result["worst"] = worst(rows[result["selected"]]["report"])
    return result


def _work(root, source, label, prior, pin, stress):
    model = prior["model"]
    arms = {}
    ref = None
    if (
        model
        and prior["selected"]
        and prior["prior_training"] is None
        and prior["route"] == "warning"
    ):
        cov = sealed_read(source / label / "coverage.json")
        c, t = matched_locks._input(label.split("/")[0], cov["input"], cov["screen"])
        if c != model["contract"] or prior["omitted"] != cov["input"]["omitted"]:
            raise ValueError("Changed input")
        e = search.checks._engine(c, model["spec"], t, 100, 8)
        point = model["fit"]["parameters"]
        parent = search.replay(e, point)
        if parent["failures"] or parent["report"]["fit"] != model["fit"]:
            raise ValueError("Parent replay changed")
        ref = parent["report"]
        for j, group in enumerate(recovery_pulse.groups(e, ref)):
            group = group | {"stress": stress}
            for degree in (1, 2):
                name = f"pulse-{j}-degree-{degree}"
                spec = recovery_pulse.extend(e.spec, point, group, degree)
                key = content_hash([pin, prior["artifact_sha256"], spec, t])
                directory = root / label / name
                arms[name] = checkpoint(
                    directory,
                    "decision",
                    key,
                    lambda d=directory, k=key, n=name, s=spec: _fit(
                        d, k, c, t, ref, n, s
                    ),
                )
    selected = choose(arms, ref)
    record = arms[selected] if selected else prior
    print(label, selected or "unchanged", flush=True)
    return sealed_write(
        root / label / "choice.json",
        {
            "label": label,
            "plan": pin,
            "source": prior["source"],
            "parent": prior["artifact_sha256"],
            "omitted": prior["omitted"],
            "route": record["route"],
            "model": record["model"],
            "selected": selected,
            "candidates": {
                k: {
                    "sha256": content_hash(r),
                    "nmse": r.get("nmse"),
                    "worst": r.get("worst"),
                    "reasons": r["reasons"],
                }
                for k, r in arms.items()
            },
        },
    )["artifact_sha256"]


def run(root, source, parent, workers, stress=False):
    if any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in (source, parent)
    ):
        raise ValueError("Require separate output")
    _, lock, records = score_recovery_panel._verify(parent, source)
    if sealed_read(parent / "plan.json")["policy"] != "feedback":
        raise ValueError("Expected the feedback policy")
    with _lock(root):
        plan = sealed_write(
            root / "plan.json",
            recovery_archive.identity(
                source,
                (
                    "run_recovery_panel",
                    "run_pulse_revision_panel",
                    "recovery_envelope",
                    "recovery_pulse",
                    "score_recovery_panel",
                ),
            )
            | {
                "labels": matched_locks.index(source)["choices"],
                "protocol": "recovery-panel-1",
                "policy": "pulse",
                "stress": stress,
                "training_only": True,
                "parent": lock["artifact_sha256"],
            },
        )
        pin = plan["artifact_sha256"]
        with ProcessPoolExecutor(workers) as pool:
            futures = {
                k: pool.submit(_work, root, source, k, r[1]["recovery"], pin, stress)
                for k, r in records.items()
            }
            choices = {k: f.result() for k, f in futures.items()}
        return sealed_write(root / "locked.json", {"plan": pin, "choices": choices})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "parent"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stress", choices=("level", "domain"), default=False)
    print(run(**vars(parser.parse_args()))["artifact_sha256"])
