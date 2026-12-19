"""Freeze protected training refits of compliant models and their rivals."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import (
    matched_locks,
    mechanism_rivals,
    rival_recovery,
)
from scripts import (
    run_joint_mechanisms as joint,
)
from scripts import (
    score_matched_revisions as matched,
)
from scripts.run_public_cstr_discovery import checkpoint

# Archive identities are data provenance, never selection or diagnostic rules.
MATCHED = "56d4e170d35e2069125ba52873f84534468cf9fb7e16d1b6a331985200e6b79c"


def implementation() -> dict:
    scripts = Path(__file__).parent
    names = [
        "recovery_census",
        "matched_locks",
        "mechanism_rivals",
        "rival_recovery",
        "score_matched_revisions",
        "run_joint_mechanisms",
        "protected_response",
        "run_public_cstr_discovery",
        "run_specification_evidence",
        "load_feedback_fit",
    ]
    return {
        "src": _source_identity(),
        "runtime": _runtime(),
        "scripts": {k: content_hash((scripts / f"{k}.py").read_text()) for k in names},
    }


def inventory(source: Path, orion: Path, previous: Path) -> dict:
    """Bind all historical train-only choices. Exclude every full-data fit."""
    original, lock, records = matched._verify(source, orion)
    prior = sealed_read(previous / "locked.json")
    if (
        lock["artifact_sha256"] != MATCHED
        or prior["artifact_sha256"] != joint.pilot.LOCK
        or prior["choices"].keys() != records.keys()
        or not original["policy"]["training_only"]
    ):
        raise ValueError("Unrecognized training comparisons")
    cases = {}
    for label, (choice, inputs, reason) in sorted(records.items()):
        if not choice["omitted"]:
            continue
        old = sealed_read(previous / label / "choice.json")
        if (
            old["artifact_sha256"] != prior["choices"][label]
            or old["original"] != choice["source"]
            or old["omitted"] != inputs["omitted"]
            or set(inputs["omitted"]) & set(inputs["events"])
        ):
            raise ValueError("Mismatched training splits")
        roots = {name: arm["model"] for name, arm in choice["arms"].items()}
        roots["previous"] = old["model"]
        anchor = roots["baseline"]
        unique = {}
        for name, m in roots.items():
            if (anchor is None) != (m is None):
                raise ValueError("Inconsistent abstentions")
            if m is None:
                continue
            if (
                m["contract"] != anchor["contract"]
                or m["fit"]["scales"] != anchor["fit"]["scales"]
                or m["artifact_sha256"]
                != content_hash({k: v for k, v in m.items() if k != "artifact_sha256"})
            ):
                raise ValueError("Incomparable model")
            digest = content_hash([m["spec"], m["fit"]["parameters"]])
            unique.setdefault(digest, {"names": [], "model": m})["names"].append(name)
        cases[label] = {
            "roots": list(unique.values()),
            "reason": reason,
            "inputs": inputs,
            "prior": old["artifact_sha256"],
            "matched": choice["artifact_sha256"],
        }
    return cases


def relabel(spec: dict, claims: list, targets: list) -> list[bool]:
    """Recheck active dependencies after numerical optimization."""
    graph, formula = spec["graph"], spec["formula"]
    formula = joint.solver.validate_formula(graph, formula)
    active = joint.solver._effective_sources(graph, formula, formula["parameters"])
    return [
        bool(mechanism_rivals.frontier(c, active, set(graph["initializers"]), targets))
        for c in claims
    ]


def _attempt(model, variant, train, calls, claims):
    r = rival_recovery.recover(model, variant, train, calls)
    if r["spec"] is not None:
        r["truth"] = relabel(r["spec"], claims, model["contract"]["targets"])
    return r


def _worker(job: tuple) -> str:
    """A worker can decode only the training complement for its job."""
    source, out, label, idx, case, budget, plan = job
    path = out / label / str(idx)
    root = case["roots"][idx]
    model = root["model"]
    coverage = sealed_read(source / label / "coverage.json")
    contract, train = matched_locks._input(
        label.split("/")[0], case["inputs"], coverage["screen"]
    )
    if (
        contract != model["contract"]
        or [e["trajectory_id"] for e in train] != case["inputs"]["events"]
    ):
        raise ValueError("Fitting data or contract changed")
    key = content_hash([plan, label, idx, model["artifact_sha256"]])
    bank = checkpoint(path, "rivals", key, partial(joint._construct, model, train))
    jobs = []
    for j, variant in enumerate(bank["variants"]):
        task = content_hash([key, variant])
        rows = checkpoint(
            path,
            f"refit-{j:03d}",
            task,
            partial(_attempt, model, variant, train, budget, bank["claims"]),
        )
        if not 0 <= rows["calls"] <= budget:
            raise ValueError("Invalid effort")
        jobs.append(rows)
    data = {
        "plan": plan,
        "label": label,
        "names": root["names"],
        "bank": bank,
        "recovery": jobs,
        "model": model["artifact_sha256"],
    }
    return sealed_write(path / "pool.json", data)["artifact_sha256"]


def fit(
    root: Path,
    source: Path,
    orion: Path,
    previous: Path,
    *,
    workers: int = 4,
    calls: int = 20,
) -> dict:
    """Use one allowance per candidate and lock every fit before assessment."""
    if not 1 <= workers <= 16 or not 1 <= calls <= 1000:
        raise ValueError("Invalid worker count or budget")
    if any(
        root.resolve().is_relative_to(p.resolve()) for p in [source, orion, previous]
    ):
        raise ValueError("Choose an independent output directory")
    with _lock(root):
        cases = inventory(source, orion, previous)
        plan = sealed_write(
            root / "plan.json",
            {
                "implementation": implementation(),
                "inputs": content_hash(cases),
                "labels": sorted(cases),
                "calls": calls,
                "training_only": True,
                "matched": MATCHED,
                "previous": joint.pilot.LOCK,
            },
        )
        pin = plan["artifact_sha256"]
        tasks = [
            (source, root, label, i, case, calls, pin)
            for label, case in cases.items()
            for i in range(len(case["roots"]))
        ]
        choices = {label: [] for label in cases}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for task, record in zip(tasks, pool.map(_worker, tasks), strict=True):
                choices[task[2]].append(record)
                print(task[2], task[3], record[:12], flush=True)
        if implementation() != plan["implementation"]:
            raise ValueError("Code changed during the run")
        return sealed_write(root / "locked.json", {"plan": pin, "choices": choices})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ["root", "source", "orion", "previous"]:
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--calls", type=int, default=20)
    cli.add_argument("--workers", type=int, default=4)
    print(fit(**vars(cli.parse_args()))["artifact_sha256"])
