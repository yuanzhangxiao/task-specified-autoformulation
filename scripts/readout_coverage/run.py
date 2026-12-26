"""Freeze, enumerate, fit and independently recheck the scalar training cohort."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.process_evidence import study
from scripts.stationary_control import run as prior

from . import design, jobs, table

DESIGN = "2aa2d723816a77843435f5c30fea8f3d4b469a68b3ea208f633d599f92ecbd92"
STATIONARY = "53c64567c54c408bcaa7f2cd03718b996aaa65331c78e78ef520406b45975a18"
FOLDER = "orion-readout-coverage-20261226"


def method() -> dict:
    """Bind this comparison to the frozen process and stationary implementations."""
    doc = ids.PROJECT / "docs/PHASE_C_READOUT_COVERAGE.md"
    fixed, marker, _ = doc.read_bytes().partition(b"<!-- end of fixed design -->\n")
    if not marker or hashlib.sha256(fixed + marker).hexdigest() != DESIGN:
        raise ValueError("Protocol changed")
    return {
        "design": DESIGN,
        "stationary_reference": STATIONARY,
        "source": prior.method(),
        "objective": "ordinary",
        "max_workers": 3,
        "code": {
            p.name: ids.sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        },
    }


def references(base: Path, book: dict) -> dict:
    """Only prior ordinary training receipts contribute expected parity digests."""
    folder = base / prior.FOLDER
    earlier = ids.read(folder / "summary.json", STATIONARY)
    if earlier["tasks"].keys() != book.keys():
        raise ValueError("Original enrollment changed")
    out = {}
    for key, (spec, archive) in book.items():
        out[key] = {}
        for label, opt in spec["options"].items():
            if "readout" not in opt or opt["focus"]:
                continue
            native = archive[label]
            old = {k: native[k] for k in ("option", "diagnostic", "result")}
            out[key][label] = {"free": ids.content_hash(old)}
            folder_key = folder / "slots" / key
            audit = ids.read(
                folder_key / f"{label}-review.json",
                earlier["tasks"][key]["reviews"][label],
            )
            if audit["anchor"]["original"] != native[ids.DIGEST]:
                raise ValueError("Stationary control bound to another free fit")
            if audit["fit"] is not None:
                fit = ids.read(folder_key / f"{label}.json", audit["fit"])
                if fit["anchor"] != audit["anchor"] or fit["fit"]["option"] != opt:
                    raise ValueError("Stationary comparator changed")
                out[key][label]["fixed"] = ids.content_hash(fit["fit"])
    return out


def enumerate_forms(
    folder: Path, plan: dict, cases: dict, book: dict, verify: bool
) -> dict:
    """Checkpoint screens per role and freeze the complete roster before fitting."""
    tasks = {}
    for key, case in sorted(cases.items()):
        task = plan["tasks"][key]
        roles = {}
        for name, role in task["roles"].items():
            if role["reasons"]:
                continue
            saved = jobs.bound(
                folder / "screen" / key / f"{name}.json",
                {"plan": plan[ids.DIGEST], "key": key, "role": name},
                partial(design.screen, case, role, task["controls"]),
                verify,
            )
            roles[name] = saved["value"]
        nominees = design.nominations(roles, book[key][0])
        tasks[key] = {"roles": roles, "nominations": nominees}
    return jobs.commit(
        folder / "screen.json", {"plan": plan[ids.DIGEST], "tasks": tasks}, verify
    )


def assignments(folder: Path, cases: dict, plan: dict, screen: dict, verify: bool):
    """Start with measured data only. Exclude archived endpoints from worker inputs."""
    for key, scope in screen["tasks"].items():
        c = replace(cases[key], records={}, old={})
        references = plan["references"][key]
        for role, selected in scope["roles"].items():
            for form in selected["forms"]:
                labels = scope["nominations"].get(form["key"])
                arms = (
                    ("free", "fixed")
                    if form["restriction"] == "eligible"
                    else ("free",)
                )
                for j in (0, 1):
                    expected = references[labels[j]] if labels else {}
                    if labels and set(expected) != set(arms):
                        raise ValueError("Unpaired original assignment")
                    for arm in arms:
                        yield (
                            (key, role),
                            jobs.Slot(
                                folder,
                                screen[ids.DIGEST],
                                c,
                                plan["tasks"][key]["controls"],
                                form,
                                j,
                                arm,
                                expected.get(arm),
                                verify,
                            ),
                        )


def collect(
    folder: Path, cases: dict, plan: dict, screen: dict, workers: int, verify: bool
) -> dict:
    """Aggregate in deterministic roster order even if jobs finish out of order."""
    roster = list(assignments(folder, cases, plan, screen, verify))
    records = {}
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        results = pool.map(jobs.execute, (job for _, job in roster))
        for i, ((pair, job), out) in enumerate(zip(roster, results, strict=True), 1):
            group = records.setdefault(pair, {})
            cell = (job.form["key"], job.start, job.arm)
            if cell in group:
                raise ValueError("Duplicate training assignment")
            group[cell] = out
            if not i % 20 or i == len(roster):
                print(f"Checked {i}/{len(roster)}", flush=True)
    tasks = {}
    for key, scope in screen["tasks"].items():
        roles = {
            role: table.summarize(
                selected, scope["nominations"], records.get((key, role), {})
            )
            for role, selected in scope["roles"].items()
        }
        tasks[key] = {"inventory": plan["tasks"][key], "roles": roles}
    if plan["method"] != method():
        raise ValueError("Changed implementation")
    return jobs.commit(
        folder / "summary.json",
        {
            "plan": plan[ids.DIGEST],
            "screen": screen[ids.DIGEST],
            "assignments": len(roster),
            "tasks": tasks,
        },
        verify,
    )


def run(
    folder: Path, cases: dict, book: dict, original: dict, action: str, workers: int
) -> str:
    """Require earlier fixed phases, then reuse immutable records from this root."""
    if type(workers) is not int or not 1 <= workers <= 3:
        raise ValueError("Use one to three workers")
    if cases.keys() != book.keys() or original.keys() != cases.keys():
        raise ValueError("Different packet rosters")
    if action not in ("plan", "screen", "fit", "verify"):
        raise ValueError("Unknown phase")
    with _lock(folder):
        plan = jobs.commit(
            folder / "plan.json",
            {
                "method": method(),
                "references": original,
                "tasks": {k: design.inventory(c) for k, c in cases.items()},
            },
            action != "plan",
        )
        if action == "plan":
            return plan[ids.DIGEST]
        screen = enumerate_forms(folder, plan, cases, book, action != "screen")
        if action == "screen":
            return screen[ids.DIGEST]
        return collect(folder, cases, plan, screen, workers, action == "verify")[
            ids.DIGEST
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "screen", "fit", "verify"))
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2, 3))
    args = parser.parse_args()
    base = ids.PROJECT / "output"
    root = base / "process-evidence-20261226"
    ids.read(root / "processes.json", prior.PUBLIC)
    ids.read(root / "training" / "manifest.json", prior.FITS)
    cases = study.enroll(base, root, prior.PUBLIC)
    book = study.load_fits(root, cases, prior.FITS, prior.PUBLIC)
    pin = run(
        base / FOLDER, cases, book, references(base, book), args.action, args.workers
    )
    print(args.action, pin, flush=True)
