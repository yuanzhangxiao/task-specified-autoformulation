"""Matched training diagnostic from the archived process-study design only."""

from __future__ import annotations

import argparse
import hashlib
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.locks import plain
from scripts.hypothesis_selection import episodes, evidence, policy
from scripts.process_evidence import determine, loss, study

from . import control, fitting, review

PUBLIC = "cd51ce756356ce38885cf87d705a35292ee5807a071157a2b70e57b199d5fd8c"
FITS = "fdcbc8cfcce0266dcacf7d76cea96da339ec92beb5c2a499feb7357ea0d3cefd"
PROTOCOL = "925715fdc30fd6aa99aa4983967a21067bd9083eb2f298d8d412c4a36e52e0a4"
FOLDER = "orion-stationary-control-20261226"


def method() -> dict:
    """Bind the design text before the results section, code and numeric versions."""
    doc = ids.PROJECT / "docs/PHASE_C_STATIONARY_CONTROL.md"
    fixed, marker, _ = doc.read_bytes().partition(b"<!-- end of fixed design -->\n")
    if not marker or hashlib.sha256(fixed + marker).hexdigest() != PROTOCOL:
        raise ValueError("Changed pre-fit design")
    return {
        "training_only": True,
        "clean": True,
        "public": PUBLIC,
        "free": FITS,
        "budget": loss.LIMIT,
        "design": PROTOCOL,
        "upstream": ids.content_hash(study.protocol(PUBLIC)),
        "checks": study.fingerprint((determine, episodes, evidence, policy)),
        "runtime": _runtime(),
        "code": {
            p.name: ids.sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        },
    }


def roster(cases: dict, book: dict) -> dict:
    """Keep the complete enrollment, including empty tasks and unsupported slots."""
    if cases.keys() != book.keys():
        raise ValueError("Incomplete training cases")
    tasks = {}
    for key, case in sorted(cases.items()):
        job, records = book[key]
        observed = control.detect(case.brief, case.rows, clean=True)
        if (
            plain(loss.projections(case.brief, case.rows, case.bound["process"]))
            != job["contrasts"]
        ):
            raise ValueError("Changed training landmarks")
        slots = {}
        for name, option in sorted(job["options"].items()):
            if "readout" not in option:
                continue
            rule, status = review.restriction(case, observed, option)
            slots[name] = {
                "original": records[name][ids.DIGEST],
                "equation": option["key"],
                "readout": option["readout"],
                "start": option["start"],
                "objective": "augmented" if option["focus"] else "ordinary",
                "restriction": status,
                "level": rule.level if rule else None,
            }
        tasks[key] = {"binding": case.binding, "controls": observed, "slots": slots}
    return tasks


def _checkpoint(path: Path, anchor: dict, create, verify: bool) -> dict:
    """Never replace a mismatched checkpoint. Verification cannot start a fit."""
    if path.is_symlink():
        raise ValueError("Linked receipt")
    if path.exists():
        rec = sealed_read(path)
        if rec["anchor"] != anchor:
            raise ValueError("Different training assignment")
        return rec
    if verify:
        raise ValueError("Missing training checkpoint")
    return ids.write(path, plain({"anchor": anchor, "fit": create()}))


def _commit(path: Path, value: dict, verify: bool) -> dict:
    """Check existing seals without creating missing artifacts in verify mode."""
    value = plain(value)
    if verify:
        if not path.is_file():
            raise ValueError(f"Missing prerequisite {path.name}")
        return ids.read(path, ids.content_hash(value))
    return ids.write(path, value)


def compare(
    folder: Path,
    task: dict,
    case: study.Case,
    job: dict,
    records: dict,
    plan: str,
    verify: bool,
) -> dict:
    """Preserve original starts and objectives even when one side is ineligible."""
    table = {}
    observed = task["controls"]
    for name, design in task["slots"].items():
        option = job["options"][name]
        free = records[name]
        if free["option"] != option:
            raise ValueError("Different design")
        pairs = job["contrasts"] if option["focus"] else []
        baseline = review.assess(case, observed, name, free, pairs, None)
        rule, status = review.restriction(case, observed, option)
        if status != design["restriction"]:
            raise ValueError("Changed stationary eligibility")
        anchor = {
            "case": case.key,
            "slot": name,
            "plan": plan,
            "original": free[ids.DIGEST],
        }
        fixed = None
        fit_pin = None
        if rule is not None:
            estimate = partial(
                fitting.attempt, case.brief, case.data, option, pairs, rule
            )

            saved = _checkpoint(folder / f"{name}.json", anchor, estimate, verify)
            if saved["fit"]["option"] != option:
                raise ValueError("Changed readout")
            fit_pin = saved[ids.DIGEST]
            fixed = review.assess(case, observed, name, saved["fit"], pairs, rule)
        table[name] = _commit(
            folder / f"{name}-review.json",
            {
                "anchor": anchor,
                "design": design,
                "fit": fit_pin,
                "free": baseline,
                "fixed": fixed,
            },
            verify,
        )
    return {
        "controls": observed,
        "readouts": len({s["equation"] for s in task["slots"].values()}),
        "reviews": {k: v[ids.DIGEST] for k, v in table.items()},
        **review.summarize(table),
    }


def run(folder: Path, cases: dict, book: dict, action: str) -> str:
    """Plan first, fit at most once per slot, and independently replay on verify."""
    if action not in ("plan", "fit", "verify"):
        raise ValueError("Unknown study phase")
    with _lock(folder):
        signature = method()
        tasks = roster(cases, book)
        design = _commit(
            folder / "plan.json",
            {"method": signature, "tasks": tasks},
            action != "plan",
        )
        pin = design[ids.DIGEST]
        if action == "plan":
            return pin
        comparisons = {}
        for key, task in tasks.items():
            comparisons[key] = compare(
                folder / "slots" / key,
                task,
                cases[key],
                *book[key],
                pin,
                action == "verify",
            )
            print(key, len(task["slots"]), "readout slots", flush=True)
        if signature != method():
            raise ValueError("Implementation changed during comparison")
        report = _commit(
            folder / "summary.json",
            {"plan": pin, "tasks": comparisons},
            action == "verify",
        )
        return report[ids.DIGEST]


def main() -> None:
    """Load only the pinned public and training objects through the study API."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "fit", "verify"))
    arg = parser.parse_args()
    base = ids.PROJECT / "output"
    root = base / "process-evidence-20261226"
    ids.read(root / "processes.json", PUBLIC)
    ids.read(root / "training" / "manifest.json", FITS)
    cases = study.enroll(base, root, PUBLIC)
    book = study.load_fits(root, cases, FITS, PUBLIC)
    print(arg.action, run(base / FOLDER, cases, book, arg.action))
