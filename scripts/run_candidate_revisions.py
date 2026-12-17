"""Rehearse one revision round from a sealed, training-only candidate fit campaign."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import decay_refit, indirect_refit, transfer_revision
from autoformalism.research.candidate_fitting import fit_candidate
from autoformalism.staged_topology import content_hash
from scripts import candidate_revisions as policy
from scripts import run_candidate_fitting as parents
from scripts.run_public_cstr_discovery import checkpoint

PROTOCOL = "candidate-revisions-1"


def load_parents(source: Path) -> tuple[dict, dict]:
    """Verify the parent software, settings, input data and each individual fit."""
    plan = sealed_read(source / "plan.json")
    if any(plan[k] != v for k, v in parents._identity().items()):
        raise ValueError("Rebuild the parent run on this source and runtime")
    summary = sealed_read(source / "summary.json")
    if summary["plan"] != plan["artifact_sha256"] or not summary["training_only"]:
        raise ValueError("Parent training summary differs")
    cases = {}
    for task in plan["tasks"]:
        if task not in parents.fitting_intake.TASKS:
            raise ValueError("Unknown intake")
        packet = sealed_read(source / f"{task}-input.json")
        if packet["artifact_sha256"] != plan["intake"][task]:
            raise ValueError("Different parent input")
        for i, spec in enumerate(packet["candidates"]):
            name = f"{task}-{i:02}"
            record = sealed_read(source / f"{name}.json")
            if record["upstream"] != content_hash([summary["plan"], task, i, spec]):
                raise ValueError("Different parent candidate")
            result = record["result"]
            if any(result[k] != v for k, v in plan["settings"].items()):
                raise ValueError("Fitting settings differ")
            cases[name] = (packet, spec, result, record["artifact_sha256"])
    if [r["id"] for r in summary["rows"]] != list(cases):
        raise ValueError("Incomplete parent list")
    return plan, cases


def identity(plan: dict, cases: dict) -> dict:
    """Protect all fit records, including graphs that receive no additional fit."""
    return {
        "protocol": PROTOCOL,
        "transfer_protocol": transfer_revision.PROTOCOL,
        "structural_error_protocol": parents.structural_error.PROTOCOL,
        "upstream": plan["artifact_sha256"],
        "parents": {name: case[-1] for name, case in cases.items()},
        "code": [
            content_hash(Path(p).read_text()) for p in (__file__, policy.__file__)
        ],
        "settings": plan["settings"],
        "training_only": True,
    }


def _fit(job: tuple) -> dict:
    root, name, key, packet, spec, settings = job
    result = checkpoint(
        root,
        name,
        key,
        partial(fit_candidate, packet["contract"], spec, packet["train"], **settings),
    )
    print(name, result["decision"]["action"], result["nmse"], flush=True)
    return {
        "id": name,
        "candidate_sha256": content_hash(spec),
        "result_sha256": content_hash(result),
        "nmse": result["nmse"],
        "action": result["decision"]["action"],
        "structural_error": parents.structural_summary(result),
        "calls": result["search_calls"],
        "sensitivity_calls": (result["information"] or {}).get("calls", 0),
    }


def _transfer(root, name, upstream, compute):
    """Compute once, or require a sealed matching record when scoring."""
    key = content_hash([transfer_revision.PROTOCOL, upstream])
    if compute is None:
        record = sealed_read(root / f"{name}.json")
        if record["upstream"] != key:
            raise ValueError("Transfer revision receipt mismatch")
        result = record["result"]
    else:
        result = checkpoint(root, name, key, compute)
    return transfer_revision.summary(result)


def parent_transfer(root, name, upstream, packet, spec, parent, *, scoring=False):
    """Review ordinary fitted systems without requiring a previous timing edit."""
    fit = parent["fit"]
    if (
        not fit
        or not parent.get("numerical_agreement")
        or parent["decision"]["action"]
        not in {"review_equations", "review_input", "retain"}
        or len(packet["contract"]["targets"]) < 2
    ):
        return None

    def compute():
        c, train = packet["contract"], packet["train"]
        e = indirect_refit._engine(c, spec, train, fit["rk4_substeps"])
        report, curves = decay_refit.replay(e, fit)
        if curves != parent["curves"]:
            raise ValueError("Different parent transfer replay")
        return transfer_revision.run(c, spec, train, fit["parameters"], [report])

    return _transfer(
        root / "transfer",
        name,
        content_hash([upstream, parent]),
        None if scoring else compute,
    )


def indirect_summary(root, name, packet, spec, timing, record, *, scoring=False):
    """Supply the same general transfer check with a settled mediated fit."""
    result = indirect_refit.summary(record)
    if (result.get("feedback") or {}).get("action") != "investigate_delayed_transfer":
        return result
    path = record["edit"]
    attempts = [t for t in record["trials"] if t["arm"] == "amplitude_joint"]
    if len(attempts) != 2 or not all(
        t["search"].get("terminal_matches")
        and t.get("area_preserved")
        and t["path"]["passed"]
        and not t["reasons"]
        for t in attempts
    ):
        return result
    a, b = [t["response"][path["downstream"]] for t in attempts]
    if any(abs(a[k] - b[k]) > 1e-4 for k in ("peak", "waveform")):
        return result

    def compute():
        c, train = packet["contract"], packet["train"]
        anchors = indirect_refit._references(c, spec, train, timing)
        review = transfer_revision.run(
            c, path["spec"], train, attempts[0]["fit"]["parameters"], anchors
        )
        if review["paths"] and review["curves_sha256"] != attempts[0]["curves_sha256"]:
            raise ValueError("Different mediated transfer replay")
        return review

    result["transfer"] = _transfer(
        root / "mediated-transfer",
        name,
        result["result_sha256"],
        None if scoring else compute,
    )
    return result


def check_indirect(root, name, upstream, packet, spec, timing):
    """Keep a separate receipt for the optional delayed-path challenge."""
    digest = content_hash(timing)
    record = checkpoint(
        root / "indirect",
        name,
        content_hash([upstream, digest]),
        partial(indirect_refit.run, packet["contract"], spec, packet["train"], timing),
    )
    if record["timing_sha256"] != digest:
        raise ValueError("Changed timing trial")
    return indirect_summary(root, name, packet, spec, timing, record)


def run(source: Path, root: Path, workers: int = 1) -> dict:
    """Freeze all nominations before spending any child fit budget."""
    if workers < 1 or source.resolve() == root.resolve():
        raise ValueError("Use a distinct destination and at least one worker")
    with _lock(root):
        plan, cases = load_parents(source)
        manifest = sealed_write(root / "plan.json", identity(plan, cases))
        menu = {}
        for name, (packet, spec, result, _) in cases.items():
            menu[name] = checkpoint(
                root / "menu",
                name,
                manifest["artifact_sha256"],
                partial(
                    policy.propose, packet["contract"], spec, packet["train"], result
                ),
            )
        frozen = sealed_write(
            root / "menu.json",
            {
                "plan": manifest["artifact_sha256"],
                "records": {name: content_hash(v) for name, v in menu.items()},
            },
        )
        jobs = []
        timing = {}
        transfer = {}
        for name, step in menu.items():
            packet, spec, parent, _ = cases[name]
            audit = parent_transfer(
                root, name, frozen["artifact_sha256"], packet, spec, parent
            )
            if audit is not None:
                transfer[name] = audit
            if step.get("decay_trial"):
                test = checkpoint(
                    root / "timing",
                    name,
                    frozen["artifact_sha256"],
                    partial(
                        decay_refit.run,
                        packet["contract"],
                        spec,
                        packet["train"],
                        parent["fit"],
                    ),
                )
                if test["diagnostic"] != parent["feedback"]["shared_decay"]:
                    raise ValueError("Timing evidence changed during replay")
                timing[name] = decay_refit.summary(test)
                if test["status"] == "review_child":
                    timing[name]["indirect"] = check_indirect(
                        root, name, frozen["artifact_sha256"], packet, spec, test
                    )
            for option in step["proposals"]:
                label = name + "-" + option["name"]
                key = content_hash([frozen["artifact_sha256"], label, option["spec"]])
                jobs.append(
                    (
                        root / "fits",
                        label,
                        key,
                        cases[name][0],
                        option["spec"],
                        plan["settings"],
                    )
                )
        if workers == 1:
            rows = list(map(_fit, jobs))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(_fit, jobs))
        if any(manifest[k] != v for k, v in identity(*load_parents(source)).items()):
            raise ValueError("Changed upstream during revision")
        return sealed_write(
            root / "summary.json",
            {
                "menu": frozen["artifact_sha256"],
                "rows": rows,
                "timing": timing,
                "transfer": transfer,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
