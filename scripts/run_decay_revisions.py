"""Run one training-only timing challenge on frozen candidates and recoveries."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import candidate_recovery, decay_conflict, decay_refit
from autoformalism.staged_topology import content_hash
from scripts import run_candidate_revisions, run_public_cstr_discovery
from scripts import run_structural_error_audit as history


def _load(source: Path, revisions: Path, recovery: Path | None):
    identity, cases = history._load(source, revisions)
    jobs = {}
    for label, case in cases.items():
        folder = source if case.parent is None else revisions / "fits"
        saved = sealed_read(folder / f"{label}.json")
        if saved["artifact_sha256"] != case.receipt:
            raise ValueError("Changed candidate")
        jobs[label] = (case, saved["result"], ())
    if recovery is not None:
        plan = sealed_read(recovery / "plan.json")
        summary = sealed_read(recovery / "summary.json")
        if (
            plan["protocol"] != candidate_recovery.PROTOCOL
            or plan["source_summary"] != identity["parents"]
            or summary["plan"] != plan["artifact_sha256"]
            or summary["training_only"] is not True
            or [row["id"] for row in summary["rows"]] != plan["labels"]
            or len(set(plan["labels"])) != len(summary["rows"])
        ):
            raise ValueError("Changed recovery plan")
        identity["recovery"] = summary["artifact_sha256"]
        for row in summary["rows"]:
            label = row["id"]
            case = cases[label]
            if case.parent is not None or plan["inputs"][label] != case.receipt:
                raise ValueError("Changed recovery parent")
            file = sealed_read(recovery / f"{label}.json")
            pin = jobs[label][1]["input_sha256"]
            record = file["result"]
            if (
                file["artifact_sha256"] != row["result"]
                or file["upstream"] != content_hash([summary["plan"], label, pin])
                or record["protocol"] != candidate_recovery.PROTOCOL
                or record["training_only"] is not True
                or record["input_sha256"] != pin
            ):
                raise ValueError("Changed recovery receipt")
            jobs["recovery-" + label] = (case, record, (record["before"]["fit"],))
    return {
        "protocol": "automatic-timing-review-1",
        "training_only": True,
        "audit": identity,
        "src": _source_identity(),
        "runtime": _runtime(),
        "scripts": content_hash(
            [
                Path(p).read_text()
                for p in (
                    __file__,
                    run_candidate_revisions.__file__,
                    history.__file__,
                    run_public_cstr_discovery.__file__,
                )
            ]
        ),
    }, jobs


def review(case, record: dict, protections: tuple) -> dict:
    """Inspect every family, replay eligible fits, and preserve earlier receipts."""
    contract, train = case.packet["contract"], case.packet["train"]
    blocks = decay_conflict.inventory(contract, case.spec)
    if not blocks or record["fit"] is None:
        return {
            "training_only": True,
            "promoted": False,
            "status": "unfitted" if record["fit"] is None else "unsupported",
            "diagnostic": {"blocks": blocks},
        }
    return decay_refit.run(
        contract, case.spec, train, record["fit"], protections=protections
    )


def run(
    source: Path, revisions: Path, root: Path, recovery: Path | None = None
) -> dict:
    """Resume only with identical training receipts, code and numerical runtime."""
    for path in (source, revisions, recovery):
        if path is not None and (
            path.resolve().is_relative_to(root.resolve())
            or root.resolve().is_relative_to(path.resolve())
        ):
            raise ValueError("Separate timing review destination required")
    with _lock(root):
        identity, jobs = _load(source, revisions, recovery)
        plan = sealed_write(root / "plan.json", identity)
        rows = []
        for label, args in jobs.items():
            key = content_hash([plan["artifact_sha256"], label])
            result = run_public_cstr_discovery.checkpoint(
                root / "records", label, key, lambda args=args: review(*args)
            )
            row = decay_refit.summary(result)
            if result["status"] == "review_child":
                case = args[0]
                row["indirect"] = run_candidate_revisions.check_indirect(
                    root, label, key, case.packet, case.spec, result
                )
            print(label, row["status"], row["time_constant"], flush=True)
            rows.append({"id": label, **row})
        if identity != _load(source, revisions, recovery)[0]:
            raise ValueError("Changed inputs or code")
        return sealed_write(
            root / "summary.json",
            {"plan": plan["artifact_sha256"], "rows": rows, "training_only": True},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "revisions", "root", "recovery"):
        parser.add_argument("--" + name, type=Path, required=name != "recovery")
    print(run(**vars(parser.parse_args()))["artifact_sha256"])
