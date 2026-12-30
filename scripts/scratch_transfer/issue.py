"""Apply the locked training choices to committed schedules and verify in reverse."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import deploy
from scripts.joint_construction import deploy as checks
from scripts.model_discovery import forecast
from scripts.scratch_transfer import paired, registry, study, training


def _check(b, question: dict, record: dict, pin: str) -> None:
    """Require all public roles, on-grid domains and the normal fallback semantics."""
    if record["model"] != pin or record["questions"] != ids.content_hash(question):
        raise ValueError("Uncommitted method or question")
    slots = forecast.validate(b, question["packet"], question)
    ids.exact(record["responses"], set(slots))
    for slot, q in slots.items():
        result = record["responses"][slot]
        answer = result["forecast"]
        curve = answer["curve"]
        fallback = curve["fallback"]
        if (
            result["design"] != ids.content_hash(q)
            or curve["time"] != q["time"]
            or checks.check(b, q, curve["targets"])
            or any(curve["targets"][k][0] != v for k, v in q["initial"].items())
            or type(fallback) is not bool
            or type(answer["supported"]) is not bool
            or bool(answer["issues"]) != fallback
            or answer["served"] != ("persistence" if fallback else answer["selected"])
            or (
                fallback
                and (answer["supported"] or curve["targets"] != checks.constant(q, b))
            )
        ):
            raise ValueError("Invalid curve, domain, support or fallback")


def _matched(selected: dict | None, responses: dict) -> bytes:
    """Validate each selection hash before comparing the numerical forecasts.

    The deployed hash includes the mode-specific receipt for a fitted slot.
    Keep every other model field and every non-identity field of each answer.
    """
    own = "none" if selected is None else "fit-" + ids.content_hash(selected)
    model = (
        None
        if selected is None
        else {k: v for k, v in selected.items() if k != "receipt"}
    )
    comparable = {}
    for slot, row in responses.items():
        f = row["forecast"]
        fallback = f["curve"]["fallback"]
        if f["selected"] != own or f["served"] != ("persistence" if fallback else own):
            raise ValueError("Issued identifier differs from committed fit")
        comparable[slot] = row | {
            "forecast": {k: v for k, v in f.items() if k not in ("selected", "served")}
        }
    return p.encode({"selection": model, "responses": comparable})


def _one(j: paired.Job, item: dict, path: Path, verify: bool) -> list[dict]:
    record = p.load(j.home / "done.json", item["receipt"])
    if record["models"] != item["models"] or set(item["models"]) != set(
        training.arm_names(j.rep)
    ):
        raise ValueError("Lost training choices")
    _, actions = paired.cached(j, record["source"])
    arms = training.arm_names(j.rep)
    modes = list(
        zip(arms, ("frozen", "library", "successor")[: len(arms)], strict=True)
    )
    graph = j.home / "frozen"
    t, _ = forecast.model(j.packet, graph, item["models"][arms[0]])
    question = p.read(path)
    root = j.root / "issued"
    rows = []
    answers = {}
    for arm, mode in reversed(modes) if verify else modes:
        dest = root / j.case / arm
        pin = item["models"][arm]
        parent = j.home / mode
        if mode == "frozen":
            receipt = forecast.run(j.packet, parent, pin, path, dest, verify=verify)
        else:
            args = SimpleNamespace(
                packet=j.packet,
                root=parent,
                pin=pin,
                schedules=path,
                dest=dest,
                verify=verify,
            )
            receipt = deploy.forecast_command(args)["forecasts"]
        filename = dest / "forecasts.json"
        value = ids.read(filename, receipt)
        _check(t.brief, question, value, pin)
        if mode != "frozen":
            selected = ids.read(parent / "result.json", pin)["selected"]
            answers[mode] = _matched(selected, value["responses"])
        rows.append(
            {
                "id": j.case,
                "arm": arm,
                "path": filename.relative_to(root).as_posix(),
                "sha256": ids.sha(filename),
            }
        )
    if (
        j.rep is not None
        and not actions["library"]["result"]["would_ask"]
        and answers["library"] != answers["successor"]
    ):
        raise ValueError("Different forecasts without a conditional invitation")
    return rows


def _plain(path: Path, value: dict) -> str:
    """Expose the custodian's original v1 schema after verifying all forecasts."""
    payload = p.encode(value) + b"\n"
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
            with contextlib.suppress(FileExistsError):
                os.link(tmp.name, path)
    if path.is_symlink() or path.read_bytes() != payload:
        raise ValueError("Changed submission")
    return ids.sha(path)


def run(
    base: Path, root: Path, pin: str, workers: int, *, verify: bool = False
) -> dict:
    """Release one roster including every fallback, without reading truth."""
    lock = p.load(root / "training/lock.json", pin)
    entry, jobs = study.schedule(base, root, lock["enrollment"])
    if (
        entry["manifest"] != lock["manifest"]
        or lock["arms"] != list(registry.ARMS)
        or set(lock["jobs"]) != {j.name for j in jobs}
    ):
        raise ValueError("Broken training lock")
    paths = {}
    for case, item in registry.cases(base, lock["manifest"]).items():
        path = base / item["schedules"]
        if (
            path.resolve() != base.resolve() / item["schedules"]
            or ids.sha(path) != item["sha256"]["schedules"]
        ):
            raise ValueError("Changed schedule")
        paths[case] = path
    if verify:
        jobs.reverse()
    records = study.run_jobs(
        _one, jobs, lambda j: (lock["jobs"][j.name], paths[j.case], verify), workers
    )
    rows = sorted(
        [r for rs in records.values() for r in rs], key=lambda r: (r["id"], r["arm"])
    )
    if [(r["id"], r["arm"]) for r in rows] != sorted(
        (k, a) for k in paths for a in registry.ARMS
    ):
        raise ValueError("Missing forecast")
    dest = root / "issued"
    body = {
        "version": 1,
        "manifest_sha256": entry["manifest"],
        "arms": lock["arms"],
        "records": rows,
    }
    binding = p.save(
        dest / "submission.json",
        {"training": pin, "code": ids.sha(Path(__file__)), "submission": body},
        verify=verify,
    )
    return {
        "records": len(rows),
        "receipt": binding,
        "lock_sha256": _plain(dest / "lock.json", body) if verify else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("panel", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("training")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.panel, args.root, args.training, args.workers, verify=args.verify),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
