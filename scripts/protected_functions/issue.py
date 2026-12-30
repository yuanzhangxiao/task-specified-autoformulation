"""Issue training-locked versions on schedule-only packets. Never open outcomes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import deploy
from scripts.model_discovery import forecast
from scripts.scratch_transfer import issue, paired, registry, study, training
from scripts.verification_feedback import revise

from . import arms, enrollment


def load_lock(panel: Path, reference: Path, root: Path, pin: str):
    lock = p.load(root / "training/lock.json", pin)
    prior, jobs = enrollment.parents(panel, reference, lock["base"])
    if (
        lock["method"] != enrollment.version()
        or lock["arms"] != enrollment.registered()
        or lock["manifest"] != prior["manifest"]
        or set(lock["jobs"]) != set(prior["jobs"])
        or lock["enrollment"] != prior["enrollment"]
    ):
        raise ValueError("Changed identities in the training lock")
    for j in jobs:
        old = prior["jobs"][j.name]
        new = lock["jobs"][j.name]
        models = old["models"].copy()
        if j.rep is None:
            if new["extension"] is not None:
                raise ValueError("Changed the original deterministic controls")
        else:
            item = new["extension"]
            if set(item["models"]) != {f"{key}.s{j.rep}" for key in arms.ADDITIONAL}:
                raise ValueError("Different registered intervention set")
            models.update(item["models"])
        if new["models"] != models or new["original"] != old["receipt"]:
            raise ValueError("Lost original or extended model identity")
    return lock, prior, jobs


def _extension(t, j, root, record, arm, pin, question, dest, verify):
    key = arm.split(".")[0]
    folder = root / "fits" / j.name
    model = p.load(folder / "models" / (key + ".json"), pin)
    choice = record["decisions"][key]
    if (
        model["arm"] != arm
        or model["inputs"] != j.commitment
        or model["packet"] != j.packet.name
        or model["result"] != p.digest(record)
        or any(model[f] != choice[f] for f in ("selected", "supported"))
    ):
        raise ValueError("Changed deployment evidence")
    slots = forecast.validate(t.brief, j.packet.name, question)
    answers = {
        s: {
            "design": ids.content_hash(slots[s]),
            "forecast": deploy.answer(t, model, slots[s]),
        }
        for s in sorted(slots, reverse=verify)
    }
    receipt = revise.record(
        dest,
        "forecasts",
        {
            "model": pin,
            "questions": ids.content_hash(question),
            "responses": answers,
            "runtime": ids.sha(Path(deploy.__file__)),
        },
        verify,
    )
    return receipt, model["selected"]


def _one(
    j: paired.Job, prior: dict, item: dict, path: Path, root: Path, verify: bool
) -> list:
    _, library, _ = enrollment.original(j, prior)
    old = training.arm_names(j.rep)
    modes = dict(zip(old, ("frozen", "library", "successor")[: len(old)], strict=True))
    target = root / "issued"
    t, _ = forecast.model(j.packet, j.home / "frozen", item["models"][old[0]])
    question = p.read(path)
    records = []
    comparable = {}
    ext = item["extension"]
    if ext:
        record = p.load(root / "fits" / j.name / "result.json", ext["result"])
        if record["library"] != library[ids.DIGEST]:
            raise ValueError("Changed parent of extension")
    for arm in sorted(item["models"], reverse=verify):
        pin = item["models"][arm]
        dest = target / j.case / arm
        mode = modes.get(arm)
        if mode == "frozen":
            receipt = forecast.run(
                j.packet, j.home / mode, pin, path, dest, verify=verify
            )
        elif mode:
            parent = j.home / mode
            receipt = deploy.forecast_command(
                SimpleNamespace(
                    packet=j.packet,
                    root=parent,
                    pin=pin,
                    schedules=path,
                    dest=dest,
                    verify=verify,
                )
            )["forecasts"]
            selected = ids.read(parent / "result.json", pin)["selected"]
        else:
            receipt, selected = _extension(
                t, j, root, record, arm, pin, question, dest, verify
            )
        filename = dest / "forecasts.json"
        value = ids.read(filename, receipt)
        issue._check(t.brief, question, value, pin)
        if mode != "frozen":
            comparable[arm] = issue._matched(selected, value["responses"])
        records.append(
            {
                "id": j.case,
                "arm": arm,
                "path": filename.relative_to(target).as_posix(),
                "sha256": ids.sha(filename),
            }
        )
    if ext:
        for key, d in record["decisions"].items():
            if not d["changed"] and comparable[f"{key}.s{j.rep}"] != comparable[old[1]]:
                raise ValueError("Changed forecasts without replacing the incumbent")
        if not library["gate"]["ask"] and comparable[old[1]] != comparable[old[2]]:
            raise ValueError("Changed earlier decisions on an ordinary decline")
    return records


def _same_reference(reference: Path, pin: str, body: dict) -> None:
    """When replaying an already disclosed panel require every old hash exactly."""
    path = reference / "issued/lock.json"
    if ids.sha(path) != pin:
        raise ValueError("Wrong previous submission pin")
    ref = p.read(path)
    subset = [r for r in body["records"] if r["arm"] in registry.ARMS]
    if ref != body | {"arms": list(registry.ARMS), "records": subset}:
        raise ValueError("Different forecasts for an existing arm")


def run(
    panel: Path,
    reference: Path,
    root: Path,
    pin: str,
    workers: int,
    *,
    verify=False,
    previous_issue: str | None = None,
):
    lock, prior, jobs = load_lock(panel, reference, root, pin)
    paths = {}
    for case, item in registry.cases(panel, lock["manifest"]).items():
        path = panel / item["schedules"]
        if (
            path.resolve() != panel.resolve() / item["schedules"]
            or ids.sha(path) != item["sha256"]["schedules"]
        ):
            raise ValueError("Changed schedule")
        paths[case] = path
    if verify:
        jobs.reverse()
    raw = study.run_jobs(
        _one,
        jobs,
        lambda j: (
            prior["jobs"][j.name],
            lock["jobs"][j.name],
            paths[j.case],
            root,
            verify,
        ),
        workers,
    )
    records = sorted(
        (r for v in raw.values() for r in v), key=lambda r: (r["id"], r["arm"])
    )
    if [(r["id"], r["arm"]) for r in records] != sorted(
        (k, a) for k in paths for a in lock["arms"]
    ):
        raise ValueError("Incomplete forecast roster")
    body = {
        "version": 1,
        "arms": lock["arms"],
        "manifest_sha256": lock["manifest"],
        "records": records,
    }
    if previous_issue:
        _same_reference(reference, previous_issue, body)
    folder = root / "issued"
    receipt = p.save(
        folder / "submission.json",
        {
            "training": pin,
            "runtime": ids.sha(Path(__file__)),
            "repeat": previous_issue,
            "submission": body,
        },
        verify=verify,
    )
    return {
        "records": len(records),
        "receipt": receipt,
        "lock_sha256": issue._plain(folder / "lock.json", body) if verify else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("panel", "reference", "root"):
        parser.add_argument(key, type=Path)
    parser.add_argument("training")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--previous-issue")
    a = parser.parse_args()
    print(
        json.dumps(
            run(
                a.panel,
                a.reference,
                a.root,
                a.training,
                a.workers,
                verify=a.verify,
                previous_issue=a.previous_issue,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
