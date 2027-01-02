"""Issue all training-locked arms after a separate, authenticated schedule release."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.information_revision import issuance as previous
from scripts.information_revision import serve, upstream
from scripts.model_discovery import fit, inputs
from scripts.scratch_transfer import issue as old
from scripts.scratch_transfer import registry

from . import method, selector, study

BATCHES = ("original", "ordinary", "stress")
PANELS = ("dev", "fresh")


def _item(args):
    public, root, item, name, training, job, assigned, batch, row, verify = args
    home = root / "jobs" / name
    system, rep = name.split("/")
    entry = p.load(home / "start.json", job["entry"])
    case = p.load(home / "case.json", job["decision"])
    packet, request = registry.public_paths(public, item)
    if (
        case["registration"] != job["entry"]
        or entry["plan"] != training["plan"]
        or entry["assignment"] != name
        or entry["input"] != assigned["input"]
        or assigned["packet"] != packet.name
        or case["inputs"] != registry.packet_identity(public, item)
        or case["inputs"] != entry["input"]
        or ids.sha(home / "case.json") != job["raw"]
        or entry["prior"] != assigned["older"]
    ):
        raise ValueError("Assignment, input or decision seal changed")
    table = study.release(home, case, rep)
    if table != {k: job[k] for k in table}:
        raise ValueError("Changed selection or reserved routes")
    source = public / item["schedules"]
    if (
        source.resolve() != public.resolve() / item["schedules"]
        or ids.sha(source) != item["sha256"]["schedules"]
    ):
        raise ValueError("Schedule receipt mismatch")
    question = p.read(source)
    if (
        set(question) != {"batch", "packet"}
        or question["packet"] != packet.name
        or sorted(r["slot"] for r in question["batch"]) != ["0", "1", "2", "3"]
    ):
        raise ValueError("Missing, duplicate or foreign schedules")
    t = inputs.load(packet, request).data
    if row != {
        "questions": ids.content_hash(question),
        "designs": {
            q["slot"]: ids.content_hash(q["schedule"]) for q in question["batch"]
        },
    }:
        raise ValueError("Different schedule identity")
    output = root / batch / "issued"
    files = []
    logs = {}
    for key in sorted(selector.ARMS, reverse=verify):
        arm = f"{key}.{rep}"
        model = upstream.model(home, case, key)
        answers, rejected = serve.batch(t, packet.name, model, question, reverse=verify)
        path = output / system / arm / "forecasts.json"
        pin = job["models"][arm]
        body = {
            "model": pin,
            "questions": ids.content_hash(question),
            "responses": answers,
            "runtime": training["method"],
        }
        receipt = p.save(path, body, verify=verify)
        logs[arm] = p.save(
            root / batch / "service" / system / (arm + ".json"),
            {"forecast": receipt, "model": pin, "rejected": rejected},
            verify=verify,
        )
        files.append(
            {
                "id": system,
                "arm": arm,
                "path": path.relative_to(output).as_posix(),
                "sha256": p.sha(path),
            }
        )
    if (
        ids.sha(source) != item["sha256"]["schedules"]
        or inputs.fingerprint(packet, request) != case["inputs"]
    ):
        raise ValueError("Design changed")
    return name, files, logs


def run(
    public, root, pin, release, release_sha, workers=1, *, panel, batch, verify=False
):
    """Replay in reverse order before publishing the unsealed v1 transport index."""
    if (
        not 1 <= workers <= 4
        or release.resolve().is_relative_to(root.resolve())
        or panel not in PANELS
        or batch not in BATCHES
    ):
        raise ValueError("Use a separate custodian release")
    fit.workspace(public, root, True, "training/lock.json")
    if (
        not registry.HEX.fullmatch(pin)
        or ids.sha(release) != release_sha
        or not previous._released(p.read(release), root, pin)
    ):
        raise ValueError("Not released for this training lock")
    training = p.load(root / "training/lock.json", pin)
    plan = p.load(root / "plan.json", training["plan"])
    coding = method.version()
    released = p.read(release)
    section = released["panels"][panel]
    if (
        released.get("phase") != "schedules"
        or set(section.get("batches", {})) != set(BATCHES)
        or section["training"]["artifact"] != pin
        or section["training"]["sha256"] != p.sha(root / "training/lock.json")
        or section["arms"] != training["arms"]
        or section["manifest"] != training["manifest"]
        or section["batches"]["original"]["manifest"] != training["manifest"]
        or released["method"] != training["method"]
        or released["protocol"] != coding["protocol"]["PLAN"]
        or training["method"] != p.digest(coding)
        or coding != plan["method"]
        or training["manifest"] != plan["manifest"]
    ):
        raise ValueError("Changed release, method or panel")
    wave = section["batches"][batch]
    manifest = wave["manifest"]
    cases = registry.cases(public, manifest)
    if (
        set(wave["records"]) != set(cases)
        or {k: study.assignment(q) for k, q in cases.items()} != plan["packets"]
        or (batch == "original") != (manifest == training["manifest"])
    ):
        raise ValueError("Inconsistent schedule registration")
    reps = plan["repetitions"]
    labels = study.labels(reps)
    names = {f"{key}/s{i}" for key in cases for i in reps}
    if (
        training["arms"] != labels
        or set(training["jobs"]) != names
        or set(plan["assignments"]) != names
    ):
        raise ValueError("Different roster")
    dest = root / batch / "issued"
    reg = p.save(
        dest / "registration.json",
        {
            "training": pin,
            "source": ids.sha(root / "training/lock.json"),
            "release": release_sha,
            "method": training["method"],
            "manifest": manifest,
            "panel": panel,
            "batch": batch,
            "training_manifest": training["manifest"],
        },
        verify=verify,
    )
    tasks = [
        (
            public,
            root,
            cases[name.split("/")[0]],
            name,
            {k: training[k] for k in ("method", "plan")},
            training["jobs"][name],
            plan["assignments"][name],
            batch,
            wave["records"][name.split("/")[0]],
            verify,
        )
        for name in sorted(names, reverse=verify)
    ]
    if workers == 1:
        done = list(map(_item, tasks))
    else:
        with ProcessPoolExecutor(workers) as pool:
            done = list(pool.map(_item, tasks))
    records = sorted(
        (f for _, files, _ in done for f in files), key=lambda d: (d["id"], d["arm"])
    )
    if (
        [(v["id"], v["arm"]) for v in records]
        != sorted((n, a) for n in cases for a in labels)
        or len({v["path"] for v in records}) != len(records)
        or p.digest(method.version()) != training["method"]
        or p.sha(release) != release_sha
        or ids.sha(public / "manifest.json") != manifest
        or p.load(root / "training/lock.json", pin) != training
    ):
        raise ValueError("Incomplete or changed submission")
    body = {
        "version": 1,
        "manifest_sha256": manifest,
        "arms": labels,
        "records": records,
    }
    seal = p.save(
        dest / "submission.json",
        {
            "registration": reg,
            "training": pin,
            "submission": body,
            "logs": {name: trace for name, _, trace in done},
        },
        verify=verify,
    )
    return {
        "receipt": seal,
        "records": len(records),
        "sha256": p.sha(dest / "submission.json"),
        "events": len(records) * 4,
        "lock_sha256": old._plain(dest / "lock.json", body) if verify else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for v in ("public", "root", "release", "release-sha", "pin"):
        parser.add_argument(
            "--" + v, required=True, type=str if v in ("release-sha", "pin") else Path
        )
    parser.add_argument("--batch", choices=BATCHES, required=True)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    print(p.encode(run(**vars(parser.parse_args()))).decode())


if __name__ == "__main__":
    main()
