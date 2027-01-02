"""Authorize the independent supplement only after the separate training lock."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.graph_completion import study
from scripts.information_revision import upstream
from scripts.model_discovery import inputs
from scripts.scratch_transfer import issue, registry

from . import choose, forecast, method, panel

PANELS = ("dev", "fresh", "transfer")
BATCHES = ("independent",)
DESIGN = "0f355924044c7b3c6b2dbe3a045ec6dc0cfbb7194d555bc182ea049810c05e52"
REGISTRATION = "563092022c7904ed6cbcb5920f7358697df26f175298ddcc890ede38d1b57be0"
PRECOMMIT = "97807da3b595677e12b758da1d681ce4de286e291314b22f960d9250caec5ac6"
PRIOR = {
    "dev": "f3830057a6362c2e39361843cf5ed7471f94972eba732396b0f2bf31fd828a76",
    "fresh": "2ec845262cc4a387be09c00b7cd4bdcc5b44ce4542a987de544160eb0d0d43e6",
    "transfer": "e6cf46d7eae5e55f31205e88e26f2a7fcf2d0c2b1b5aade962da93be5061bab0",
}


def training(base: Path, *, verify=False):
    """Bind all training locks, replay summaries and all selected services."""
    code = method.version()
    records = {}
    for tag in PANELS:
        original = p.read(base / (tag + "-fit.json"))
        replay = p.read(base / (tag + "-replay.json"))
        if original["reverse"] or replay != original | {"reverse": True}:
            raise ValueError("Different training replays")
        root = base / tag
        path = root / "training/lock.json"
        lock = p.load(path, original["artifact"])
        plan = p.load(root / "plan.json", lock["plan"])
        if (
            original["code"] != p.digest(code)
            or lock["method"] != p.digest(code)
            or plan["method"] != code
            or plan["training"] != PRIOR[tag]
            or p.sha(path) != original["sha256"]
            or lock["arms"] != panel.labels(plan["repetitions"])
            or len(lock["jobs"]) != original["jobs"]
            or set(lock["jobs"]) != set(plan["assignments"])
        ):
            raise ValueError("Changed methods or training scope")
        for job, item in lock["jobs"].items():
            folder = root / "jobs" / job
            case = p.load(folder / "case.json", item["decision"])
            table = panel.release(folder, case, job.split("/")[1])
            if p.sha(folder / "case.json") != item["raw"] or item | table != item:
                raise ValueError("Different decision")
            if case["previous"] != plan["assignments"][job]["older"] or bool(
                case["completion"]["derived"]
            ) != (case["models"][choose.PRIMARY] != case["models"][choose.POOL]):
                raise ValueError("Different provenance or terminal change")
            for arm in choose.ARMS:
                changed = case["models"][arm] != case["models"][choose.COPIED[0]]
                if changed != bool(case["completion"]["winners"][arm]):
                    raise ValueError("Undisclosed change")
                if (
                    changed
                    and not upstream.model(folder, case, arm)["selected"]["boundary"][
                        "verified"
                    ]
                ):
                    raise ValueError("Unverified promotion")
        records[tag] = {k: original[k] for k in ("artifact", "sha256")}
    if len({r["artifact"] for r in records.values()}) != len(PANELS):
        raise ValueError("Repeated training panel")
    receipt = {
        "action": "release-inputs",
        "training": records,
        "protocol": code["protocol"]["PLAN"],
        "replayed": True,
        "method": p.digest(code),
        "roster": sorted(choose.ARMS),
    }
    return p.save(base / "release-inputs.json", receipt, verify=verify)


def authorized(base, custody, sha):
    source = custody / "schedules-release.json"
    if (
        not registry.HEX.fullmatch(sha)
        or p.sha(source) != sha
        or base.resolve() == custody.resolve()
    ):
        raise ValueError("Different release")
    auth = p.load(base / "release-inputs.json", training(base, verify=True))
    release = p.read(source)
    if (
        p.sha(source) != sha
        or release.get("phase") != "schedules"
        or release["method"] != auth["method"]
        or release["protocol"] != auth["protocol"]
        or release["design"] != DESIGN
        or release["registration"] != REGISTRATION
        or release["precommit"] != PRECOMMIT
        or set(release["panels"]) != set(PANELS)
    ):
        raise ValueError("Incorrect authority")
    for name, section in release["panels"].items():
        if (
            set(section["batches"]) != set(BATCHES)
            or section["training"] != auth["training"][name]
        ):
            raise ValueError("Foreign schedules")
    return release


def _issue(args):
    (
        packet,
        request,
        public,
        root,
        job,
        meta,
        identity,
        info,
        entry,
        runtime,
        wave_id,
        verify,
    ) = args
    system, rep = job.split("/")
    home = root / "jobs" / job
    case = p.load(home / "case.json", meta["decision"])
    trace = panel.release(home, case, rep)
    source = public / info["schedules"]
    if (
        trace | meta != meta
        or case["inputs"] != identity
        or identity != registry.packet_identity(public, info)
        or source.resolve() != public.resolve() / info["schedules"]
        or p.sha(source) != info["sha256"]["schedules"]
    ):
        raise ValueError("Wrong model or new schedules")
    questions = p.read(source)
    items = questions["batch"]
    if (
        set(questions) != {"batch", "packet"}
        or questions["packet"] != packet.name
        or sorted(r["slot"] for r in items) != ["0", "1", "2", "3"]
        or entry
        != {
            "questions": ids.content_hash(questions),
            "designs": {r["slot"]: ids.content_hash(r["schedule"]) for r in items},
        }
    ):
        raise ValueError("Incomplete or changed schedule set")
    data = inputs.load(packet, request)
    if data.identity != identity or data.records:
        raise ValueError("Altered input packet")
    files = []
    logs = {}
    for policy_id in sorted(choose.ARMS, reverse=verify):
        label = policy_id + "." + rep
        route = upstream.model(home, case, policy_id)
        responses, failed = forecast.batch(
            data.data, packet.name, route, questions, reverse=verify
        )
        key = meta["models"][label]
        path = root / wave_id / "issued" / system / label / "forecasts.json"
        ref = p.save(
            path,
            {
                "model": key,
                "questions": entry["questions"],
                "responses": responses,
                "runtime": runtime,
            },
            verify=verify,
        )
        logs[label] = p.save(
            root / wave_id / "service" / system / (label + ".json"),
            {"forecast": ref, "model": key, "rejected": failed},
            verify=verify,
        )
        files.append(
            {
                "id": system,
                "arm": label,
                "path": path.relative_to(root / wave_id / "issued").as_posix(),
                "sha256": p.sha(path),
            }
        )
    if (
        p.sha(source) != info["sha256"]["schedules"]
        or inputs.fingerprint(packet, request) != identity
    ):
        raise ValueError("Changed during prediction")
    return job, files, logs


def batch(base, custody, sha, tag, section, wave_id, workers, verify):
    root = base / tag
    dest = root / wave_id / "issued"
    public = custody / tag / wave_id
    pin = section["training"]["artifact"]
    lock = p.load(root / "training/lock.json", pin)
    plan = p.load(root / "plan.json", lock["plan"])
    wave = section["batches"][wave_id]
    manifest = wave["manifest"]
    cases = registry.cases(public, manifest)
    if (
        set(cases) != set(wave["records"])
        or plan["packets"] != {k: study.assignment(q) for k, q in cases.items()}
        or lock["arms"] != section["arms"]
        or manifest == lock["manifest"]
        or lock["manifest"] != section["manifest"]
    ):
        raise ValueError("Different roster")
    reg = p.save(
        dest / "registration.json",
        {
            "training": pin,
            "source": p.sha(root / "training/lock.json"),
            "release": sha,
            "method": lock["method"],
            "manifest": manifest,
            "panel": tag,
            "batch": wave_id,
            "training_manifest": lock["manifest"],
        },
        verify=verify,
    )
    tasks = []
    for job in sorted(lock["jobs"], reverse=verify):
        system = job.split("/")[0]
        info = cases[system]
        tasks.append(
            (
                *registry.public_paths(public, info),
                public,
                root,
                job,
                lock["jobs"][job],
                plan["assignments"][job]["input"],
                info,
                wave["records"][system],
                lock["method"],
                wave_id,
                verify,
            )
        )
    if workers == 1:
        done = list(map(_issue, tasks))
    else:
        with ProcessPoolExecutor(workers) as pool:
            done = list(pool.map(_issue, tasks))
    records = sorted(
        (v for _, files, _ in done for v in files), key=lambda v: (v["id"], v["arm"])
    )
    if (
        [(v["id"], v["arm"]) for v in records]
        != sorted((k, a) for k in cases for a in lock["arms"])
        or p.digest(method.version()) != lock["method"]
        or p.sha(public / "manifest.json") != manifest
        or p.sha(custody / "schedules-release.json") != sha
    ):
        raise ValueError("Release or coverage changed")
    body = {
        "version": 1,
        "manifest_sha256": manifest,
        "arms": lock["arms"],
        "records": records,
    }
    path = dest / "submission.json"
    seal = p.save(
        path,
        {
            "registration": reg,
            "training": pin,
            "submission": body,
            "logs": {k: v for k, _, v in done},
        },
        verify=verify,
    )
    return {
        "issued": issue._plain(dest / "lock.json", body) if verify else None,
        "submission": p.sha(path),
        "artifact": seal,
    }


def forecasts(base, custody, sha, *, workers=1):
    if not 1 <= workers <= 4:
        raise ValueError("Use one to four workers")
    release = authorized(base, custody, sha)
    panels = {}
    for tag in PANELS:
        panels[tag] = {}
        for wave_id in BATCHES:
            params = base, custody, sha, tag, release["panels"][tag], wave_id, workers
            first = batch(*params, False)
            rec = batch(*params, True)
            if rec != first | {"issued": rec["issued"]} or not rec["issued"]:
                raise ValueError("Different forecasts or replay")
            panels[tag][wave_id] = rec
    if authorized(base, custody, sha) != release:
        raise ValueError("Inputs changed")
    body = {
        "action": "score-once",
        "replayed": True,
        "schedules": sha,
        "panels": panels,
    }
    return issue._plain(base / "release-forecasts.json", body)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("training", "forecasts"))
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--custody", type=Path)
    parser.add_argument("--sha")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.action == "training":
        print(training(args.base))
    else:
        if not args.custody or not args.sha:
            parser.error("Need the independent release and digest")
        print(forecasts(args.base, args.custody, args.sha, workers=args.workers))


if __name__ == "__main__":
    main()
