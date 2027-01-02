"""Two locks for the fixed-graph control. No optimizer reads schedule bundles."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.graph_completion import study
from scripts.information_revision import upstream
from scripts.model_discovery import inputs
from scripts.scratch_transfer import issue, registry

from . import continuation as k
from . import continue_panel as method
from . import forecast

PANELS = ("dev", "fresh", "transfer")
BATCHES = ("followup",)
TRAINING = {
    "dev": "3667fa5b8b34d5b9404eb4d23fa09b80ba893301ac31f3de466d58a0d75ed426",
    "fresh": "4ccc3424cb2cc822e920fc9fb0ea7563cef5d6eeae580aead90b8d961045916d",
    "transfer": "48a0a58dc963998c95e0f841948e22cd5ddf7c404dc81ebeef0fd11deaa91bc5",
}
REGISTRATION = "90c598807f643b15d49f4ce0a7ec51f8c3d082fe99fc1546fea28cd045e39185"
PRECOMMIT = "dd5b7bd52e3b5d910ff943bccf3236dee058af7ebf682c9ed538e935a12ff798"
DESIGN = "620454ee00576002ff3ef9e0be0a9423860b23feb6df18cb768bd9d7d7288cf6"


def _check(condition):
    if not condition:
        raise ValueError("Unverified continuation or delivery")


def _lock(base, tag, code):
    first = p.read(base / (tag + "-fit.json"))
    second = p.read(base / (tag + "-replay.json"))
    root = base / tag
    path = root / "training/lock.json"
    record = p.load(path, first["artifact"])
    plan = p.load(root / "plan.json", record["plan"])
    _check(
        not first["reverse"]
        and second == first | {"reverse": True}
        and p.sha(path) == first["sha256"]
        and first["code"] == record["method"] == p.digest(code)
        and len(record["jobs"]) == first["jobs"]
        and record["arms"] == method.labels(plan["repetitions"])
        and plan["method"] == code
        and plan["training"] == TRAINING[tag]
        and set(record["jobs"]) == set(plan["assignments"])
    )
    for job, item in record["jobs"].items():
        home = root / "jobs" / job
        case = p.load(home / "case.json", item["decision"])
        prev = case["models"][k.PRIOR]
        a = case["completion"]
        _check(
            item["raw"] == p.sha(home / "case.json")
            and case["previous"] == plan["assignments"][job]["older"]
            and case["inputs"] == plan["assignments"][job]["input"]
            and item | method.release(home, case, job.split("/")[1]) == item
            and set(a["attempts"]) == (set(k.LOSSES) if a["invited"] else set())
        )
        for arm, m in case["models"].items():
            change = m != prev
            _check(
                change == bool(a["winners"][arm])
                and prev["alternatives"] == m["alternatives"]
            )
            if change:
                q = upstream.model(home, case, arm)["selected"]
                _check(
                    q["slot"] == a["winners"][arm]
                    and q["boundary"]["verified"]
                    and q["model"]
                    == upstream.model(home, case, k.PRIOR)["selected"]["model"]
                    and any(
                        not row["failures"] and row["point"] == q
                        for row in a["attempts"][arm]["endpoints"]
                    )
                )
    return {"artifact": first["artifact"], "sha256": first["sha256"]}


def training(base, *, verify=False):
    code = method.version()
    body = {
        "action": "release-inputs",
        "method": p.digest(code),
        "protocol": code["protocol"]["PLAN"],
        "roster": sorted(k.ARMS),
        "training": {name: _lock(base, name, code) for name in PANELS},
        "replayed": True,
    }
    return p.save(base / "release-inputs.json", body, verify=verify)


def authorized(base, custody, sha):
    source = custody / "schedules-release.json"
    _check(
        registry.HEX.fullmatch(sha)
        and base.resolve() != custody.resolve()
        and sha == p.sha(source)
    )
    reg = p.load(base / "release-inputs.json", training(base, verify=True))
    released = p.read(source)
    _check(
        sha == p.sha(source)
        and released["phase"] == "schedules"
        and released["design"] == DESIGN
        and released["registration"] == REGISTRATION
        and released["precommit"] == PRECOMMIT
        and released["protocol"] == reg["protocol"]
        and released["method"] == reg["method"]
        and set(released["panels"]) == set(PANELS)
    )
    for tag, item in released["panels"].items():
        _check(
            item["training"] == reg["training"][tag]
            and set(item["batches"]) == set(BATCHES)
        )
    return released


def _batch(root, public, sha, tag, section, wave, verify):
    name = wave["manifest"]
    source = section["training"]
    lock = p.load(root / "training/lock.json", source["artifact"])
    plan = p.load(root / "plan.json", lock["plan"])
    cases = registry.cases(public, name)
    _check(
        section["arms"] == lock["arms"]
        and name != lock["manifest"] == section["manifest"]
        and cases.keys() == wave["records"].keys()
        and plan["packets"] == {s: study.assignment(r) for s, r in cases.items()}
    )
    folder = root / public.name
    dest = folder / "issued"
    registration = {
        "panel": tag,
        "batch": public.name,
        "training": source["artifact"],
        "source": source["sha256"],
        "manifest": name,
        "training_manifest": lock["manifest"],
        "release": sha,
        "method": lock["method"],
    }
    pin = p.save(dest / "registration.json", registration, verify=verify)
    logs = {}
    records = []
    for job, item in sorted(lock["jobs"].items(), reverse=verify):
        system, rep = job.split("/")
        info = cases[system]
        packet, request = registry.public_paths(public, info)
        file = public / info["schedules"]
        problem = inputs.load(packet, request)
        home = root / "jobs" / job
        case = p.load(home / "case.json", item["decision"])
        _check(
            case["inputs"] == problem.identity == registry.packet_identity(public, info)
            and not problem.records
            and file.resolve() == public.resolve() / info["schedules"]
            and p.sha(file) == info["sha256"]["schedules"]
        )
        q = p.read(file)
        _check(
            set(q) == {"packet", "batch"}
            and q["packet"] == packet.name
            and sorted(e["slot"] for e in q["batch"]) == ["0", "1", "2", "3"]
            and wave["records"][system]
            == {
                "questions": p.digest(q),
                "designs": {e["slot"]: p.digest(e["schedule"]) for e in q["batch"]},
            }
        )
        logs[job] = {}
        for arm in sorted(k.ARMS, reverse=verify):
            label = arm + "." + rep
            service = upstream.model(home, case, arm)
            curves, why = forecast.batch(
                problem.data, packet.name, service, q, reverse=verify
            )
            model = item["models"][label]
            path = dest / system / label / "forecasts.json"
            seal = p.save(
                path,
                {
                    "responses": curves,
                    "questions": p.digest(q),
                    "model": model,
                    "runtime": lock["method"],
                },
                verify=verify,
            )
            logs[job][label] = p.save(
                folder / "service" / system / (label + ".json"),
                {"forecast": seal, "model": model, "rejected": why},
                verify=verify,
            )
            records.append(
                {
                    "id": system,
                    "arm": label,
                    "path": path.relative_to(dest).as_posix(),
                    "sha256": p.sha(path),
                }
            )
        _check(
            p.sha(file) == info["sha256"]["schedules"]
            and inputs.fingerprint(packet, request) == case["inputs"]
        )
    records.sort(key=lambda r: (r["id"], r["arm"]))
    _check(
        [(o["id"], o["arm"]) for o in records]
        == sorted((z, n) for z in cases for n in lock["arms"])
        and p.sha(public / "manifest.json") == name
        and lock["method"] == p.digest(method.version())
    )
    body = {
        "version": 1,
        "manifest_sha256": name,
        "arms": lock["arms"],
        "records": records,
    }
    path = dest / "submission.json"
    seal = p.save(
        path,
        {
            "submission": body,
            "registration": pin,
            "training": source["artifact"],
            "logs": logs,
        },
        verify=verify,
    )
    return {
        "artifact": seal,
        "submission": p.sha(path),
        "issued": issue._plain(dest / "lock.json", body) if verify else None,
    }


def forecasts(base, custody, sha):
    released = authorized(base, custody, sha)
    panels = {}
    for tag, sec in released["panels"].items():
        panels[tag] = {}
        for name, wave in sec["batches"].items():
            args = (base / tag, custody / tag / name, sha, tag, sec, wave)
            original = _batch(*args, False)
            again = _batch(*args, True)
            _check(again["issued"] and again == original | {"issued": again["issued"]})
            panels[tag][name] = again
    _check(authorized(base, custody, sha) == released)
    return issue._plain(
        base / "release-forecasts.json",
        {"action": "score-once", "replayed": True, "schedules": sha, "panels": panels},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("training", "forecasts"))
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--custody", type=Path)
    parser.add_argument("--sha")
    args = parser.parse_args()
    if args.action == "training":
        print(training(args.base))
    else:
        if not args.custody or not args.sha:
            parser.error("Missing reference authority")
        print(forecasts(args.base, args.custody, args.sha))


if __name__ == "__main__":
    main()
