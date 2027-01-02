"""Two locks for the fixed-graph control. No optimizer reads schedule bundles."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.boundary_portfolio import choose, forecast
from scripts.boundary_portfolio.continue_release import TRAINING
from scripts.discovery_llm import protocol as p
from scripts.graph_completion import study
from scripts.information_revision import upstream
from scripts.model_discovery import inputs
from scripts.scratch_transfer import issue, registry

from . import admission, method, panel, policy, search

# The roster and the two data releases are experiment metadata only. The
# solver and selection never dispatch on a tag, a batch or a study.
STUDIES = {
    "familiar": {
        "panels": TRAINING,
        "batches": ("strength", "ordering", "persistence"),
        "registration": (
            "5ab14f8aed8d2a94264b1999f751b4d00908cd2259c12b93796208865df21f0a"
        ),
        "precommit": "74688bd761c1658715572e2c3b6950a8c8d83444b1dffac81d8b0cdc9eca88cc",
        "design": "593e7032ca69a47cb60581dc8507aff66e924a4c1cf72b276f1ebfe595d4fd71",
    },
    "novel": {
        "panels": {"novel": None},
        "batches": ("contrast", "recovery"),
        "registration": (
            "c1a48953c27667e400db8d333dffaaf7d916e4fa5771c784febe3c4b7f558ef5"
        ),
        "precommit": "533362a6c320e5e613a4999ef08a73a295f2ce1aeda0c6502cdf67fab7916407",
        "design": "cbe780bec4a67d037d5cbc4837ee60d2a0e3efdcd37e124675b7110577a18d02",
    },
}


def _check(condition):
    if not condition:
        raise ValueError("Unverified parent, optimization or delivery")


def confirm(home, case, folder, stamp):
    """Bind each policy to the assessed point or to the unchanged portfolio."""
    prior = case["models"][policy.PRIOR]
    before = upstream.model(home, case, policy.PRIOR)
    report = case["completion"]
    _check(
        prior["model"] == report["original"] == p.digest(before)
        and set(report["attempts"])
        == (set(search.SEARCHES) if report["invited"] else set())
        and report["invited"] == (report["status"] == "assessed")
        and set(report["winners"]) == set(policy.ARMS)
        and report["winners"][policy.PRIOR] is None
    )
    for name, trial in report["attempts"].items():
        plan = p.digest([report["design"], name])
        raw = p.load(folder / (plan + ".json"), trial["receipt"])
        _check(
            report["design"]["method"] == stamp
            and plan == raw["plan"] == trial["plan"]
            and raw["objective"] == name
            and raw["work"] == trial["work"]
            and raw["work"]["calls"] <= 108
            and raw["work"]["audits"] == len(raw["audits"]) <= 2
            and raw["audits"]
            == [item["point"]["result"] for item in trial["endpoints"]]
        )
    for arm, (name, strict) in policy.OPTIONS.items():
        route = upstream.model(home, case, arm)
        endpoints = report["attempts"][name]["endpoints"] if report["invited"] else []
        verdict = admission.choose(endpoints, separate=strict)
        slot = report["winners"][arm]
        if verdict is None:
            _check(slot is None and route == before)
            continue
        point, old = route["selected"], before["selected"]
        _check(
            slot == point["slot"]
            and verdict == point
            and point["admissible"]
            and not point["rejected"]
            and (not before["supported"] or route["supported"])
            and point["model"] == old["model"]
            and point["addition"] == old["addition"]
            and case["models"][arm]["factor"] == prior["factor"]
            and route["alternatives"] == before["alternatives"]
        )


def _lock(base, tag, code, previous):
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
        and record["arms"] == panel.labels(plan["repetitions"])
        and plan["method"] == code
        and plan["training"] == previous
        and plan["manifest"] == record["manifest"]
        and set(record["jobs"]) == set(plan["assignments"])
    )
    for job, item in record["jobs"].items():
        home = root / "jobs" / job
        case = p.load(home / "case.json", item["decision"])
        spec = plan["assignments"][job]
        work = p.load(home / "work/study/complete.json", item["work"])
        entry = p.load(home / "start.json", item["entry"])
        _check(
            item["raw"] == p.sha(home / "case.json")
            and work["reservation"] == case["registration"] == item["entry"]
            and work["result"] | {"work": item["work"]} == item
            and entry
            == {
                "plan": record["plan"],
                "assignment": job,
                "input": spec["input"],
                "prior": spec["older"],
            }
            and case["inputs"] == spec["input"]
            and item | panel.release(home, case, job.split("/")[1]) == item
        )
        if previous is None:
            lock = p.load(home / "construction/lock.json", case["previous"])
            _check(
                spec["older"] is None
                and lock["models"][choose.PRIMARY] == case["models"][policy.PRIOR]
            )
        else:
            _check(spec["older"] == case["previous"])
        confirm(home, case, root / "attempts", record["method"])
    return {"artifact": first["artifact"], "sha256": first["sha256"]}


def training(base, study_id, *, verify=False):
    code = method.version()
    body = {
        "action": "release-inputs",
        "method": p.digest(code),
        "protocol": code["protocol"]["PLAN"],
        "roster": sorted(policy.ARMS),
        "training": {
            name: _lock(base, name, code, previous)
            for name, previous in STUDIES[study_id]["panels"].items()
        },
        "replayed": True,
    }
    return p.save(base / "release-inputs.json", body, verify=verify)


def authorized(base, custody, sha, study_id):
    expected = STUDIES[study_id]
    source = custody / "schedules-release.json"
    _check(
        registry.HEX.fullmatch(sha)
        and base.resolve() != custody.resolve()
        and sha == p.sha(source)
    )
    reg = p.load(base / "release-inputs.json", training(base, study_id, verify=True))
    released = p.read(source)
    _check(
        sha == p.sha(source)
        and released["phase"] == "schedules"
        and all(
            released[k] == expected[k] for k in ("design", "registration", "precommit")
        )
        and released["protocol"] == reg["protocol"]
        and released["method"] == reg["method"]
        and set(released["panels"]) == set(expected["panels"])
    )
    for tag, item in released["panels"].items():
        _check(
            item["training"] == reg["training"][tag]
            and set(item["batches"]) == set(expected["batches"])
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
        and lock["manifest"] == section["manifest"]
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
        reuse = {}
        for arm in sorted(policy.ARMS, reverse=verify):
            label = arm + "." + rep
            service = upstream.model(home, case, arm)
            model = item["models"][label]
            _check(p.digest(service) == model)
            if model not in reuse:
                reuse[model] = forecast.batch(
                    problem.data, packet.name, service, q, reverse=verify
                )
            curves, why = reuse[model]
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


def forecasts(base, custody, sha, study_id):
    released = authorized(base, custody, sha, study_id)
    panels = {}
    for tag, sec in released["panels"].items():
        panels[tag] = {}
        for name, wave in sec["batches"].items():
            args = (base / tag, custody / tag / name, sha, tag, sec, wave)
            original = _batch(*args, False)
            again = _batch(*args, True)
            _check(again["issued"] and again == original | {"issued": again["issued"]})
            panels[tag][name] = again
    _check(authorized(base, custody, sha, study_id) == released)
    return issue._plain(
        base / "release-forecasts.json",
        {"action": "score-once", "replayed": True, "schedules": sha, "panels": panels},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("training", "forecasts"))
    parser.add_argument("--study", choices=tuple(STUDIES), required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--custody", type=Path)
    parser.add_argument("--sha")
    args = parser.parse_args()
    if args.action == "training":
        print(training(args.base, args.study))
    else:
        if not args.custody or not args.sha:
            parser.error("Missing reference authority")
        print(forecasts(args.base, args.custody, args.sha, args.study))


if __name__ == "__main__":
    main()
