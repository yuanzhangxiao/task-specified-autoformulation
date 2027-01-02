"""Cross-check *issued* curves without reading any evaluation targets."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.boundary_portfolio import prefix
from scripts.discovery_llm import protocol as p
from scripts.graph_completion import reproduce, traces, validate
from scripts.information_revision import comparison, tables, upstream
from scripts.model_discovery import inputs
from scripts.scratch_transfer import recount, registry
from scripts.separate_protection import release

from . import check_curve
from .ledger import require


def _bundle(base, custody, pin, study):
    envelope = reproduce.locked(base / "release-forecasts.json", pin)
    require(envelope["action"] == "score-once" and envelope["replayed"] is True)
    schedules = release.authorized(base, custody, envelope["schedules"], study)
    require(envelope["panels"].keys() == schedules["panels"].keys())
    return envelope, schedules


def _jobs(base, custody, pin, study, verify, dest, identity):
    envelope, schedules = _bundle(base, custody, pin, study)
    for tag, section in sorted(schedules["panels"].items(), reverse=verify):
        root = base / tag
        lock = p.load(root / "training/lock.json", section["training"]["artifact"])
        require(envelope["panels"][tag].keys() == section["batches"].keys())
        for name, block in sorted(section["batches"].items(), reverse=verify):
            folder = root / name
            issued = folder / "issued"
            public = custody / tag / name
            manifest = registry.cases(public, block["manifest"])
            entry = envelope["panels"][tag][name]
            log = p.load(issued / "submission.json", entry["artifact"])
            submission = reproduce.locked(issued / "lock.json", entry["issued"])
            reg = p.load(issued / "registration.json", log["registration"])
            items = {(r["id"], r["arm"]): r for r in submission["records"]}
            require(
                entry["submission"] == p.sha(issued / "submission.json")
                and submission == log["submission"]
                and reg["training"]
                == log["training"]
                == section["training"]["artifact"]
                and submission["manifest_sha256"]
                == reg["manifest"]
                == block["manifest"]
                and reg["method"] == lock["method"] == schedules["method"]
                and reg["release"] == envelope["schedules"]
                and reg["panel"] == tag
                and reg["batch"] == name
                and len(items) == len(submission["records"])
                and set(items) == {(s, a) for s in manifest for a in lock["arms"]}
            )
            for system, meta in sorted(manifest.items(), reverse=verify):
                records = {a: items[system, a] for a in lock["arms"]}
                jobs = {
                    k: x for k, x in lock["jobs"].items() if k.split("/")[0] == system
                }
                logs = {k: log["logs"][k] for k in jobs}
                yield (
                    folder,
                    public,
                    meta,
                    records,
                    jobs,
                    logs,
                    tag,
                    name,
                    identity,
                    dest,
                    verify,
                )


def _one(params):
    folder, public, meta, records, jobs, logs, tag, name, method, dest, verify = params
    stamp = p.digest([method, tag, name, meta, records, jobs, logs])
    system = meta["id"]
    path = dest / "checks" / tag / name / (system + ".json")
    packet, request = registry.public_paths(public, meta)
    task = inputs.load(packet, request)
    require(
        task.identity == registry.packet_identity(public, meta) and not task.records
    )
    question = reproduce.locked(public / meta["schedules"], meta["sha256"]["schedules"])
    require(question["packet"] == packet.name)
    batch = recount._factorial(question["batch"])
    rows = task.data.rows
    env = task.data.brief.keys, validate.units(rows), comparison.variances(rows)
    out = {}
    for arm, r in sorted(records.items(), reverse=verify):
        mode, rep = arm.split(".")
        job = system + "/" + rep
        home = folder.parent / "jobs" / job
        case = p.load(home / "case.json", jobs[job]["decision"])
        route = upstream.model(home, case, mode)
        require(
            case["inputs"] == task.identity
            and r["path"] == f"{system}/{arm}/forecasts.json"
        )
        obj = folder / "issued" / r["path"]
        curve = p.load(obj)
        trace = p.load(folder / "service" / system / (arm + ".json"), logs[job][arm])
        require(
            curve["model"] == p.digest(route) == trace["model"]
            and curve["questions"] == p.digest(question)
            and trace["forecast"] == p.digest(curve)
            and r["sha256"] == p.sha(obj)
            and curve["responses"].keys() == batch.keys()
        )
        out[arm] = {}
        for slot, item in sorted(curve["responses"].items(), reverse=verify):
            require(item["design"] == p.digest(batch[slot]))
            guess = item["forecast"]
            result = check_curve.check(
                dest / "cache", method, env, route, guess, batch[slot], verify=verify
            )
            out[arm][slot] = result | {
                "served": guess["served"],
                "primary": route["primary"],
                "fallback": guess["curve"]["fallback"],
            }
    return (
        tag,
        name,
        system,
        p.save(path, {"plan": stamp, "checks": out}, verify=verify),
    )


def summarize(rows):
    unique = {r["stamp"]: r for r in rows}
    good = [v for v in unique.values() if v["max_sd"] is not None]
    return {
        "deliveries": len(rows),
        "unique": len(unique),
        "states": dict(Counter(v["state"] for v in unique.values())),
        "independent_max_sd": max((v["max_sd"] for v in good), default=None),
        "worst_rms_sd": max((v["rms_sd"] for v in good), default=None),
        "unverified": len(unique) - len(good),
    }


def run(
    base: Path,
    custody: Path,
    pin: str,
    study: str,
    dest: Path,
    *,
    workers=1,
    verify=False,
):
    """Rebuild the sealed delivery roster in both directions and verify each key."""
    if not 1 <= workers <= 4 or dest.resolve() in (base.resolve(), custody.resolve()):
        raise ValueError("Require separate results and bounded workers")
    source = {
        q.__name__: p.sha(Path(q.__file__))
        for q in (check_curve, validate, traces, check_curve.terms, comparison, prefix)
    }
    plan = p.save(
        dest / "registration.json",
        {
            "source": source | {"self": p.sha(Path(__file__))},
            "bundle": pin,
            "study": study,
        },
        verify=verify,
    )
    jobs = list(_jobs(base, custody, pin, study, verify, dest, plan))
    if workers == 1:
        result = list(map(_one, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            result = list(pool.map(_one, jobs))
    ledger = []
    seals = {}
    for tag, name, system, seal in sorted(result):
        rec = p.load(dest / "checks" / tag / name / (system + ".json"), seal)
        seals["/".join((tag, name, system))] = seal
        for arm, rows in sorted(rec["checks"].items()):
            ledger.extend(
                {"panel": tag, "batch": name, "id": system, "arm": arm, "slot": k, **v}
                for k, v in sorted(rows.items())
            )
    table = tables._csv(dest / "integration.csv", ledger, verify)
    report = {
        tag: summarize([r for r in ledger if r["panel"] == tag])
        for tag in sorted({r["panel"] for r in ledger})
    }
    return p.save(
        dest / "index.json",
        {"plan": plan, "files": seals, "report": report, "table": table},
        verify=verify,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("base", "custody", "dest"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--study", choices=tuple(release.STUDIES), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--pin", required=True)
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
