"""Independent post-release accounting for common histories and continued fits."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.graph_completion import effects, reproduce, traces, validate
from scripts.graph_release import locks
from scripts.information_revision import comparison as c
from scripts.information_revision import tables, upstream
from scripts.joint_admission import outcomes as original
from scripts.joint_admission import paired, policy, shape_audit, shape_compare
from scripts.model_discovery import inputs
from scripts.scratch_transfer import recount, registry

from . import choose, confirm, continuation, continue_release, outcomes, prefix

CONTINUED = original.Protocol(
    continue_release,
    continuation.ARMS,
    (("coupled", "prior"), ("coupled", "resume"), ("resume", "prior")),
)
SCHEMES = {
    "initial": original.PRIMARY,
    "portfolio": outcomes.SPEC,
    "continued": CONTINUED,
}


def _record(
    rows,
    wave,
    data,
    batch,
    truth,
    var,
    case,
    job,
    entry,
    arm,
    curve,
    service,
    prior,
    cache,
):
    """Adapt the label of the baseline for the shared reconstruction checks only."""
    reference = case["models"][continuation.PRIOR]
    evidence = {
        "truth": truth,
        "scale": (data.brief.keys, validate.units(data.rows), var),
        "route": service,
        policy.PRIOR: prior,
    }
    alias = case | {"models": case["models"] | {policy.PRIOR: reference}}
    original._record(
        rows,
        {"batch": wave},
        data,
        batch,
        evidence,
        job,
        alias,
        arm,
        curve,
        entry,
        cache,
    )


def _block(
    folder,
    wave,
    batch,
    raw,
    assign,
    receipt,
    case,
    job,
    t,
    truth,
    var,
    domains,
    records,
    scheme,
    rows,
    cache,
):
    system, rep = job.split("/")
    tolerance = effects.radii(t.rows, var)
    block = {}
    curves = {}
    models = {}
    for arm in scheme.arms:
        name = arm + "." + rep
        info = records[system, name]
        service = upstream.model(folder, case, arm)
        record = reproduce._scores(
            receipt[0],
            info,
            assign,
            receipt[1],
            raw,
            batch,
            domains,
            truth,
            var,
            tolerance,
        )
        original._check(
            case["models"][arm]["model"] == record["model"]
            and len(record["events"]) == 4
        )
        curve = p.load(receipt[0] / "issued" / info["path"])["responses"]
        models[arm] = service
        curves[arm] = curve
        record["shapes"] = shape_compare.shape(truth, curve, var, tolerance)
        if scheme is CONTINUED:
            _record(
                rows,
                wave,
                t,
                batch,
                truth,
                var,
                case,
                job,
                record,
                arm,
                curve,
                service,
                curves[continuation.PRIOR],
                cache,
            )
        rows["prefix"].extend(
            {"batch": wave, "job": job, "arm": arm} | r
            for r in prefix.audit(batch, truth, curve, var, service["primary"])
        )
        block[name] = record
    if scheme is outcomes.SPEC and case["completion"]["derived"]:
        before, after = choose.POOL, choose.PRIMARY
        rows["shift"].extend(
            {"batch": wave, "job": job} | item
            for item in prefix.verify_shift(
                t,
                batch,
                models[after]["selected"],
                curves[before],
                curves[after],
                models[before]["primary"],
                models[after]["primary"],
            )
        )
    return block


def _wave(root, public, receipt, section, tag, wave, rows, verify, scheme):
    info, records, submission, answers, scores, lock = original._batch(
        root, public, receipt, section, tag, wave, scheme
    )
    all_cases, families = {}, {}
    checks = []
    reps = sorted({a.split(".")[1] for a in lock["arms"]}, reverse=verify)
    for system in sorted(info, reverse=verify):
        spec = info[system]
        meta = section["batches"][wave]["records"][system]
        raw = reproduce.locked(public / spec["schedules"], spec["sha256"]["schedules"])
        batch = recount._factorial(raw["batch"])
        packet, request = registry.public_paths(public, spec)
        task = inputs.load(packet, request)
        original._check(
            not task.records
            and task.identity == registry.packet_identity(public, spec)
            and raw["packet"] == packet.name
            and p.digest(raw) == meta["questions"]
        )
        domains = {
            v["name"]: v["domain"]
            for v in p.read(packet / "task.json")["value"]["channels"]
            if v["role"] == "targets"
        }
        truth = answers[system]["targets"]
        families[system] = answers[system]["family"]
        var = c.variances(task.data.rows)
        checks.append(effects.compare(var, answers[system]["training_variance"]))
        checks.append(
            effects.compare(
                effects.floors(truth, var), scores["response_floors"][system]
            )
        )
        arms, cache = {}, {}
        for rep in reps:
            job = f"{system}/{rep}"
            folder = root / "jobs" / job
            assign = lock["jobs"][job]
            case = p.load(folder / "case.json", assign["decision"])
            original._check(case["inputs"] == task.identity)
            arms.update(
                _block(
                    folder,
                    wave,
                    batch,
                    raw,
                    assign,
                    (root / wave, submission),
                    case,
                    job,
                    task.data,
                    truth,
                    var,
                    domains,
                    records,
                    scheme,
                    rows,
                    cache,
                )
            )
        checks.append(shape_compare.check(arms, scores["cases"][system]))
        all_cases[system] = arms
    scores2 = paired.aggregate({wave: all_cases}, families, **scheme.pairing)["arm"]
    for key, value in scores2.items():
        other = scores["totals"]["arm"][key]
        adjusted = other | {"median": other["system_median"]}
        checks.append(effects.compare(value, {k: adjusted[k] for k in value}))
    return (
        all_cases,
        families,
        {
            "numeric_checks": sum(n for n, _ in checks),
            "max_abs": max(v for _, v in checks),
            "arm": scores2,
        },
    )


def run(base: Path, custody: Path, pin: str, dest: Path, study: str, *, verify=False):
    scheme = SCHEMES[study]
    release, auth = original._bundle(base, custody, pin, scheme)
    code = (
        prefix,
        confirm,
        original,
        paired,
        shape_audit,
        shape_compare,
        traces,
        reproduce,
        c,
        effects,
        validate,
    )
    registration = p.save(
        dest / "registration.json",
        {
            "study": study,
            "scored": pin,
            "schedules": release["schedules"],
            "submitted": release["submission"],
            "method": auth["method"],
            "pairing": locks.plain(scheme.pairing),
            "sources": {z.__name__: p.sha(Path(z.__file__)) for z in code}
            | {"recheck": p.sha(Path(__file__))},
        },
        verify=verify,
    )
    panels = {}
    for tag in sorted(scheme.api.PANELS, reverse=verify):
        batches, stats = {}, {}
        rows = defaultdict(list)
        families = None
        for wave in sorted(scheme.api.BATCHES, reverse=verify):
            batches[wave], ids, stats[wave] = _wave(
                base / tag,
                custody / tag / wave,
                release,
                auth["panels"][tag],
                tag,
                wave,
                rows,
                verify,
                scheme,
            )
            original._check(families in (None, ids))
            families = ids
        files = {}
        for name, values in rows.items():
            values.sort(
                key=lambda v: tuple(
                    v.get(k, "")
                    for k in ("batch", "job", "arm", "slot", "axis", "pair", "target")
                )
            )
            files[name] = tables._csv(
                dest / tag / (name + ".csv"), locks.plain(values), verify
            )
        summary = {
            "registration": registration,
            "files": files,
            "batches": stats,
            "overall": paired.aggregate(batches, families, **scheme.pairing),
        }
        if "features" in rows:
            summary["shape"] = paired.shape_changes(rows["features"], **scheme.pairing)
        panels[tag] = p.save(
            dest / tag / "summary.json", locks.plain(summary), verify=verify
        )
    return p.save(
        dest / "index.json",
        {"registration": registration, "panels": panels},
        verify=verify,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("base", "custody", "pin", "dest"):
        parser.add_argument("--" + k, required=True, type=str if k == "pin" else Path)
    parser.add_argument("--study", choices=tuple(SCHEMES), required=True)
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
