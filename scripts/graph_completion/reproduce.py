"""Reconstruct the two crossed experiments from the sealed forecast curves."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.information_revision import comparison as c
from scripts.information_revision import recount as legacy
from scripts.information_revision import tables
from scripts.scratch_transfer import recount as intake
from scripts.scratch_transfer import registry

from . import effects, issuance, method, selector, study, tally

ROUTES = {"alternate": "equation", "invariant": "numerical"}


def locked(path: Path, sha: str):
    if path.is_symlink() or not registry.HEX.fullmatch(sha):
        raise ValueError("Expected an authenticated file")
    return intake._locked(path, sha)


def _scores(
    root, record, job, sub, question, batch, channels, truth, scales, tolerance
):
    file = root / "issued" / record["path"]
    level = legacy._one(
        root, record, job, sub, question, batch, channels, scales, truth
    )
    doc = p.load(file)
    if doc["runtime"] != sub["method"]:
        raise ValueError("Forecast identity mismatch")
    for v in level["events"].values():
        v["route"] = ROUTES.get(v["route"], v["route"])
    forecasts = doc["responses"]
    return (
        level
        | effects.decompose(forecasts, truth, scales, level)
        | {"peaks": effects.shape(forecasts, truth, tolerance)}
    )


def _verify_old(old, root, key, tag):
    def read(folder):
        f = p.load(folder / "issued" / key / tag / "forecasts.json")
        r = p.load(folder / "service" / key / (tag + ".json"))
        if r["forecast"] != p.digest(f):
            raise ValueError("Detached service record")
        return {k: f[k] for k in ("responses", "model", "questions")}, r["rejected"]

    if read(old) != read(root):
        raise ValueError("Historical served curves or substitutions changed")


def _compare(actual, ref):
    checks = [legacy._compare(actual, ref)]
    for k, q in actual.items():
        for part in ("by_target", "decomposition", "peaks"):
            checks.append(effects.compare(q[part], ref[k][part]))
        for slot, event in q["events"].items():
            if event["route"] != ref[k]["events"][slot]["route"]:
                raise ValueError("Inconsistent substitution")
    return sum(n for n, _ in checks), max(d for _, d in checks)


def _batch(
    panel,
    group,
    root,
    public,
    old,
    custody,
    release,
    schedules,
    train,
    training,
    dest,
    verify,
):
    """Check the exact input and answer, including already-known historical cases."""
    h = root / group
    pins = release["panels"][panel][group]["pins"]
    index = locked(h / "issued/lock.json", pins["issued"])
    path = h / "issued/submission.json"
    log = p.load(path, pins["artifact"])
    reg = p.load(h / "issued/registration.json", log["registration"])
    assets = schedules["batches"][group]
    if (
        p.sha(path) != pins["submission"]
        or index != log["submission"]
        or index["manifest_sha256"] != assets["manifest"]
        or reg["manifest"] != assets["manifest"]
        or log["training"] != training
        or reg["training"] != training
        or reg["release"] != release["schedules"]
        or reg["method"] != train["method"]
        or reg["source"] != schedules["training"]["sha256"]
        or index["arms"] != train["arms"]
        or train["method"] != p.digest(method.version())
        or reg["batch"] != group
        or reg["panel"] != panel
    ):
        raise ValueError("Inconsistent release chain")
    key = f"{panel}/{group}/scores.json"
    scored = locked(custody / key, release["files"][key])
    if group == "original":
        answer = locked(
            public / "reference.json", release["original_references"][panel]["sha256"]
        )
    else:
        key = f"{panel}/{group}/reference.json"
        answer = locked(custody / key, release["files"][key])
    tasks = registry.cases(public, assets["manifest"])
    records = {(q["id"], q["arm"]): q for q in index["records"]}
    if (
        len(records) != len(index["records"])
        or set(records) != {(s, k) for s in tasks for k in train["arms"]}
        or tasks.keys() != answer["systems"].keys()
        or tasks.keys() != scored["cases"].keys()
        or set(train["jobs"]) != set(log["logs"])
    ):
        raise ValueError("Unpaired commands")
    work = {}
    cases = {}
    checks = []
    files = {}
    for sid in sorted(tasks, reverse=verify):
        item = tasks[sid]
        inputs = registry.packet_identity(public, item)
        packet, _ = registry.public_paths(public, item)
        question = locked(public / item["schedules"], item["sha256"]["schedules"])
        batch = intake._factorial(question["batch"])
        frame = answer["systems"][sid]
        if (
            question["packet"] != packet.name
            or p.digest(question) != assets["records"][sid]["questions"]
            or frame["family"] != scored["families"][sid]
        ):
            raise ValueError("Foreign input or family")
        channels = {
            q["name"]: q["domain"]
            for q in p.read(packet / "task.json")["value"]["channels"]
            if q["role"] == "targets"
        }
        rows = p.read(packet / "train.json")["value"]["rows"]
        scales = c.variances(rows)
        checks.append(effects.compare(scales, frame["training_variance"]))
        checks.append(
            effects.compare(
                effects.floors(frame["targets"], scales), scored["response_floors"][sid]
            )
        )
        tolerance = effects.radii(rows, scales)
        arms = {}
        for tag in sorted(train["arms"], reverse=verify):
            arm, rep = tag.split(".")
            name = f"{sid}/{rep}"
            job = train["jobs"][name]
            case = p.load(root / "jobs" / name / "case.json", job["decision"])
            if (
                case["inputs"] != inputs
                or job["models"][tag] != case["models"][arm]["model"]
            ):
                raise ValueError("Changed model or training data")
            arms[tag] = _scores(
                h,
                records[sid, tag],
                job,
                log | {"method": reg["method"]},
                question,
                batch,
                channels,
                frame["targets"],
                scales,
                tolerance,
            )
            if arm == selector.BASE and group == "original":
                _verify_old(old, h, sid, tag)
        checks.append(_compare(arms, scored["cases"][sid]))
        cases[sid] = dict(sorted(arms.items()))
        files[sid] = p.save(
            dest / "cases" / group / (sid + ".json"),
            {
                "inputs": inputs,
                "family": frame["family"],
                "submission": pins["artifact"],
                "scales": scales,
                "arms": arms,
            },
            verify=verify,
        )
    work["files"] = files
    work["numeric_checks"] = sum(n for n, _ in checks)
    work["max_abs_error"] = max(d for _, d in checks)
    return dict(sorted(cases.items())), scored["totals"], scored["families"], work


def _rows(ledgers, batch, cases):
    for sid, arms in cases.items():
        for name, row in arms.items():
            policy, rep = name.split(".")
            label = {"batch": batch, "system": sid, "rep": rep, "policy": policy}
            for slot, e in row["events"].items():
                ledgers["events"].append({**label, "slot": slot, **e})
            for axis, data in row["peaks"].items():
                for pair, meta in data.items():
                    for target, record in meta["targets"].items():
                        ledgers["effects"].append(
                            {
                                **label,
                                "axis": axis,
                                "pair": pair,
                                "target": target,
                                "both_primary": meta["both_primary"],
                                "same_equation": meta["same_served_equation"],
                                "mse": row["effects"][axis]["pairs"][pair][target],
                                **record,
                                "same_dominant_sign": effects.same_extreme(record),
                            }
                        )


def run(panel, root, public, old, custody, pin, dest, *, verify=False):
    """Read complete scored experimental packets only. Never change any vote."""
    release = locked(custody / "scoring-release.json", pin)
    schedules = locked(custody / "schedules-release.json", release["schedules"])
    signed = locked(root.parent / "release-forecasts.json", release["submission"])
    if (
        signed["schedules"] != release["schedules"]
        or signed.get("replayed") is not True
        or panel not in issuance.PANELS
        or signed["panels"][panel]
        != {k: v["pins"] for k, v in release["panels"][panel].items()}
        or release["contrasts"] != [list(rec) for rec in tally.PAIRS]
    ):
        raise ValueError("Foreign or incomplete score lock")
    spec = schedules["panels"][panel]
    config = spec["training"]
    file = root / "training/lock.json"
    training = p.load(file, config["artifact"])
    plan = p.load(root / "plan.json", training["plan"])
    if (
        config["sha256"] != p.sha(file)
        or plan["manifest"] != spec["manifest"]
        or plan["packets"]
        != {
            k: study.assignment(i)
            for k, i in registry.cases(public, spec["manifest"]).items()
        }
        or training["arms"] != spec["arms"]
        or p.digest(method.version()) != training["method"]
    ):
        raise ValueError("Training lock differs")
    setup = p.save(
        dest / "registration.json",
        {
            "panel": panel,
            "training": config,
            "scoring": pin,
            "source": {
                v.__name__: p.sha(Path(v.__file__))
                for v in (c, legacy, effects, tally, tables, intake)
            }
            | {"program": p.sha(Path(__file__))},
        },
        verify=verify,
    )
    ledgers = defaultdict(list)
    split = {}
    sums = {}
    meta = {}
    members = {}
    for group in sorted(issuance.BATCHES, reverse=verify):
        rest = public if group == "original" else custody / panel / group
        split[group], sums[group], members[group], meta[group] = _batch(
            panel,
            group,
            root,
            rest,
            old,
            custody,
            release,
            spec,
            training,
            config["artifact"],
            dest,
            verify,
        )
    key = f"{panel}/combined.json"
    total = locked(custody / key, release["files"][key])
    if any(v != total["families"] for v in members.values()):
        raise ValueError("Family mismatch")
    summary = {}
    for group in (*issuance.BATCHES, "combined"):
        if group == "combined":
            cohort = {k: split[k] for k in ("ordinary", "stress")}
            against = total["totals"]
        else:
            cohort = {group: split[group]}
            against = sums[group]
            _rows(ledgers, group, split[group])
        v, assignments, systems = tally.aggregate(cohort, total["families"], against)
        summary[group] = v
        for (sid, rep, arm), stats in assignments.items():
            ledgers["fits"].append(
                {"batch": group, "system": sid, "rep": rep, "policy": arm, **stats}
            )
        for sid in sorted(total["families"]):
            for arm, metrics in systems.items():
                ledgers["systems"].append(
                    {
                        "batch": group,
                        "system": sid,
                        "family": total["families"][sid],
                        "policy": arm,
                        **{k: z[sid] for k, z in metrics.items()},
                    }
                )
    files = {
        k: tables._csv(dest / (k + ".csv"), rows, verify) for k, rows in ledgers.items()
    }
    checks = [*summary.values(), *meta.values()]
    final = {
        "registration": setup,
        "files": files,
        "batches": meta,
        "results": summary,
        "numeric_checks": sum(q["numeric_checks"] for q in checks),
        "max_abs_error": max(q["max_abs_error"] for q in checks),
    }
    receipt = p.save(dest / "summary.json", final, verify=verify)
    return {
        "pin": receipt,
        "numeric_checks": final["numeric_checks"],
        "max_abs_error": final["max_abs_error"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("panel", "pin", "root", "public", "old", "custody", "dest"):
        parser.add_argument(
            "--" + k, type=str if k in ("pin", "panel") else Path, required=True
        )
    parser.add_argument("--verify", action="store_true")
    print(p.encode(run(**vars(parser.parse_args()))).decode())


if __name__ == "__main__":
    main()
