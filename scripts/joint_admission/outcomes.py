"""Recount sealed deliveries and replay invited models only after score release."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from scripts.discovery_llm import protocol as p
from scripts.graph_completion import effects, reproduce, traces, validate
from scripts.graph_release import locks
from scripts.information_revision import comparison as c
from scripts.information_revision import tables, upstream
from scripts.model_discovery import inputs
from scripts.scratch_transfer import recount, registry

from . import paired, policy, release, shape_audit, shape_compare


@dataclass(frozen=True)
class Protocol:
    api: ModuleType
    arms: tuple[str, ...]
    contrasts: tuple[tuple[str, str], ...]

    @property
    def pairing(self):
        return {"methods": self.arms, "contrasts": self.contrasts}


PRIMARY = Protocol(release, policy.ARMS, paired.PAIRS)


def _check(test):
    if not test:
        raise ValueError("Mismatched training, release, forecast, or answer")


def _bundle(base, custody, pin, spec=PRIMARY):
    receipt = reproduce.locked(custody / "scoring-release.json", pin)
    submitted = reproduce.locked(base / "release-forecasts.json", receipt["submission"])
    _check(
        submitted["replayed"] is True
        and submitted["action"] == "score-once"
        and submitted["schedules"] == receipt["schedules"]
        and set(receipt["panels"]) == set(spec.api.PANELS)
        and all(set(v) == set(spec.api.BATCHES) for v in receipt["panels"].values())
        and submitted["panels"]
        == {
            k: {b: q["pins"] for b, q in panel.items()}
            for k, panel in receipt["panels"].items()
        }
    )
    return receipt, spec.api.authorized(base, custody, receipt["schedules"])


def _batch(root, public, receipt, section, tag, wave, spec):
    h = root / wave
    pins = receipt["panels"][tag][wave]["pins"]
    train = section["training"]
    path = h / "issued"
    reg_log = p.load(path / "submission.json", pins["artifact"])
    index = reproduce.locked(path / "lock.json", pins["issued"])
    reg = p.load(path / "registration.json", reg_log["registration"])
    lock = p.load(root / "training/lock.json", train["artifact"])
    assets = section["batches"][wave]
    _check(
        index == reg_log["submission"]
        and p.sha(path / "submission.json") == pins["submission"]
        and assets["manifest"] == reg["manifest"] == index["manifest_sha256"]
        and reg["release"] == receipt["schedules"]
        and reg["training_manifest"] == section["manifest"] == lock["manifest"]
        and reg["source"] == train["sha256"]
        and reg["training"] == reg_log["training"] == train["artifact"]
        and reg["batch"] == wave
        and reg["panel"] == tag
        and reg["method"] == lock["method"] == p.digest(spec.api.method.version())
        and section["arms"] == index["arms"] == lock["arms"]
        and lock["jobs"].keys() == reg_log["logs"].keys()
    )
    infos = registry.cases(public, assets["manifest"])
    records = {(q["id"], q["arm"]): q for q in index["records"]}
    truth, scores = [
        reproduce.locked(public / name, receipt["files"][f"{tag}/{wave}/{name}"])
        for name in ("reference.json", "scores.json")
    ]
    _check(
        len(records) == len(index["records"])
        and set(records) == {(s, n) for s in infos for n in lock["arms"]}
        and infos.keys()
        == truth["systems"].keys()
        == scores["cases"].keys()
        == assets["records"].keys()
    )
    return (
        infos,
        records,
        reg_log | {"method": reg["method"]},
        truth["systems"],
        scores,
        lock,
    )


def _record(rows, base, data, questions, records, job, case, arm, curve, line, cache):
    point = case["models"][arm]
    guard = case["models"][policy.PRIOR]
    invited = case["completion"].get("invited", "full" in case["completion"])
    stamp = base | {
        "job": job,
        "arm": arm,
        "invited": invited,
        "changed": point != guard,
    }
    prior = records.get(policy.PRIOR)
    if point == guard and prior is not None:
        _check(curve == prior)
    base_truth = records["truth"]
    metrics, shape = shape_audit.measurements(data.rows, base_truth, curve)
    for k, item in metrics["events"].items():
        _check(item["targets"] == line["events"][k]["targets"])
    _check(metrics["effects"] == line["effects"])
    rows["features"].extend(stamp | v for v in shape)
    rows["scores"].append(stamp | c.metrics(metrics) | line["decomposition"])
    for slot, event in line["events"].items():
        res = {"state": "not_invited", "max_sd": None, "rms_sd": None}
        prediction = curve[slot]["forecast"]
        _check(
            all(
                v[int(slot)][0] == prediction["curve"]["targets"][k][0]
                for k, v in base_truth.items()
            )
        )
        if invited:
            res = traces._verification(
                records["scale"], questions[slot], records["route"], prediction, cache
            )
        rows["events"].append(stamp | {"slot": slot, **event} | res)


def _measure(root, public, receipt, section, tag, wave, rows, verify, scheme):
    infos, records, log, answers, scored, lock = _batch(
        root, public, receipt, section, tag, wave, scheme
    )
    meta = section["batches"][wave]["records"]
    checks = []
    all_cases = {}
    families = {}
    for system in sorted(infos, reverse=verify):
        spec = infos[system]
        frame = answers[system]
        families[system] = frame["family"]
        raw = reproduce.locked(public / spec["schedules"], spec["sha256"]["schedules"])
        questions = recount._factorial(raw["batch"])
        packet, request = registry.public_paths(public, spec)
        obj = inputs.load(packet, request)
        data = obj.data
        _check(
            not obj.records
            and obj.identity == registry.packet_identity(public, spec)
            and raw["packet"] == packet.name
            and p.digest(raw) == meta[system]["questions"]
        )
        truth = frame["targets"]
        var = c.variances(data.rows)
        tolerance = effects.radii(data.rows, var)
        checks.append(effects.compare(var, frame["training_variance"]))
        checks.append(
            effects.compare(
                effects.floors(truth, var), scored["response_floors"][system]
            )
        )
        domains = {
            v["name"]: v["domain"]
            for v in p.read(packet / "task.json")["value"]["channels"]
            if v["role"] == "targets"
        }
        arms = {}
        cache = {}
        for repeat in sorted({v.split(".")[1] for v in lock["arms"]}, reverse=verify):
            job = f"{system}/{repeat}"
            folder = root / "jobs" / job
            item = lock["jobs"][job]
            case = p.load(folder / "case.json", item["decision"])
            _check(case["inputs"] == obj.identity)
            evidence = {
                "truth": truth,
                "scale": (data.brief.keys, validate.units(data.rows), var),
            }
            for a in scheme.arms:
                name = a + "." + repeat
                record = records[system, name]
                line = reproduce._scores(
                    root / wave,
                    record,
                    item,
                    log,
                    raw,
                    questions,
                    domains,
                    truth,
                    var,
                    tolerance,
                )
                _check(
                    case["models"][a]["model"] == line["model"]
                    and len(line["events"]) == 4
                )
                evidence["route"] = upstream.model(folder, case, a)
                curve = p.load(root / wave / "issued" / record["path"])["responses"]
                _record(
                    rows,
                    {"batch": wave},
                    data,
                    questions,
                    evidence,
                    job,
                    case,
                    a,
                    curve,
                    line,
                    cache,
                )
                line["shapes"] = shape_compare.shape(truth, curve, var, tolerance)
                arms[name] = line
                evidence[a] = curve
        checks.append(shape_compare.check(arms, scored["cases"][system]))
        all_cases[system] = arms
    totals = paired.aggregate({wave: all_cases}, families, **scheme.pairing)["arm"]
    for name, nums in totals.items():
        other = scored["totals"]["arm"][name]
        checks.append(effects.compare(nums["median"], other["system_median"]))
        checks.append(
            effects.compare(
                {k: v for k, v in nums.items() if k != "median"},
                {k: other[k] for k in nums if k != "median"},
            )
        )
    return (
        all_cases,
        families,
        {
            "numeric_checks": sum(n for n, _ in checks),
            "max_abs": max(d for _, d in checks),
            "arm": totals,
        },
    )


def run(base: Path, custody: Path, pin: str, dest: Path, *, verify=False, spec=PRIMARY):
    receipt, auth = _bundle(base, custody, pin, spec)
    registration = p.save(
        dest / "registration.json",
        {
            "scored": pin,
            "input": receipt["schedules"],
            "submission": receipt["submission"],
            "method": auth["method"],
            "pairing": locks.plain(spec.pairing),
            "sources": {
                Path(v).stem: p.sha(Path(v))
                for v in (
                    __file__,
                    paired.__file__,
                    shape_audit.__file__,
                    shape_compare.__file__,
                    traces.__file__,
                    reproduce.__file__,
                    c.__file__,
                )
            },
        },
        verify=verify,
    )
    result = {}
    for tag in sorted(spec.api.PANELS, reverse=verify):
        rows = defaultdict(list)
        tally = {}
        panels = {}
        family = None
        for wave in sorted(spec.api.BATCHES, reverse=verify):
            panels[wave], ident, tally[wave] = _measure(
                base / tag,
                custody / tag / wave,
                receipt,
                auth["panels"][tag],
                tag,
                wave,
                rows,
                verify,
                spec,
            )
            if family is not None:
                _check(family == ident)
            family = ident
        summary = paired.aggregate(panels, family, **spec.pairing)
        shapes = paired.shape_changes(rows["features"], **spec.pairing)
        files = {}
        for name, table in rows.items():
            table.sort(
                key=lambda v: (
                    v["batch"],
                    v["job"],
                    v["arm"],
                    v.get("slot"),
                    v.get("axis"),
                    v.get("pair"),
                    v.get("target"),
                )
            )
            files[name] = tables._csv(
                dest / tag / (name + ".csv"), locks.plain(table), verify
            )
        result[tag] = p.save(
            dest / tag / "summary.json",
            locks.plain(
                {
                    "registration": registration,
                    "files": files,
                    "batches": tally,
                    "overall": summary,
                    "shape": shapes,
                }
            ),
            verify=verify,
        )
    return p.save(
        dest / "index.json",
        {"registration": registration, "panels": result},
        verify=verify,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("base", "custody", "pin", "dest"):
        parser.add_argument("--" + k, required=True, type=str if k == "pin" else Path)
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
