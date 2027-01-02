"""Independently reconstruct all delivered observations, effects and landmarks.

Both panels' forecast bundles must be locked before a score release is made.
The only references consumed by this stage come from that external release.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path

import numpy as np

from scripts.boundary_portfolio import prefix
from scripts.discovery_llm import protocol as p
from scripts.graph_completion import effects, reproduce, tally
from scripts.graph_release import locks
from scripts.information_revision import comparison as c
from scripts.information_revision import recount as earlier
from scripts.information_revision import tables, upstream
from scripts.joint_admission import outcomes as old
from scripts.joint_admission import paired, shape_audit, shape_compare
from scripts.model_discovery import inputs
from scripts.scratch_transfer import recount, registry
from scripts.separate_protection import policy, release

from .ledger import require, same
from .replay import _bundle

SPEC = old.Protocol(release, policy.ARMS, policy.PAIRS)


def match_peak(observed, forecast, sd):
    """Secondary translation of the actual training capture rule to new commands."""
    if not 0 < sd < float("inf") or len(observed) != len(forecast) or len(forecast) < 2:
        raise ValueError("Peak grid changed")
    if not np.isfinite([observed, forecast]).all():
        raise ValueError("Missing peak samples")
    x, y = np.array([observed, forecast], float)[:, 1:] / sd
    top = int(abs(x).argmax())
    k = int(abs(y).argmax())
    magnitude = abs(x[top])
    informative = bool(magnitude > 0.01)
    close = abs(abs(y[k]) - magnitude) <= max(0.01, 0.2 * magnitude)
    correct = x[k] * y[k] > 0
    captured = bool(informative and close and correct and abs(x[k]) >= 0.80 * magnitude)
    near = abs(x) >= 0.95 * magnitude
    timely = bool(
        captured
        and any(
            near[i] and x[k] * x[i] > 0
            for i in range(max(0, k - 1), min(len(x), k + 2))
        )
    )
    return {
        "informative_sd": informative,
        "capture": captured,
        "timely": timely,
        "quiet": bool(not informative and abs(y[k]) <= 0.01),
        "visible_error": float(abs(y[k]) - magnitude),
    }


def extras(features, truth, curves, variances):
    for r in features:
        target = r["target"]
        keys = r["pair"].split("-")
        observed = [np.array(truth[target][int(key)], float) for key in keys]
        forecast = [
            np.array(curves[key]["forecast"]["curve"]["targets"][target], float)
            for key in keys
        ]
        if r["axis"] == "level":
            actual, model = (x[0] - x[0][0] for x in (observed, forecast))
        else:
            actual, model = (x[1] - x[0] for x in (observed, forecast))
        extra = match_peak(actual, model, sqrt(variances[target]))
        same(abs(extra["visible_error"]), r["magnitude_sd"])
        yield r | extra


def _append(rows, base, data, batch, truth, variances, entry, curve, service):
    """Save all losses including adverse changes and mixed services."""
    stats, events = shape_audit.measurements(data.rows, truth, curve)
    require(stats["effects"] == entry["effects"])
    for slot, item in entry["events"].items():
        require(item["targets"] == stats["events"][slot]["targets"])
        rows["events"].append(base | {"slot": slot, **item})
    rows["scores"].append(base | tally.flat(entry))
    rows["features"].extend(base | r for r in extras(events, truth, curve, variances))
    rows["prefix"].extend(
        base | v
        for v in prefix.audit(batch, truth, curve, variances, service["primary"])
    )


def _wave(root, public, receipt, section, tag, wave, rows, verify):
    meta, records, sub, answers, scores, lock = old._batch(
        root, public, receipt, section, tag, wave, SPEC
    )
    checks = []
    families = {}
    cases = {}
    reps = sorted({a.split(".")[1] for a in lock["arms"]}, reverse=verify)
    for key, spec in sorted(meta.items(), reverse=verify):
        raw = reproduce.locked(public / spec["schedules"], spec["sha256"]["schedules"])
        batch = recount._factorial(raw["batch"])
        packet, request = registry.public_paths(public, spec)
        task = inputs.load(packet, request)
        questions = section["batches"][wave]["records"][key]
        require(
            not task.records
            and task.identity == registry.packet_identity(public, spec)
            and raw["packet"] == packet.name
            and p.digest(raw) == questions["questions"]
            and {s: p.digest(schedule) for s, schedule in batch.items()}
            == questions["designs"]
        )
        domains = {
            v["name"]: v["domain"]
            for v in p.read(packet / "task.json")["value"]["channels"]
            if v["role"] == "targets"
        }
        truth = answers[key]["targets"]
        families[key] = answers[key]["family"]
        var = c.variances(task.data.rows)
        tolerance = effects.radii(task.data.rows, var)
        checks.append(effects.compare(var, answers[key]["training_variance"]))
        if "response_floors" in scores:
            checks.append(
                effects.compare(
                    effects.floors(truth, var), scores["response_floors"][key]
                )
            )
        arms = {}
        for rep in reps:
            job = f"{key}/{rep}"
            folder = root / "jobs" / job
            item = lock["jobs"][job]
            case = p.load(folder / "case.json", item["decision"])
            require(case["inputs"] == task.identity)
            same_service = {}
            for arm in sorted(policy.ARMS, reverse=verify):
                label = f"{arm}.{rep}"
                posted = records[key, label]
                service = upstream.model(folder, case, arm)
                entry = reproduce._scores(
                    root / wave,
                    posted,
                    item,
                    sub,
                    raw,
                    batch,
                    domains,
                    truth,
                    var,
                    tolerance,
                )
                require(
                    case["models"][arm]["model"] == entry["model"]
                    and len(entry["events"]) == 4
                )
                curve = p.load(root / wave / "issued" / posted["path"])["responses"]
                known = same_service.setdefault(entry["model"], curve)
                require(known == curve)
                entry["shapes"] = shape_compare.shape(truth, curve, var, tolerance)
                base = {
                    "batch": wave,
                    "job": job,
                    "arm": arm,
                    "invited": case["completion"]["invited"],
                    "changed": case["models"][arm] != case["models"]["prior"],
                }
                _append(rows, base, task.data, batch, truth, var, entry, curve, service)
                arms[label] = entry
        checks.append(shape_compare.check(arms, scores["cases"][key]))
        cases[key] = arms
    summary = paired.aggregate(
        {wave: cases}, families, methods=policy.ARMS, contrasts=()
    )["arm"]
    for arm, values in summary.items():
        other = scores["totals"]["arm"][arm]
        adjusted = other | {"median": other["system_median"]}
        checks.append(effects.compare(values, {k: adjusted[k] for k in values}))
    return (
        cases,
        families,
        {
            "numeric_checks": sum(n for n, _ in checks),
            "max_abs": max(d for _, d in checks),
            "arm": summary,
        },
    )


def peak_totals(features, axis):
    samples = defaultdict(dict)
    for item in features:
        if (item["axis"] == "level") != (axis == "level"):
            continue
        key = tuple(item[k] for k in ("batch", "job", "axis", "pair", "target"))
        require(item["arm"] not in samples[key])
        samples[key][item["arm"]] = item
    require(samples and all(set(v) == set(policy.ARMS) for v in samples.values()))
    out = {}
    for left, right in policy.PAIRS:
        cases = [(v[left], v[right]) for k, v in sorted(samples.items())]
        require(all(a["informative_sd"] == b["informative_sd"] for a, b in cases))
        out[left + "-" + right] = {
            "total": len(cases),
            "informative": sum(a["informative_sd"] for a, b in cases),
            **{
                field: {
                    "left": sum(bool(a[field]) for a, b in cases),
                    "right": sum(bool(b[field]) for a, b in cases),
                    "lost": sum(bool(b[field] and not a[field]) for a, b in cases),
                    "gained": sum(bool(a[field] and not b[field]) for a, b in cases),
                }
                for field in ("capture", "timely", "quiet")
            },
        }
    return out


def _prefix(rows):
    out = {}
    for arm in policy.ARMS:
        sel = [v for v in rows if v["arm"] == arm]
        gaps = [q for q in sel if q["forecast_sd"] is not None]
        out[arm] = {
            "routes": dict(Counter(v["service"] for v in sel)),
            "comparable": len(gaps),
            "max_sd": max((v["forecast_sd"] for v in gaps), default=None),
            "max_reference_sd": max((v["reference_sd"] for v in gaps), default=None),
            "beyond_1e-8": sum(v["forecast_sd"] > 1e-8 for v in gaps),
        }
    return out


def canonical_cases(batches):
    """Keep diagnostic event lists stable even after a reverse-order recount."""
    return {name: dict(sorted(wave.items())) for name, wave in sorted(batches.items())}


def report(root, peer, dest, receipt, auth, tag, registration, verify):
    cases, stats = {}, {}
    rows = defaultdict(list)
    section = auth["panels"][tag]
    families = None
    for wave in sorted(section["batches"], reverse=verify):
        cases[wave], identity, stats[wave] = _wave(
            root, peer / wave, receipt, section, tag, wave, rows, verify
        )
        require(families in (None, identity))
        families = identity
    files = {}
    for key, blocks in rows.items():
        blocks.sort(
            key=lambda v: tuple(
                v.get(k, "")
                for k in ("batch", "job", "arm", "slot", "axis", "pair", "target")
            )
        )
        files[key] = tables._csv(dest / (key + ".csv"), locks.plain(blocks), verify)
    summary = {
        "registration": registration,
        "files": files,
        "batches": stats,
        "overall": paired.aggregate(canonical_cases(cases), families, **SPEC.pairing),
        "shape": paired.shape_changes(rows["features"], **SPEC.pairing),
        "prefix": _prefix(rows["prefix"]),
        "transfer": {
            axis: peak_totals(rows["features"], axis) for axis in ("level", "paired")
        },
    }
    return p.save(dest / "summary.json", locks.plain(summary), verify=verify)


def run(base: Path, custody: Path, pin: str, study: str, dest: Path, *, verify=False):
    receipt = reproduce.locked(custody / "scoring-release.json", pin)
    submitted, auth = _bundle(base, custody, receipt["submission"], study)
    require(
        receipt["schedules"] == submitted["schedules"]
        and submitted["panels"]
        == {
            tag: {wave: entry["pins"] for wave, entry in panel.items()}
            for tag, panel in receipt["panels"].items()
        }
    )
    modules = (
        release,
        reproduce,
        old,
        c,
        earlier,
        shape_audit,
        shape_compare,
        paired,
        prefix,
        effects,
        tally,
    )
    meta = {
        "receipt": pin,
        "submission": receipt["submission"],
        "method": auth["method"],
        "study": study,
        "source": {m.__name__: p.sha(Path(m.__file__)) for m in modules}
        | {
            "self": p.sha(Path(__file__)),
            "delivery": p.sha(Path(__file__).with_name("replay.py")),
        },
    }
    registration = p.save(dest / "plan.json", meta, verify=verify)
    panels = {}
    for tag in sorted(receipt["panels"], reverse=verify):
        panels[tag] = report(
            base / tag,
            custody / tag,
            dest / tag,
            receipt,
            auth,
            tag,
            registration,
            verify,
        )
    return p.save(
        dest / "index.json", {"plan": registration, "panels": panels}, verify=verify
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("base", "custody", "dest"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--study", choices=tuple(release.STUDIES), required=True)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--pin", required=True)
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
