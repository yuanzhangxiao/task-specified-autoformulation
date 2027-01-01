"""Reproduce every issued forecast score after the independent outcome release.

Reads only the two synthetic study schemas. No forecasts are regenerated here.
"""

from __future__ import annotations

import argparse
from collections import Counter
from math import isclose, isfinite
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.scratch_transfer import recount as intake
from scripts.scratch_transfer import registry

from . import comparison as c


def _digests(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _digests(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _digests(v)
    elif isinstance(obj, str) and registry.HEX.fullmatch(obj):
        yield obj


def _check(forecast, schedule, domains, order, history, support):
    """Verify every attempt, every fallback and calibrated start in original units."""
    curve = forecast["curve"]
    failed = bool(history)
    if (
        forecast["selected"] != order[0]
        or len(history) >= len(order)
        or [v["id"] for v in history] != order[: len(history)]
        or any(not v["issues"] for v in history)
        or forecast["served"] != order[len(history)]
        or forecast["served"] == "none"
        or forecast["issues"] != (history[0]["issues"] if history else [])
        or curve["fallback"] is not failed
        or forecast["supported"] is not (support and not failed)
        or curve["time"] != schedule["time"]
        or curve["targets"].keys() != domains.keys()
    ):
        raise ValueError("Changed service or support")
    served = forecast["served"]
    for k, y in curve["targets"].items():
        if (
            len(y) != len(schedule["time"])
            or not all(isfinite(v) for v in y)
            or y[0] != schedule["initial"][k]
            or (domains[k] == "nonnegative" and min(y) < 0)
            or domains[k] not in ("nonnegative", "signed", "unspecified")
            or (served == "persistence" and any(v != y[0] for v in y))
        ):
            raise ValueError("Start, domain or persistence violation")
    route = (
        "primary"
        if not failed
        else "persistence"
        if served == "persistence"
        else "invariant"
        if served.startswith("invariant-")
        else "alternate"
    )
    return {
        "fallback": failed,
        "route": route,
        "curve": p.digest(curve["targets"]),
        **{k: forecast[k] for k in ("selected", "served", "supported", "issues")},
    }


def _one(root, record, job, item, question, batch, domains, scales, truth):
    key, arm = record["id"], record["arm"]
    name = key + "/" + arm.split(".")[1]
    expected = f"{key}/{arm}/forecasts.json"
    file = root / "issued" / expected
    if record["path"] != expected or ids.sha(file) != record["sha256"]:
        raise ValueError("Different or unpinned curve")
    entry = p.load(file)
    trace = p.load(root / "service" / key / (arm + ".json"), item["logs"][name][arm])
    if (
        entry["questions"] != ids.content_hash(question)
        or entry["model"] != job["models"][arm]
        or trace["model"] != entry["model"]
        or trace["forecast"] != p.digest(entry)
        or trace["rejected"].keys() != batch.keys()
        or entry["responses"].keys() != batch.keys()
    ):
        raise ValueError("Model or schedule mismatch")
    order = [job["primary"][arm], *job["replacements"][arm], "persistence"]
    scores = c.scores(entry["responses"], truth, scales)
    for slot, q in batch.items():
        rec = entry["responses"][slot]
        if rec["design"] != ids.content_hash(q):
            raise ValueError("Changed event identity")
        scores["events"][slot].update(
            _check(
                rec["forecast"],
                q,
                domains,
                order,
                trace["rejected"][slot],
                job["supported"][arm],
            )
        )
    return scores | {"sha256": record["sha256"], "model": entry["model"]}


def _compare(here, there):
    deltas = []

    def equal(a, b):
        if (
            type(a) not in (int, float)
            or type(b) not in (int, float)
            or not isclose(a, b, abs_tol=2e-12, rel_tol=2e-11)
        ):
            raise ArithmeticError(
                f"Disagreement with independent scoring: {a!r}, {b!r}"
            )
        deltas.append(abs(a - b))

    if here.keys() != there.keys():
        raise ValueError("Different methods")
    for tag, row in here.items():
        other = there[tag]
        if row["model"] != other["model"] or row["sha256"] != other["sha256"]:
            raise ValueError("Different forecast files")
        equal(row["nmse"], other["nmse"])
        for slot, event in row["events"].items():
            q = other["events"][slot]
            if any(
                event[k] != q[k]
                for k in ("fallback", "supported", "served", "selected", "issues")
            ):
                raise ValueError("Different service counts")
            equal(event["nmse"], q["nmse"])
            for k, value in event["targets"].items():
                equal(value, q["targets"][k])
        for axis, measure in row["effects"].items():
            z = other["effects"][axis]
            equal(measure["nmse"], z["nmse"])
            for pair, targets in measure["pairs"].items():
                for k, value in targets.items():
                    equal(value, z["pairs"][pair][k])
    return len(deltas), max(deltas)


def _roster(root, pin, training, submission):
    external = intake._locked(root / "issued/lock.json", pin)
    commit = p.load(root / "issued/submission.json", submission)
    run = p.load(root / "training/lock.json", training)
    reg = p.load(root / "issued/registration.json", commit["registration"])
    if (
        reg["training"] != training
        or reg["source"] != ids.sha(root / "training/lock.json")
        or commit["training"] != training
        or commit["submission"] != external
        or external["manifest_sha256"] != run["manifest"]
        or external["arms"] != run["arms"]
    ):
        raise ValueError("Release and training differ")
    files = {(v["id"], v["arm"]): v for v in external["records"]}
    need = {
        (name.split("/")[0], label)
        for name, job in run["jobs"].items()
        for label in job["models"]
    }
    if set(files) != need or len(need) != len(external["records"]):
        raise ValueError("Unsubmitted or duplicated forecast")
    return run, commit, files


def _measure(cases, systems):
    result = {}
    for name in sorted(next(iter(systems.values()))):
        values = [r[name] for r in systems.values()]
        lines = [
            x
            for row in cases.values()
            for tag, a in row.items()
            if tag.split(".")[0] == name
            for x in a["events"].values()
        ]
        result[name] = {
            "n": len(lines),
            "routes": dict(Counter(q["route"] for q in lines)),
            "supported": sum(v["supported"] for v in lines),
            "mean": {m: c.mean(v[m] for v in values) for m in c.METRICS},
            "median": c.median(v["nmse"] for v in values),
            "max": max(v["nmse"] for v in values),
        }
    return result


def _changes(cases):
    output = {}
    for left, right in c.CONTRASTS:
        a, b = [], []
        for table in cases.values():
            for tag, values in table.items():
                method, suffix = tag.split(".")
                if method == left:
                    a.append(values)
                    b.append(table[right + "." + suffix])
        x, y = (
            [q["events"][slot] for q in block for slot in c.SLOTS] for block in (a, b)
        )
        output[left + "-" + right] = {
            "fits": c.counts([q["nmse"] for q in a], [q["nmse"] for q in b]),
            "events": c.counts([q["nmse"] for q in x], [q["nmse"] for q in y]),
            "same_curve": sum(
                q["curve"] == r["curve"] for q, r in zip(x, y, strict=True)
            ),
            "same_service": sum(
                q["served"] == r["served"] for q, r in zip(x, y, strict=True)
            ),
            "support_lost": sum(
                r["supported"] and not q["supported"] for q, r in zip(x, y, strict=True)
            ),
            "support_gained": sum(
                q["supported"] and not r["supported"] for q, r in zip(x, y, strict=True)
            ),
        }
    return output


def run(
    public,
    root,
    dest,
    training,
    issued,
    submission,
    release,
    release_sha,
    answer,
    answer_sha,
    scored,
    scored_sha,
    *,
    verify=False,
):
    """Bind rosters, truth and independent scoring before arithmetic."""
    if any(dest.resolve().is_relative_to(path.resolve()) for path in (public, root)):
        raise ValueError("Separate evaluation")
    evidence = set(_digests(intake._locked(release, release_sha)))
    if not {issued, scored_sha, answer_sha} <= evidence:
        raise ValueError("Not included in the joint scoring release")
    lock, record, rows = _roster(root, issued, training, submission)
    items = registry.cases(public, lock["manifest"])
    frames = intake._locked(answer, answer_sha)["systems"]
    official = intake._locked(scored, scored_sha)["cases"]
    if items.keys() != frames.keys() or items.keys() != official.keys():
        raise ValueError("Changed system list")
    seal = p.save(
        dest / "plan.json",
        {
            "registration": release_sha,
            "training": training,
            "issued": issued,
            "submission": submission,
            "answer": answer_sha,
            "independent": scored_sha,
            "methods": {
                q.__name__: ids.sha(Path(q.__file__)) for q in (intake, c, registry)
            }
            | {"program": ids.sha(Path(__file__))},
        },
        verify=verify,
    )
    families, table, seals = {}, {}, {}
    discrepancies = []
    for key in sorted(items, reverse=verify):
        item = items[key]
        registry.packet_identity(public, item)
        packet, _ = registry.public_paths(public, item)
        question = intake._locked(
            public / item["schedules"], item["sha256"]["schedules"]
        )
        if question["packet"] != packet.name:
            raise ValueError("Different packet")
        batch = intake._factorial(question["batch"])
        domains = {
            q["name"]: q["domain"]
            for q in p.read(packet / "task.json")["value"]["channels"]
            if q["role"] == "targets"
        }
        scales = c.variances(p.read(packet / "train.json")["value"]["rows"])
        frame = frames[key]
        families[key] = frame["family"]
        if scales.keys() != domains.keys() or any(
            not isclose(v, frame["training_variance"][k], rel_tol=1e-11)
            for k, v in scales.items()
        ):
            raise ValueError("Wrong training scale")
        table[key] = {}
        for tag in sorted(lock["arms"], reverse=verify):
            name = key + "/" + tag.split(".")[1]
            table[key][tag] = _one(
                root,
                rows[key, tag],
                lock["jobs"][name],
                record,
                question,
                batch,
                domains,
                scales,
                frame["targets"],
            )
        discrepancies.append(_compare(table[key], official[key]))
        seals[key] = p.save(
            dest / "cases" / (key + ".json"),
            {
                "plan": seal,
                "system": key,
                "scales": scales,
                "family": families[key],
                "scores": table[key],
            },
            verify=verify,
        )
    # Canonical ordering keeps every summary and resample identical on reverse replay.
    cases = {k: dict(sorted(table[k].items())) for k in sorted(table)}
    systems = c.aggregate(cases)
    report = {
        "plan": seal,
        "cases": seals,
        "systems": systems,
        "families": families,
        "comparisons": sum(v[0] for v in discrepancies),
        "largest_gap": max(v[1] for v in discrepancies),
        "policies": _measure(cases, systems),
        "changes": _changes(cases),
        **c.compare(systems, families),
    }
    return p.save(dest / "result.json", report, verify=verify)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    fields = (
        "public root dest training issued submission release release-sha "
        "answer answer-sha scored scored-sha"
    )
    for flag in fields.split():
        parser.add_argument(
            "--" + flag,
            required=True,
            type=Path
            if flag in ("public", "root", "dest", "release", "answer", "scored")
            else str,
        )
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
