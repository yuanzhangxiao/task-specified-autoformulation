"""Replay all policies on committed schedules only. Keep rejected attempts auditable."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.joint_construction import deploy as domain
from scripts.model_discovery import forecast
from scripts.protected_functions import issue as previous
from scripts.scratch_transfer import issue as original
from scripts.scratch_transfer import registry
from scripts.scratch_transfer import study as jobs
from scripts.verification_feedback import revise

from . import backup, deploy, study


def check(b, packet, question, route, responses, history):
    """Disallow silent skips, changes of identity, mixtures or unsupported credit."""
    expected = forecast.validate(b, packet, question)
    ids.exact(responses, set(expected))
    ids.exact(history, set(expected))
    order = [route["primary"], *backup.verify(route), "persistence"]
    for slot, q in expected.items():
        entry = responses[slot]
        f = entry["forecast"]
        curve = f["curve"]
        bad = history[slot]
        changed = bool(bad)
        if (
            entry["design"] != ids.content_hash(q)
            or f["selected"] != order[0]
            or len(bad) >= len(order)
            or [r["id"] for r in bad] != order[: len(bad)]
            or any(not r["issues"] for r in bad)
            or f["issues"] != (bad[0]["issues"] if bad else [])
            or f["served"] != order[len(bad)]
            or curve["fallback"] is not changed
            or f["supported"] is not (route["supported"] and not changed)
            or curve["time"] != q["time"]
            or domain.check(b, q, curve["targets"])
            or any(curve["targets"][n][0] != v for n, v in q["initial"].items())
            or (
                f["served"] == "persistence"
                and curve["targets"] != domain.constant(q, b)
            )
        ):
            raise ValueError("Changed forecast, domain or service order")


def preserved(primary, other):
    """A safety net can alter only a failed rollout. Its trigger cannot change."""
    ids.exact(other, set(primary))
    for slot, row in primary.items():
        a, b = row["forecast"], other[slot]["forecast"]
        if any(a[k] != b[k] for k in ("selected", "supported", "issues")) or (
            not a["issues"] and row != other[slot]
        ):
            raise ValueError("Changed valid prediction or primary failure")


def _copy(source, target, files, verify):
    """Publish a byte-identical copy of every already verified comparator."""
    inherited = {}
    for item in files:
        src = source / item["path"]
        dst = target / item["path"]
        if ids.sha(src) != item["sha256"]:
            raise ValueError("Invalid inherited forecast")
        body = p.load(src)
        revise.record(dst.parent, "forecasts", body, verify)
        if ids.sha(dst) != item["sha256"]:
            raise ValueError("Comparator forecast changed")
        inherited[item["arm"]] = body["responses"]
    return inherited


def _one(j, protected, root, initial, prior, current, path, verify, retrospective):
    if ids.sha(path[0]) != path[1]:
        raise ValueError("Changed schedule")
    files = previous._one(
        j, initial, prior, path[0], protected, verify or retrospective
    )
    target = root / "issued"
    responses = _copy(protected / "issued", target, files, verify)
    log = {}
    if j.rep is None:
        return {"files": files, "logs": log}
    folder = root / "fits" / j.name
    summary = p.load(folder / "result.json", current["result"])
    t, _ = forecast.model(
        j.packet, j.home / "frozen", current["models"][f"frozen.s{j.rep}"]
    )
    question = p.read(path[0])
    for arm in sorted(current["primary"], reverse=verify):
        key = arm.split(".")[0]
        pin = current["models"][arm]
        route = p.load(folder / "models" / (key + ".json"), pin)
        choice = summary["decisions"][key]
        if (
            route["arm"] != arm
            or route["mode"] != key
            or route["inputs"] != j.commitment
            or route["packet"] != j.packet.name
            or route["result"] != current["result"]
            or summary["assignment"] != current["assignment"]
            or route["primary"] != current["primary"][arm]
            or backup.verify(route) != current["replacements"][arm]
            or choice
            != {
                "primary": route["primary"],
                "supported": route["supported"],
                "replacements": current["replacements"][arm],
            }
        ):
            raise ValueError("Changed route")
        answers, history = deploy.batch(t, j.packet.name, route, question, verify)
        check(t.brief, j.packet.name, question, route, answers, history)
        responses[arm] = answers
        dest = target / j.case / arm
        receipt = revise.record(
            dest,
            "forecasts",
            {
                "model": pin,
                "questions": ids.content_hash(question),
                "responses": answers,
                "runtime": ids.sha(Path(deploy.__file__)),
            },
            verify,
        )
        log[arm] = p.save(
            root / "service" / j.case / (arm + ".json"),
            {"forecast": receipt, "model": pin, "rejected": history},
            verify=verify,
        )
        filename = dest / "forecasts.json"
        files.append(
            {
                "id": j.case,
                "arm": arm,
                "path": filename.relative_to(target).as_posix(),
                "sha256": ids.sha(filename),
            }
        )
    for arm in backup.ARMS:
        source = "compact" if arm == "combined" else "routed"
        ref = f"{source}.s{j.rep}"
        target_arm = f"{arm}.s{j.rep}"
        if arm in backup.EXTRA or current["primary"][target_arm] == summary["parent"]:
            preserved(responses[ref], responses[target_arm])
    return {"files": files, "logs": log}


def run(
    panel: Path,
    reference: Path,
    protected: Path,
    root: Path,
    pin: str,
    workers: int,
    *,
    verify=False,
    previous_issue=None,
):
    lock, prior, base, all_jobs = study.load_lock(
        panel, reference, protected, root, pin
    )
    old = protected / "issued/lock.json"
    if old.exists() and not previous_issue:
        raise ValueError("Prior submission needs an external checksum")
    if previous_issue and ids.sha(old) != previous_issue:
        raise ValueError("Wrong historical pin")
    paths = {}
    for case, item in registry.cases(panel, lock["manifest"]).items():
        route = panel / item["schedules"]
        if route.resolve() != panel.resolve() / item[
            "schedules"
        ] or not route.resolve().is_relative_to(panel.resolve()):
            raise ValueError("Unexpected schedules path")
        paths[case] = route, item["sha256"]["schedules"]
    if verify:
        all_jobs.reverse()
    done = jobs.run_jobs(
        _one,
        all_jobs,
        lambda j: (
            protected,
            root,
            base["jobs"][j.name],
            prior["jobs"][j.name],
            lock["jobs"][j.name],
            paths[j.case],
            verify,
            bool(previous_issue),
        ),
        workers,
    )
    records = sorted(
        (r for v in done.values() for r in v["files"]),
        key=lambda r: (r["id"], r["arm"]),
    )
    if [(r["id"], r["arm"]) for r in records] != sorted(
        (n, a) for n in paths for a in lock["arms"]
    ):
        raise ValueError("Incomplete submission")
    body = {
        "version": 1,
        "manifest_sha256": lock["manifest"],
        "arms": lock["arms"],
        "records": records,
    }
    if previous_issue:
        inherited = [r for r in records if r["arm"] in prior["arms"]]
        if p.read(old) != body | {"records": inherited, "arms": prior["arms"]}:
            raise ValueError("Changed historical comparison")
    if study.version() != lock["method"]:
        raise ValueError("Method changed while issuing")
    folder = root / "issued"
    receipt = p.save(
        folder / "submission.json",
        {
            "training": pin,
            "submission": body,
            "repeat": previous_issue,
            "logs": {k: v["logs"] for k, v in done.items()},
        },
        verify=verify,
    )
    return {
        "records": len(records),
        "receipt": receipt,
        "lock_sha256": original._plain(folder / "lock.json", body) if verify else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    study.arguments(parser)
    parser.add_argument("--previous-issue")
    print(json.dumps(run(**vars(parser.parse_args())), sort_keys=True))


if __name__ == "__main__":
    main()
