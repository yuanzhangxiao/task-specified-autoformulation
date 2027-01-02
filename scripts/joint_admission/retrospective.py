"""Score only already-released synthetic controls, using locked training choices."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.graph_completion import selector
from scripts.graph_release import locks
from scripts.information_revision import serve, tables, upstream
from scripts.model_discovery import inputs
from scripts.robust_transfer import backup
from scripts.scratch_transfer import registry

from . import method, policy, shape_audit


def _batch(t, services, old, stamp, forward):
    """Replay unchanged routes once, checking exact curve and service parity."""
    current = {}
    cache = {}
    for arm, route in services.items():
        key = p.digest(route)
        if key not in cache:
            cache[key] = {
                k: {"forecast": serve.answer(t, route, q)[0]}
                for k, q in sorted(old["questions"].items(), reverse=not forward)
            }
        current[arm] = cache[key]
    previous = {}
    for name, mapped in (("original", selector.BASE), (policy.PRIOR, "crossfit")):
        previous[name] = {}
        for i, row in enumerate(old["series"][mapped]):
            k = str(i)
            curve = {j: row[j] for j in ("targets", "fallback")} | {
                "time": old["questions"][k]["time"]
            }
            if name == policy.PRIOR:
                if curve != current[name][k]["forecast"]["curve"]:
                    raise ValueError("Changed archived forecast")
            else:
                previous[name][k] = {
                    "forecast": {
                        "curve": curve,
                        "served": "legacy-" + k if row["fallback"] else "primary",
                    }
                }
    # Old curves do not bind substitute identity here. Suppress that field
    # whenever it would require a choice of substitute.
    peaks = []
    entries = []
    for arm, predictions in {"original": previous["original"], **current}.items():
        scores, features = shape_audit.measurements(
            t.rows, old["reference"], predictions
        )
        for item in features:
            if arm == "original" and not item["primary"]:
                item["one_service"] = None
            peaks.append(stamp | {"arm": arm} | item)
        entries.append(
            stamp
            | {
                "arm": arm,
                "nmse": scores["nmse"],
                "substitutions": sum(
                    v["forecast"]["curve"]["fallback"] for v in predictions.values()
                ),
                "paired_mse": sum(q["nmse"] for q in scores["effects"].values()) / 2,
            }
        )
    return (
        entries,
        peaks,
        {k: [v[s]["forecast"]["curve"] for s in sorted(v)] for k, v in current.items()},
    )


def run(root, public, pin, prior, index, dest, *, verify=False):
    lock = p.load(root / "training/lock.json", pin)
    if lock["method"] != p.digest(method.version()):
        raise ValueError("Mismatched release")
    archive = p.load(prior / "index.json", index)
    cases = registry.cases(public, lock["manifest"])
    plan = p.save(
        dest / "plan.json",
        {
            "source": p.sha(Path(__file__)),
            "metrics": p.sha(Path(shape_audit.__file__)),
            "historical": index,
            "phase": "retrospective",
            "training": pin,
        },
        verify=verify,
    )
    stats = []
    peaks = []
    traces = {}
    for job, receipt in sorted(archive["jobs"].items()):
        original = p.load(prior / "jobs" / job / "traces.json", receipt)
        home = root / "jobs" / job
        raw = p.load(home / "case.json", lock["jobs"][job]["decision"])
        system = job.split("/")[0]
        problem = inputs.load(*registry.public_paths(public, cases[system]))
        services = {k: upstream.model(home, raw, k) for k in policy.ARMS}
        if (
            problem.identity != raw["inputs"]
            or problem.data.brief.keys != original["roles"]
            or original["plan"] != archive["plan"]
            or backup.identity(services[policy.PRIOR]["selected"])
            != original["equations"]["crossfit"]["id"]
        ):
            raise ValueError("Different problem, service or source")
        current = {}
        for name, old in sorted(original["groups"].items()):
            if name == "training":
                continue
            recorded, shapes, curves = _batch(
                problem.data, services, old, {"job": job, "batch": name}, not verify
            )
            stats.extend(recorded)
            peaks.extend(shapes)
            current[name] = curves
        traces[job] = p.save(
            dest / "jobs" / job / "curves.json",
            locks.plain({"plan": plan, "previous": receipt, "series": current}),
            verify=verify,
        )
    record = {
        "plan": plan,
        "jobs": traces,
        "files": {
            name: tables._csv(dest / (name + ".csv"), locks.plain(rows), verify)
            for name, rows in (("scores", stats), ("features", peaks))
            if rows
        },
    }
    return p.save(dest / "index.json", record, verify=verify)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("root", "public", "pin", "prior", "index", "dest"):
        parser.add_argument(
            "--" + k, required=True, type=str if k in ("pin", "index") else Path
        )
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
