"""Sensitivity of the level-loss comparison to subdivision at fixed parameters."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths import integrate
from scripts.graph_release import locks
from scripts.information_revision import resolution, tables, upstream
from scripts.model_discovery import inputs
from scripts.robust_transfer import backup
from scripts.robust_transfer.surgery import Seed
from scripts.scratch_transfer import registry
from scripts.separate_protection import policy, release

from .ledger import require, same

NOTE = "4475a9d9748266b8a338052316d7069e6a6918f2f55a9b32d175a8851373acc1"


def direction(x, y):
    if x is None or y is None:
        return "unresolved"
    if abs(x - y) <= 1e-10 * max(1, x, y):
        return "tie"
    return "higher" if x > y else "lower"


def refine(t, point):
    """No interpolation of the reference or change to the physical horizon."""
    require(point["result"].get("factor", 1) == 1 and integrate.FINE == 8)
    seed = Seed.parent(point)
    out = {}
    for factor in (1, 2, 4):
        try:
            values = resolution.values(t, seed, factor)
            loss = t.loss(values)["loss"]
        except (ArithmeticError, RuntimeError) as exc:
            out[str(8 * factor)] = {"error": type(exc).__name__, "loss": None}
        else:
            out[str(8 * factor)] = {"error": None, "loss": float(loss)}
    same(out["8"]["loss"], point["result"]["loss"])
    return out


def cached(t, point, home, method, verify):
    stamp = p.digest([method, t.rows, t.brief.keys, backup.identity(point)])
    path = home / (stamp + ".json")
    if not path.exists() and not verify:
        p.save(path, locks.plain({"stamp": stamp, "grid": refine(t, point)}))
    obj = p.load(path)
    require(obj["stamp"] == stamp)
    return {
        "stamp": stamp,
        "receipt": p.digest(obj),
        **{k: entry["loss"] for k, entry in obj["grid"].items()},
    }


def compare(a, b):
    out = {}
    for key in ("8", "16", "32"):
        v, w = a[key], b[key]
        sign = direction(v, w)
        out["direction_" + key] = sign
        out["delta_" + key] = v - w if sign != "unresolved" else None
    ok = all(out["direction_" + k] != "unresolved" for k in ("8", "16", "32"))
    out["complete"] = ok
    out["reversal"] = ok and len({out["direction_" + k] for k in ("8", "16", "32")}) > 1
    if ok:
        shift = abs(out["delta_32"] - out["delta_8"])
        out["abs_shift"] = shift
        out["as_large"] = shift >= abs(out["delta_8"]) and shift > 0
    else:
        out["abs_shift"] = out["as_large"] = None
    return out


def report(rows):
    complete = [r for r in rows if r["complete"]]
    return {
        "changed": len(rows),
        "unavailable": len(rows) - len(complete),
        "sign_changes": sum(r["reversal"] for r in complete),
        "at_least_delta": sum(r["as_large"] for r in complete),
        "max_shift": max((r["abs_shift"] for r in complete), default=None),
        "original": dict(Counter(r["direction_8"] for r in rows)),
        "finest": dict(Counter(r["direction_32"] for r in rows)),
    }


def run(
    base: Path,
    tag: str,
    public: Path,
    pin: str,
    dest: Path,
    note: Path,
    *,
    verify=False,
):
    require(p.sha(note) == NOTE)
    lock = p.load(base / "release-inputs.json")
    require(p.sha(base / "release-inputs.json") == pin)
    rec = lock["training"][tag]
    folder = base / tag
    train = p.load(folder / "training/lock.json", rec["artifact"])
    require(train["method"] == lock["method"] == p.digest(release.method.version()))
    packets = registry.cases(public, train["manifest"])
    method = p.save(
        dest / "plan.json",
        {
            "input": pin,
            "tag": tag,
            "note": NOTE,
            "source": p.sha(Path(__file__)),
            "resolution": p.sha(Path(resolution.__file__)),
        },
        verify=verify,
    )
    rows = []
    for job, detail in sorted(train["jobs"].items(), reverse=verify):
        root = folder / "jobs" / job
        case = p.load(root / "case.json", detail["decision"])
        info = case["completion"]
        if not info["invited"]:
            continue
        packet = packets[job.split("/")[0]]
        problem = inputs.load(*registry.public_paths(public, packet))
        require(
            problem.identity
            == case["inputs"]
            == registry.packet_identity(public, packet)
        )
        scores = {}
        for arm in policy.ARMS:
            point = upstream.model(root, case, arm)["selected"]
            scores[arm] = cached(problem.data, point, dest / "curves", method, verify)
            n = info["winners"][arm]
            if n is None:
                require(scores[arm] == scores[policy.PRIOR])
                failures = []
            else:
                name, _ = policy.OPTIONS[arm]
                winner = [
                    e
                    for e in info["attempts"][name]["endpoints"]
                    if e["point"] == point
                ]
                require(len(winner) == 1)
                failures = winner[0]["separate"]
            rows.append(
                {
                    "job": job,
                    "arm": arm,
                    "changed": n is not None,
                    "only_nmse": failures == ["nmse/0"],
                    **scores[arm],
                    **compare(scores[arm], scores[policy.PRIOR]),
                }
            )
    rows.sort(key=lambda r: (r["job"], r["arm"]))
    summary = {
        k: report([r for r in rows if r["arm"] == k and r["changed"]])
        for k in policy.OPTIONS
    }
    summary["guided_nmse_only"] = report(
        [r for r in rows if r["only_nmse"] and r["arm"] == "guided"]
    )
    table = tables._csv(dest / "grid.csv", rows, verify) if rows else None
    return p.save(
        dest / "index.json",
        {
            "plan": method,
            "report": summary,
            "table": table,
            "unique": len({r["stamp"] for r in rows}),
        },
        verify=verify,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("base", "public", "dest", "note"):
        cli.add_argument("--" + key, required=True, type=Path)
    for key in ("tag", "pin"):
        cli.add_argument("--" + key, required=True)
    cli.add_argument("--verify", action="store_true")
    print(run(**vars(cli.parse_args())))


if __name__ == "__main__":
    main()
