"""Recount the training study from decisions. Never open a forecast directory."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from math import fsum, isclose, isfinite
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.information_revision import tables, upstream
from scripts.separate_protection import policy, release

MEASURES = ("nmse", "D", "S", "merit", "worst")
PARTS = (
    "clock_mean",
    "clock_variation",
    "start_mean",
    "start_variation",
    "level_shape",
    "pair_shape",
    "level_peak",
    "pair_peak",
    "response",
)


def require(condition: bool):
    if not condition:
        raise ValueError("Conflicting training or accounting evidence")


def same(a, b):
    require(isclose(a, b, abs_tol=1e-13, rel_tol=1e-10))


def grouped(split, values, scores):
    """Verify both decompositions and independently reconstruct the scalar caps."""
    out = defaultdict(list)
    bad = []
    for k, a, b, c in zip(
        split["names"], split["values"], values, split["limits"], strict=True
    ):
        name = k.split("/")[0]
        require(all(isfinite(x) and x >= 0 for x in (a, b, c)))
        if name in ("nmse", "shape"):
            width = 1e-10 * max(1.0, a)
        elif name in ("event", "peak_error", "pair_error") or name.startswith("match_"):
            width = max(1e-4, 0.05 * a)
        else:
            width = max(1e-6, 0.01 * a)
        same(c, a + width)
        out[name].append(b)
        if b > c:
            bad.append(k)
    means = {k: fsum(v) / len(v) for k, v in out.items()}
    for pre in ("clock", "start"):
        same(scores["nmse"], means[pre + "_mean"] + means[pre + "_variation"])
    for name in ("event", "nmse"):
        same(means[name], scores["nmse"])
    same(scores["S"], means["shape"])
    same(scores["merit"], scores["nmse"] + (scores["D"] + scores["S"]) / 4)
    return {k: means.get(k) for k in PARTS}, bad


def summarize_trial(prior, trial):
    scores = trial.get("scores", {})
    values = trial.get("values")
    if values is None:
        require(trial["common"])
        return dict.fromkeys(PARTS)
    summary, bad = grouped(prior["split"], values, scores)
    exceptional = ("time/", "quiet_")
    require(set(bad) == {k for k in trial["separate"] if not k.startswith(exceptional)})
    if not trial["common"]:
        a = prior["metrics"]
        t = trial["point"]
        require(t["admissible"] and not t["rejected"] and not t["result"]["issues"])
        require(not set(trial["probes"]) - set(prior["failed"]))
        require(not prior["boundary"]["verified"] or t["boundary"]["verified"])
        require(all(q["passed"] for q in t["ablation"]))
        require(trial.get("inherited", {}).get("admissible", True))
        require(
            a["merit"] - scores["merit"] > 1e-10 * max(1, a["merit"], scores["merit"])
        )
        require(scores["S"] - a["S"] <= 1e-10 * max(1, a["S"], scores["S"]))
        for name in ("worst", "nmse"):
            require(scores[name] <= a[name] + max(1e-4, 0.05 * a[name]))
        original = prior["split"]["captures"]["rows"]
        for before, after in zip(original, t["shape"]["rows"], strict=True):
            if before["captured"]:
                require(after["captured"])
                for key in ("own_direction", "signed_at_peak"):
                    require(not before[key] or after[key])
    return summary


def _select(a, arm):
    if not a["invited"] or arm == policy.PRIOR:
        return None
    mode, extra = policy.OPTIONS[arm]
    options = [
        record
        for record in a["attempts"][mode]["endpoints"]
        if not record["common"] and not (extra and record["separate"])
    ]
    if options:
        return min(
            options,
            key=lambda r: (
                r["scores"]["merit"],
                r["scores"]["nmse"],
                r["point"]["slot"],
            ),
        )
    return None


def training_rows(root, job, record):
    home = root / "jobs" / job
    case = p.load(home / "case.json", record["decision"])
    run = p.load(home / "work/study/complete.json", record["work"])
    info = case["completion"]
    prior = info.get("prior")
    baseline = upstream.model(home, case, "prior")
    yield (
        "jobs",
        {
            "job": job,
            "status": info["status"],
            "invited": info["invited"],
            "wall_seconds": run["wall_ns"] / 1e9,
            "cpu_seconds": run["cpu_ns"] / 1e9,
            "interrupted": run["interrupted"],
            "probe_count": len(prior["probes"]) if prior else 0,
            "fail_count": len(prior["failed"]) if prior else 0,
            "original": info["original"],
            "upstream_optional": case["inherited_work"],
        },
    )
    for key, b in sorted(info["attempts"].items()):
        path = root / "attempts" / "times" / (b["plan"] + ".json")
        timing = p.load(path) if path.exists() else {}
        require(not timing or timing["fit"] == b["receipt"])
        yield (
            "work",
            {
                "job": job,
                "search": key,
                "stamp": b["plan"],
                "fit": b["receipt"],
                "status": b["status"],
                "seconds": timing.get("seconds"),
                **{
                    k: b["work"][k]
                    for k in ("cap", "calls", "audits", "unstable", "feasible")
                },
                **b["checks"],
            },
        )
        for i, r in enumerate(b["endpoints"]):
            parts = summarize_trial(prior, r)
            yield (
                "points",
                {
                    "job": job,
                    "search": key,
                    "index": i,
                    "slot": r["point"]["slot"],
                    "ordinary_pass": not r["common"],
                    "strict_pass": not (r["common"] or r["separate"]),
                    "ordinary_veto": r["common"],
                    "extra_veto": r["separate"],
                    **{k: r.get("scores", {}).get(k) for k in MEASURES},
                    **parts,
                },
            )
    for arm in policy.ARMS:
        chosen = _select(info, arm)
        route = upstream.model(home, case, arm)
        point = route["selected"]
        require((chosen is None) == (baseline == route))
        require((chosen is None) == (info["winners"][arm] is None))
        if chosen:
            require(point == chosen["point"])
            require(point["slot"] == info["winners"][arm])
            require(point["model"] == baseline["selected"]["model"])
            require(point["addition"] == baseline["selected"]["addition"])
            require(route["alternatives"] == baseline["alternatives"])
            require(not baseline["supported"] or route["supported"])
        scores, parts, shape = {}, dict.fromkeys(PARTS), {}
        bound = None
        if point:
            scores = {
                "nmse": point["result"]["loss"],
                "worst": max(point["result"]["per_event"]),
            }
        if prior:
            scores = chosen["scores"] if chosen else prior["metrics"]
            same(scores["nmse"], point["result"]["loss"])
            shape = point["shape"] if chosen else prior["split"]["captures"]
            bound = (point["boundary"] if chosen else prior["boundary"])["verified"]
            vals = chosen["values"] if chosen else prior["split"]["values"]
            parts, _ = grouped(prior["split"], vals, scores)
        yield (
            "choices",
            {
                "job": job,
                "arm": arm,
                "invited": info["invited"],
                "changed": bool(chosen),
                "slot": info["winners"][arm],
                "model": case["models"][arm]["model"],
                "primary": route["primary"],
                "supported": route["supported"],
                "proof": bound,
                "separate_failures": chosen["separate"] if chosen else [],
                **{k: scores.get(k) for k in MEASURES},
                **parts,
                **{k: shape.get(k) for k in ("informative", "captured")},
            },
        )


def veto_counts(items, key):
    """Reasons can overlap. Count a category at most once per point."""
    return dict(
        Counter(
            reason
            for row in items
            for reason in sorted({item.split("/")[0] for item in row[key]})
        )
    )


def count(rows):
    work = rows["work"]
    points = rows["points"]
    logical = len(work)
    unique = {v["stamp"]: v for v in work}
    require(len(points) == sum(q["audits"] for q in work))
    require(logical == 3 * sum(j["invited"] for j in rows["jobs"]))
    require(len(rows["choices"]) == len(policy.ARMS) * len(rows["jobs"]))
    durations = [v["seconds"] for v in unique.values() if v["seconds"] is not None]
    out = {
        "status": dict(Counter(r["status"] for r in rows["jobs"])),
        "timed_unique": len(durations),
        "unique_optimizer_seconds": fsum(durations),
        "assignment_cpu_seconds": fsum(q["cpu_seconds"] for q in rows["jobs"]),
        "restarted": sum(q["interrupted"] for q in rows["jobs"]),
        "baseline_probes": sum(q["probe_count"] for q in rows["jobs"]),
        "baseline_failures": sum(q["fail_count"] for q in rows["jobs"]),
        "arms": {},
        "objectives": {},
    }
    for name, items in (("logical", work), ("unique", unique.values())):
        out[name] = {
            "starts": len(items),
            **{
                k: sum(v[k] for v in items)
                for k in ("cap", "calls", "audits", "unstable", "feasible")
            },
        }
    for name in ("levels", "joint", "guided"):
        trials = [r for r in work if r["search"] == name]
        children = [r for r in points if r["search"] == name]
        qualified = [r for r in children if r["ordinary_pass"]]
        out["objectives"][name] = {
            "starts": len(trials),
            "at_cap": sum(q["calls"] == q["cap"] for q in trials),
            "status": dict(Counter(v["status"] for v in trials)),
            **{
                k: sum(v[k] for v in trials)
                for k in (
                    "calls",
                    "audits",
                    "unstable",
                    "reviews",
                    "probes",
                    "removals",
                )
            },
            "ordinary": len(qualified),
            "separate": sum(r["strict_pass"] for r in qualified),
            "ordinary_vetoes": veto_counts(children, "ordinary_veto"),
            "extra_vetoes_after_ordinary": veto_counts(qualified, "extra_veto"),
        }
    for arm in policy.ARMS:
        pool = [r for r in rows["choices"] if r["arm"] == arm]
        changed = [r for r in pool if r["changed"]]
        out["arms"][arm] = {
            "assignments": len(pool),
            "changed": len(changed),
            "changed_systems": sorted({r["job"].split("/")[0] for r in changed}),
            "rejected_by_separate": sum(bool(r["separate_failures"]) for r in changed),
            "reasons": veto_counts(changed, "separate_failures"),
            "proof_on_changes": sum(bool(r["proof"]) for r in changed),
            "supported": sum(bool(r["supported"]) for r in pool),
            "captured": sum(r["captured"] or 0 for r in pool),
            "informative": sum(r["informative"] or 0 for r in pool),
        }
    return out


def run(base: Path, study: str, dest: Path, *, verify=False):
    ref = release.training(base, study, verify=True)
    receipt = p.load(base / "release-inputs.json", ref)
    meta = p.save(
        dest / "plan.json",
        {"source": p.sha(Path(__file__)), "release": ref, "name": study},
        verify=verify,
    )
    summary = {}
    for tag, rec in sorted(receipt["training"].items()):
        root = base / tag
        training = p.load(root / "training/lock.json", rec["artifact"])
        rows = defaultdict(list)
        for name, q in sorted(training["jobs"].items()):
            for table, r in training_rows(root, name, q):
                rows[table].append(r)
        summary[tag] = {
            "metrics": count(rows),
            "files": {
                k: tables._csv(dest / tag / (k + ".csv"), v, verify)
                for k, v in rows.items()
                if v
            },
        }
    return p.save(dest / "index.json", {"plan": meta, "panels": summary}, verify=verify)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("base", "dest"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--study", choices=tuple(release.STUDIES), required=True)
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
