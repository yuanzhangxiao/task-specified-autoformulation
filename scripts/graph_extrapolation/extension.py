"""Measure the effect of permitting constant subintervals, after the split is fixed."""

from __future__ import annotations

from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import batch, issue, score
from scripts.graph_choice import selection
from scripts.graph_findings import replay
from scripts.graph_release import locks, release

from . import compare, plateau, train


def choices(root, source, paths, plans, stamp):
    """Only replay an existing fitted model. A missing fit is an error."""
    key = sealed_read(source / "families.json")
    jobs = list(plateau.jobs(paths, plans))
    bodies = {tag: extra for tag, _, extra in jobs}
    token = locks.pin(
        source / "training", {"plan": stamp, "evidence": bodies}, plateau.identity()
    )
    if key["training"] != token or set(key["records"]) != {
        t + "/" + k for t in bodies for k in plateau.FAMILIES
    }:
        raise ValueError("Candidate set changed")
    decisions = {}
    for tag, rows, evidence in jobs:
        base, _, orig = compare._path(root / tag)
        if not plateau.gate(base):
            decisions[tag] = {"use": None, "reason": "unrelated abstention"}
            continue
        models = {}
        for kind, fn in plateau.FAMILIES.items():
            folder = source / tag / kind
            receipt = sealed_read(folder / "comparison.json")
            expected = locks.pin(
                folder,
                {
                    "training": content_hash(rows),
                    "family": fn.POLICY,
                    "segments": evidence,
                },
                plateau.identity(),
            )
            r = receipt["value"]
            if (
                receipt["plan"] != expected
                or r["training"] != content_hash(rows)
                or content_hash(r) != key["records"][tag + "/" + kind]
            ):
                raise ValueError("Fitted family changed")
            fn.verify_history(folder, r)
            models[kind] = r["model"]
        decisions[tag] = {
            "use": plateau.choose(models),
            "models": models,
            "risk": {
                k: selection.risk(v) for k, v in models.items() if "failure" not in v
            },
            "domains": base["ctx"]["fit"]["channel_scope"]["domains"],
            "sd": base["decision"]["scales"],
            "original": orig["artifact_sha256"],
        }
    return key, decisions


def predict(d, request):
    attempts = {}
    for kind, model in d["models"].items():
        if "failure" in model:
            continue

        def solve(k=kind, m=model):
            return plateau.FAMILIES[k].predict(m, request), {}

        attempts[kind] = issue._attempt(solve, request, d["domains"])
    order = [d["use"], *sorted(attempts)]
    method = next(
        (k for k in order if attempts.get(k, {}).get("status") == "forecast"), None
    )
    return {"design": content_hash(request), "method": method, "attempts": attempts}


def audit(d, request, event):
    if content_hash(request) != event["design"]:
        raise ValueError("Request differs")
    errors = {}
    for kind, item in event["attempts"].items():
        if item["status"] == "forecast":
            y = replay.loop(d["models"][kind], request, inhibitor=kind == "cycle")
            gap = max(replay.difference(item["predicted"], y, d["sd"]).values())
            if gap > 1e-3:
                raise ValueError("Forecast replay failed")
            errors[kind] = gap
    return errors


def compare_all(records, observations, decisions, curves):
    """Match by packet, group and event, accounting for all fallback cases."""
    results = []
    seen = set()
    for row in records:
        packet, fold, k = row["packet"], row["fold"], row["event"]
        tag = packet + "/" + fold
        identity = (packet, k)
        if identity in seen:
            raise ValueError("Duplicate event")
        seen.add(identity)
        old = row["scores"]["selected"]
        item = {
            "packet": packet,
            "fold": fold,
            "event": k,
            "before": old,
            "after": old,
            "previous": row["methods"]["selected"],
            "method": row["methods"]["selected"],
            "changed": False,
        }
        if tag in curves:
            d = decisions[tag]
            if k not in curves[tag]:
                raise ValueError("Missing forecast")
            new = curves[tag][k]
            obs = observations[identity]
            metrics = {
                arm: score.error(obs, a, d["sd"]) for arm, a in new["attempts"].items()
            }
            item.update(
                {"alternatives": metrics, "fallback": new["method"] != d["use"]}
            )
            if new["method"]:
                item.update(
                    {
                        "after": metrics[new["method"]],
                        "method": new["method"],
                        "changed": True,
                    }
                )
        results.append(item)
    if seen != observations.keys():
        raise ValueError("Incomplete input group scores")
    return results


def summary(results):
    """Always include the original forecasts when no extra model was eligible."""
    delta = [
        r["after"]["nmse"] - r["before"]["nmse"]
        for r in results
        if r["after"]["nmse"] is not None and r["before"]["nmse"] is not None
    ]
    return {
        "total": len(results),
        "paired": len(delta),
        "changed": sum(r["changed"] for r in results),
        "better": sum(v < -1e-10 for v in delta),
        "worse": sum(v > 1e-10 for v in delta),
        **{
            stage: fmean(x[stage]["nmse"] for x in results)
            if len(delta) == len(results)
            else None
            for stage in ("before", "after")
        },
    }


def run(root, out, source, original, paths, count):
    directories = [root, out, source, original, *paths]
    if any(
        i != j and p.resolve().is_relative_to(q.resolve())
        for i, p in enumerate(directories)
        for j, q in enumerate(directories)
    ):
        raise ValueError("Require disjoint source and result directories")
    with _lock(root), _lock(source), _lock(original), _lock(out):
        stamp, plans = train.plan(root, paths, count)
        primary = train.check(root, plans, stamp)
        if train.plan(source, paths, count)[0] != stamp:
            raise ValueError("Different input groups")
        key, decisions = choices(root, source, paths, plans, stamp)
        method = {
            "forecast": compare.identity(),
            "supplement": plateau.identity(),
            "study": content_hash(Path(__file__).read_text()),
        }
        pin = locks.pin(
            out,
            {
                "primary": primary["artifact_sha256"],
                "addition": key["artifact_sha256"],
                "decisions": decisions,
            },
            method,
        )
        candidates = {t: d for t, d in decisions.items() if d["use"]}
        requests = {
            t: batch.requests(release.packet(p)[1], job["omit"])
            for t, p, job in train.cases(paths, plans)
            if t in candidates
        }
        curves = {}
        for tag, d in candidates.items():

            def make(t=tag, a=d):
                return {k: predict(a, r) for k, r in requests[t].items()}

            curves[tag] = locks.stage(
                out / tag, "forecasts", content_hash([pin, tag, requests[tag]]), make
            )
            if curves[tag].keys() != requests[tag].keys():
                raise ValueError("Unexpected subset")
        report = sealed_write(
            out / "issued.json",
            {"plan": pin, "records": {t: content_hash(q) for t, q in curves.items()}},
        )

        def verify():
            return {
                t: {
                    k: audit(candidates[t], requests[t][k], item)
                    for k, item in curves[t].items()
                }
                for t in curves
            }

        checks = locks.stage(out, "verified", report["artifact_sha256"], verify)
        # Read the existing outcomes only after the supplementary forecasts are fixed.
        baseline = sealed_read(original / "issued.json")
        oldpin = locks.pin(
            original, {"decisions": primary["artifact_sha256"]}, compare.identity()
        )
        if (
            baseline["plan"] != oldpin
            or baseline["records"].keys() != primary["decisions"].keys()
        ):
            raise ValueError("Forecasts are not for these subsets")
        control = compare.evaluate(root, original, paths, plans, baseline)
        old = sealed_read(original / "scores.json")
        if old["issued"] != baseline["artifact_sha256"] or any(
            old[k] != v for k, v in control.items()
        ):
            raise ValueError("Original scores changed")
        records = {
            (p.name, r["trajectory_id"]): r for p in paths for r in release.packet(p)[1]
        }
        results = compare_all(control["events"], records, decisions, curves)
        stats = {
            p.name: summary([r for r in results if r["packet"] == p.name])
            for p in paths
        }
        return sealed_write(
            out / "scores.json",
            {
                "issued": report["artifact_sha256"],
                "baseline": old["artifact_sha256"],
                "verified": checks,
                "events": results,
                "packets": stats,
                "overall": summary(results),
            },
        )


if __name__ == "__main__":
    p = train.parser()
    for field in ("out", "source", "original"):
        p.add_argument("--" + field, type=Path, required=True)
    a = p.parse_args()
    print(run(a.root, a.out, a.source, a.original, a.paths, a.groups)["overall"])
