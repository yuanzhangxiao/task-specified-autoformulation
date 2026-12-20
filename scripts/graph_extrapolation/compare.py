"""Issue all input-group forecasts, verify solutions, then score the full set."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import batch
from scripts.graph_choice import score
from scripts.graph_findings import replay, verify
from scripts.graph_release import locks, release
from scripts.shape_response import landmarks

from . import train

SUPPORTED = {"cycle", "compact", "protected_response", "balance", "oscillator"}


def identity():
    return {
        "constructor": train.identity(),
        "audit": {
            p.name: content_hash(p.read_text())
            for p in (
                Path(__file__),
                Path(replay.__file__),
                Path(verify.__file__),
                Path(score.__file__),
                Path(batch.__file__),
                Path(landmarks.__file__),
            )
        },
    }


def _path(root):
    return train.policy.restore(root / "selection", root / "panel", root / "compact")


def _predict(root, out, tag, stamp, pin, requests):
    """No prompt interpretation or model choice is made from new outputs."""
    fit = root / tag
    with _lock(out / tag):
        choice = sealed_read(fit / "selection/choice.json")
        if choice["artifact_sha256"] != stamp:
            raise ValueError("Fitted state changed")

        def create():
            bundle = _path(fit)
            if bundle[-1] != choice:
                raise ValueError("Selection does not bind this fitting subset")
            return {k: train.policy.one(bundle, q) for k, q in requests.items()}

        token = content_hash([pin, tag, stamp, requests])
        forecasts = locks.stage(out / tag, "forecasts", token, create)
        for k in requests:
            r = forecasts[k]
            if r["design"] != content_hash(requests[k]) or set(r["methods"]) != set(
                score.ARMS
            ):
                raise ValueError("Incomplete request")
        print("issued", tag, flush=True)
        return tag, content_hash(forecasts)


def _audit(root, out, tag, stamp, requests, pin):
    """Check the actual curves in the locked set against the fitted equations."""
    with _lock(out / tag):
        records = sealed_read(out / tag / "forecasts.json")["value"]
        if content_hash(records) != stamp:
            raise ValueError("Modified predictions")
        choice = sealed_read(root / tag / "selection/choice.json")
        sd = sealed_read(root / tag / "panel/decision.json")["scales"]
        make = verify.simulators(root / tag / "panel", choice)

        def run():
            solvers = {}
            results = {}
            for k, req in requests.items():
                rec = records[k]
                gaps = {}
                for arm in sorted(set(rec["methods"].values()) & SUPPORTED):
                    if arm not in solvers:
                        solvers[arm] = make(arm)
                    gap = max(
                        replay.difference(
                            rec["attempts"][arm]["predicted"], solvers[arm](req), sd
                        ).values()
                    )
                    if gap > 1e-3:
                        raise ValueError(f"Numerical replay disagrees at {tag}/{k}")
                    gaps[arm] = gap
                results[k] = gaps
            return results

        token = content_hash([pin, tag, stamp, requests, choice, sd])
        value = locks.stage(out / tag, "checked", token, run)
        return tag, value


def evaluate(root, out, paths, plans, issued):
    """Check complete pairs and preserve warning, raw method and target losses."""
    cases = []
    sets = {}
    for p in sorted(paths):
        rows = release.packet(p)[1]
        labels = {r["trajectory_id"]: r for r in rows}
        overlaps = set()
        current = []
        supports = landmarks.support(rows)
        pulses = supports[0]["events"] if len(supports) == 1 else {}
        for fold, f in sorted(plans[p.name]["parts"].items()):
            tag = p.name + "/" + fold
            records = sealed_read(out / tag / "forecasts.json")["value"]
            scales = sealed_read(root / tag / "panel/decision.json")["scales"]
            if (
                content_hash(records) != issued["records"][tag]
                or set(records) != set(f["omit"])
                or overlaps & set(records)
            ):
                raise ValueError("Unverified or duplicate cases")
            overlaps.update(records)
            for k, event in sorted(records.items()):
                current.append(
                    {
                        "packet": p.name,
                        "fold": fold,
                        **score.event(labels[k], event, {}, scales, pulses.get(k)),
                    }
                )
        if overlaps != set(labels):
            raise ValueError("Incomplete command coverage")
        sets[p.name] = score.summary(current)
        cases.extend(current)
    return {
        "events": cases,
        "packets": sets,
        "overall": score.summary(cases, peaks=False),
    }


def run(root, paths, count, workers, out):
    if any(
        p.resolve().is_relative_to(out.resolve())
        or out.resolve().is_relative_to(p.resolve())
        for p in [root, *paths]
    ):
        raise ValueError("Choose distinct output and source locations")
    with _lock(root), _lock(out):
        plan, plans = train.plan(root, paths, count)
        fitted = train.check(root, plans, plan)
        code = identity()
        pin = locks.pin(out, {"decisions": fitted["artifact_sha256"]}, code)
        tasks = []
        for tag, p, job in train.cases(paths, plans):
            train.complement(p, job)
            requests = batch.requests(release.packet(p)[1], job["omit"])
            tasks.append((tag, requests))
        receipts = train.execute(
            _predict,
            [(root, out, t, fitted["decisions"][t], pin, r) for t, r in tasks],
            workers,
        )
        if fitted["decisions"].keys() != receipts.keys():
            raise ValueError("Missing prediction jobs")
        issued = sealed_write(out / "issued.json", {"plan": pin, "records": receipts})
        print("frozen", issued["artifact_sha256"], flush=True)
        audits = train.execute(
            _audit,
            [
                (root, out, t, receipts[t], r, issued["artifact_sha256"])
                for t, r in tasks
            ],
            workers,
        )
        result = evaluate(root, out, paths, plans, issued)
        if (
            identity() != code
            or train.plan(root, paths, count)[0] != plan
            or train.check(root, plans, plan) != fitted
        ):
            raise ValueError("Study changed")
        return sealed_write(
            out / "scores.json",
            {"issued": issued["artifact_sha256"], "verified": audits, **result},
        )


if __name__ == "__main__":
    parser = train.parser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(
        run(args.root, args.paths, args.groups, args.workers, args.out)[
            "artifact_sha256"
        ]
    )
