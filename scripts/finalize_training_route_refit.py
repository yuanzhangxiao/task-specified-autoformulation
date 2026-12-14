"""Protect previously resolved contrasts in marginal recoveries before handoff."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import challenge_training_route_refit as extra

pilot = extra.pilot
fit = extra.fit


def guard_windows(engine, before):
    """Protect all informative paired effects already within both tolerances."""
    limits = []
    for targets in before["all_contrasts"].values():
        for target, report in targets.items():
            pairs = [p for p in report["pairs"] if p["adequate"]]
            if pairs:
                windows = fit.windows(engine, {"pairs": pairs, "target": target})
                limits.extend(w[:4] for w in windows)
    return tuple(limits)


def lost(before, after):
    """Audit preservation of signs and adequate contrasts on every input."""
    if not after["replay"]:
        return ["unresolved replay"]
    checks = []
    for source, targets in before["all_contrasts"].items():
        for name, report in targets.items():
            now = after["all_contrasts"][source][name]["pairs"]
            for a, b in zip(report["pairs"], now, strict=True):
                for test in ("off", "on", "start", "observed", "peak_time"):
                    if a[test] != b[test]:
                        raise ValueError("Changed exposure or observed reference")
                for check in ("adequate", "correct_direction"):
                    if a[check] and not b[check]:
                        checks.append([source, name, a["off"], a["on"], check])
    return checks


def _job(args):
    root, pin, key, contract, spec, rows, before = args
    obj, starts, request = fit.prepare(contract, spec, rows)
    e = obj.e
    replay = e.replay({"parameters": spec["formula"]["parameters"]})[1]
    search = extra.Challenge(e, replay, request)
    search.contrasts = guard_windows(e, before)
    attempts = {
        name: pilot.cache.checkpoint(
            root / "guarded-attempts",
            f"{key}-{name}",
            content_hash([pin, key, name, x]),
            partial(search.run, x, "protected"),
        )
        for name, x in starts.items()
    }
    result = pilot.cache.checkpoint(
        root / "guarded-reviews",
        key,
        content_hash([pin, key, attempts]),
        partial(extra.review.assess_arm, e, request, before, attempts),
    )
    return key, {"trials": attempts, "result": result, "guards": len(search.contrasts)}


def feedback(row, challenge=None, guarded=None):
    """Override a premature edit when a later two-start refit passes."""
    status = row["feedback"].copy()
    arms = row["arms"].copy()
    if challenge:
        arms["threshold"] = challenge["result"]
    if guarded:
        arms["guarded"] = guarded["result"]
    failures = {
        name: {k: lost(row["original"], v) for k, v in arm["branches"].items()}
        for name, arm in arms.items()
    }
    qualified = [
        n for n, a in arms.items() if a["recovered"] and not any(failures[n].values())
    ]
    if qualified:
        status.update(
            status="training_response_recovered",
            retain=qualified[0],
            review_equations=False,
            feedback=None,
        )
    elif any(a["recovered"] for a in arms.values()):
        status.update(
            status="training_response_with_losses",
            retain="original",
            review_equations=False,
            feedback=None,
        )
    elif challenge and not challenge["result"]["paired_stop"]:
        status.update(
            status="unresolved_numerics",
            retain="original",
            review_equations=False,
            feedback=None,
        )
    return status | {
        "primary_status": row["feedback"]["status"],
        "lost_checks": failures,
        "qualified_arms": qualified,
        "full_response": {
            n: {
                k: {
                    t: r["pairs"]
                    for t, r in b["all_contrasts"][status["driver"]].items()
                }
                for k, b in a["branches"].items()
                if b["replay"]
            }
            for n, a in arms.items()
        },
    }


def run(root: Path, workers: int) -> dict:
    """Revalidate the entire chain and export the conservative guidance."""
    challenge = extra.run(root, workers)
    with _lock(root):
        contract, rows, parents = pilot.intake()
        primary = sealed_read(root / "summary.json")
        if (
            sealed_read(root / "challenge-plan.json")["source"]
            != primary["artifact_sha256"]
        ):
            raise ValueError("Changed primary study")
        plan = sealed_write(
            root / "guarded-plan.json",
            {
                "source": challenge["artifact_sha256"],
                "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
        )
        pin = plan["artifact_sha256"]
        models = primary["models"]
        jobs = [
            (root, pin, key, contract, parents[key][0], rows, models[key]["original"])
            for key, item in challenge["models"].items()
            if item["result"]["recovered"]
        ]
        with ProcessPoolExecutor(workers) as pool:
            data = dict(pool.map(_job, jobs))
        decisions = {
            k: feedback(r, challenge["models"].get(k), data.get(k))
            for k, r in models.items()
        }
        return sealed_write(
            root / "feedback.json",
            {"plan": pin, "guarded": data, "decisions": decisions},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=pilot.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    result = run(args.root, args.workers)
    for key, item in result["decisions"].items():
        print(key, item["status"], item["retain"])
    print(result["artifact_sha256"])
