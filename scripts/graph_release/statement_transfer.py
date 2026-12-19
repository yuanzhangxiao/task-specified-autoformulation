"""Register and export one preassigned scientific assessment per training packet.

There is no access to simulator code, hidden labels, post-training schedules or
scores here. All inference and abstentions belong to the locked workflow.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.llm.staged_topology import atomic_json
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash

from . import adjudicate, blind, causal_assess, frozen, language, locks, release

FROZEN = "46720e359ec08c4d859cbf3c4ee45fd38660c09ae124e24494b9f5a732d1cad5"


def identity() -> dict:
    """The study is about an identified release, never a moving target."""
    code = frozen.implementation()
    if content_hash(code) != FROZEN:
        raise ValueError("Frozen evaluator changed")
    return {"entry": locks.revision("blind", "statement_transfer"), "frozen": code}


def registry(folder: Path, digest: str) -> dict:
    """Check training packets against the external registration before fitting."""
    p = folder / "protocol.json"
    if blind.digest(p) != digest:
        raise ValueError("Different specification study")
    meta = release.read_json(p)
    cases = meta.get("cases")
    if (
        meta.get("status") != "training_only"
        or not isinstance(cases, dict)
        or not cases
    ):
        raise ValueError("Expected a registered training study")
    for name, info in cases.items():
        if info["rule"] not in adjudicate.RULES or not isinstance(info["claim"], str):
            raise ValueError("Missing registered rule or claim")
        folder_case = blind._packet(folder, name, info)
        prompt, train = release.packet(folder_case)
        c = language.interpret(prompt, train)
        statements = causal_assess._statements(c)
        bans = [k for k, v in statements.items() if k != "joint" and v.forbidden]
        if bans != [info["claim"]] or not c["independent_gaussian_sd"]:
            raise ValueError("Require exactly one named prohibition and scales")
    return cases


def entry(item: dict, info: dict) -> dict:
    """Keep the graph review distinct from a refusal to issue a numerical model."""
    a = item["evidence"]
    rule, key = info["rule"], info["claim"]
    complete = a["status"] == "assessed"
    action = a["review"]["action"] if complete else None
    report = a.get("bayesian")
    if complete and (a["rule"] != rule or (report is not None) != (rule == "gaussian")):
        raise ValueError("Wrong evidence method")
    statement = report["statements"][key] if complete and report else {}
    interval = statement.get("alias_and_outside", {})
    return {
        "rule": rule,
        "claim": key,
        "status": a["status"],
        "action": action,
        "challenge": action == "review_prohibition",
        "posterior_named": statement.get("posterior_named"),
        "lower": interval.get("lower"),
        "upper": interval.get("upper"),
        "prior_named": statement.get("prior_named"),
        "log_bayes_factor_named": statement.get("log_bayes_factor_named"),
        "posterior_outside": report["posterior_outside"]
        if complete and report
        else None,
        "export": item["artifact_sha256"],
        "evidence": content_hash(a),
    }


def _fit(job) -> dict:
    root, folder, name, info = job
    item = frozen.fit_packet(
        root / name, blind._packet(folder, name, info), rule=info["rule"]
    )
    if item["mode"] != "portable" or item["semantics"] != FROZEN:
        raise ValueError("Need registered portable interpretation")
    return entry(item, info)


def run(root: Path, folder: Path, digest: str, workers: int = 1) -> dict:
    with _lock(root):
        cases = registry(folder, digest)
        code = identity()
        plan = locks.pin(root, {"protocol": digest}, code)
        jobs = [(root, folder, k, v) for k, v in sorted(cases.items())]
        decisions = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for job, value in zip(jobs, pool.map(_fit, jobs), strict=True):
                decisions[job[2]] = value
                print("Assessed", len(decisions), "of", len(cases), flush=True)
        if identity() != code or registry(folder, digest) != cases:
            raise ValueError("Changed experiment")
        for name, info in cases.items():
            if entry(sealed_read(root / name / "export.json"), info) != decisions[name]:
                raise ValueError("Export mismatch")
        sealed_write(root / "locked.json", {"decisions": decisions, "plan": plan})
        p = root / "statements.json"
        if p.exists():
            if decisions != release.read_json(p):
                raise ValueError("Submission differs")
        else:
            atomic_json(p, decisions)
        return sealed_write(
            root / "receipt.json",
            {"plan": plan, "sha256": blind.digest(p), "systems": len(decisions)},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--challenge", type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.challenge, args.sha256, args.workers))
