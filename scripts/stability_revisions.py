"""Audit a prior revision inside the remaining matched budget per warning."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import matched_budget, matched_locks
from scripts import run_matched_revisions as previous
from scripts import stability_probe as probe
from scripts import stability_warm as extra

POLICY = {
    "protocol": "conditional-stability-1",
    "training_only": True,
    "changes_decisions": False,
    "scope": "one constrained local step at zero gain with inherited parent and edit",
    "groups": probe.GROUPS,
    "split": "hash-ranked alternating halves, mandatory pairs always retained",
    "budget": previous.POLICY["budget"],
    "required": (
        "gain beyond threshold on inner fit and lower focus error on each "
        "deletion, no guard failure, no worse output mean or worst event"
    ),
    "incomplete": "unresolved",
}


def _code() -> str:
    return content_hash(
        [
            previous.implementation(),
            Path(__file__).read_text(),
            Path(probe.__file__).read_text(),
            Path(extra.__file__).read_text(),
        ]
    )


def _register(source: Path, matched: Path) -> dict:
    plan = sealed_read(matched / "plan.json")
    lock = sealed_read(matched / "locked.json")
    prior = matched_locks.index(source)
    if (
        plan["protocol"] != "matched-revision-1"
        or plan["policy"] != previous.POLICY
        or plan["implementation"] != previous.implementation()
        or plan["source"] != prior["artifact_sha256"]
        or plan["labels"] != prior["choices"]
        or lock["plan"] != plan["artifact_sha256"]
        or lock["choices"].keys() != plan["labels"].keys()
    ):
        raise ValueError("Incompatible training locks")
    entries = {}
    for label, digest in lock["choices"].items():
        d = sealed_read(matched / label / "decision.json")
        t = sealed_read(matched / label / "times.json")
        if (
            d["label"] != label
            or d["artifact_sha256"] != digest
            or d["source"] != plan["labels"][label]
            or d["plan"] != lock["plan"]
            or t["choice"] != digest
        ):
            raise ValueError("Changed decision or work receipt")
        if d["route"] == "warning":
            entries[label] = {"choice": digest, "times": t["artifact_sha256"]}
        elif d["arms"]["revision"]["changed"]:
            raise ValueError("Unexpected changed decision")
    return POLICY | {
        "code": _code(),
        "lock": lock["artifact_sha256"],
        "warnings": entries,
    }


def _check(rows: dict, fit: dict, held: list[str]) -> dict:
    """Never pool a worsening output, deletion or worst case into a win."""
    if any(set(rows[a]) != set(held) for a in probe.ARMS):
        raise ValueError("Incomplete deletion ledger")
    issues = []
    if fit["status"] != "nominated":
        issues.append("local_nomination_lost")
    for a in probe.ARMS:
        if fit[a]["violated_guards"]:
            issues.append(f"guard/{a}")
    gain = fit["control"]["objective"] - fit["revision"]["objective"]
    if gain <= fit["threshold"]:
        issues.append("insufficient_inner_gain")
    terms = {}
    for a in probe.ARMS:
        v = rows[a]
        if any(
            k.keys() != fit["scales"].keys()
            or not all(math.isfinite(x) and x >= 0 for x in k.values())
            for k in v.values()
        ):
            raise ValueError("Invalid event loss")
        terms[a] = {n: fmean(r[n] for r in v.values()) for n in fit["scales"]}
    diff = {k: terms["revision"][k] - v for k, v in terms["control"].items()}
    for k, delta in diff.items():
        if delta > 0 or (k == fit["focus"] and delta == 0):
            issues.append("output/" + k)
    worst = {a: max(fmean(r.values()) for r in rows[a].values()) for a in probe.ARMS}
    if worst["revision"] > worst["control"]:
        issues.append("worst")
    status = "unstable" if issues else "supported_locally"
    if "guard/control" in issues:
        status = "unresolved"
    return {
        "status": status,
        "issues": issues,
        "fit_gain": gain,
        "per_target": terms,
        "delta": diff,
        "worst": worst,
        "held": rows,
    }


def _diagnose(p: dict, d: dict, warm: bool = False) -> dict:
    """Bind every local fit before computing any deleted-event metrics."""
    if (
        d["status"] != "challenger_supported"
        or p["status"] != "ready"
        or not p["numerical_agreement"]
    ):
        raise ValueError("Unconfirmed trial")
    rows = p["train"]
    mandatory = [x for x in p["report"]["contrasts"]["pairs"] if x["mandatory"]]
    groups = (
        extra.deletions(p, mandatory) if warm else probe.split(p["events"], mandatory)
    )
    if not groups:
        return {"status": "unresolved", "reason": "too few independent events"}
    models = {a: d["arms"][a]["model"] for a in probe.ARMS}
    proposal = models["revision"]["spec"]
    focus = d["details"]["focus"]
    attempts = []
    for g in groups:
        try:
            fit = (extra.refit if warm else probe.refit)(p, proposal, g["fit"], focus)
        except probe.ordinary.ERRORS as e:
            fit = {"status": "unresolved", "reason": str(e)[:200]}
        attempts.append({"split": g, "local": fit})
    # Fix every perturbation before scoring. A deletion never chooses a new edit.
    pin = content_hash(attempts)
    summary = {"focus": focus, "steps_sha256": pin, "groups": attempts}
    for row in attempts:
        fit = row["local"]
        if fit["status"] == "unresolved":
            row["check"] = {"status": "unresolved", "reason": fit["reason"]}
            continue
        ids = row["split"]["held"]
        held = [r for r in rows if r["trajectory_id"] in ids]
        try:
            forecasts = probe.score(models, fit, held)
            row["check"] = _check(forecasts, fit, ids)
            if warm and not all(
                fit[a]["terminal_matches"] and fit[a]["success"] for a in probe.ARMS
            ):
                row["check"].update(
                    status="unresolved",
                    reason="unconfirmed terminal, scores descriptive only",
                )
        except probe.ordinary.ERRORS as e:
            row["check"] = {"status": "unresolved", "reason": str(e)[:200]}
    states = {r["check"]["status"] for r in attempts}
    return summary | {
        "status": (
            "unresolved"
            if "unresolved" in states
            else "unstable"
            if "unstable" in states
            else "supported_locally"
        )
    }


def measure(p: dict, d: dict, t: dict, warm: bool = False) -> tuple[dict, float]:
    """Charge both arms to residual work or a separate warm audit allowance."""
    cap = POLICY["budget"]
    used = d["total_work"]
    cpu = t["total_cpu"]
    if not 0 <= cpu <= cap["seconds"] or not 0 <= used["batches"] <= cap["batches"]:
        raise ValueError("Invalid upstream budget")
    total = {"previous": used, "additional": {"batches": 0, "trajectories": 0}}
    if not d["arms"]["revision"]["changed"]:
        return total | {"status": "no_revision"}, 0.0
    seconds = cap["seconds"] if warm else math.floor(cap["seconds"] - cpu)
    batches = cap["batches"] if warm else cap["batches"] - used["batches"]
    if seconds == 0 or batches == 0:
        return total | {"status": "unresolved", "reason": "no budget"}, 0.0
    meter = matched_budget.Budget(batches, seconds)
    try:
        with meter.measure():
            result = _diagnose(p, d, warm)
    except matched_budget.Exhausted as e:
        result = {"status": "unresolved", "reason": str(e)}
    total["additional"] = meter.snapshot()
    return total | result, meter.elapsed()


def job(
    source: Path,
    matched: Path,
    out: Path,
    label: str,
    pin: str,
    expected: dict,
    warm: bool = False,
) -> dict:
    """One warning is the atomic resumable unit. Keep timings outside the verdict."""
    with _lock(out / label):
        path = out / label / "result.json"
        times = out / label / "times.json"
        if not path.exists():
            d = sealed_read(matched / label / "decision.json")
            t = sealed_read(matched / label / "times.json")
            if (
                d["artifact_sha256"] != expected["choice"]
                or t["artifact_sha256"] != expected["times"]
            ):
                raise ValueError("Stale matched receipts")
            p = matched_locks.load(source, label)
            if (
                p["packet_sha256"] != d["packet_sha256"]
                or p["model"] != d["arms"]["baseline"]["model"]
            ):
                raise ValueError("Mismatched training packet")
            previous.score_matched_revisions._models(d["arms"], p["model"])
            record, cpu = measure(p, d, t, warm)
            result = record | {"label": label, "plan": pin}
            if not times.exists():
                sealed_write(
                    times,
                    {
                        "result": content_hash(result),
                        "previous_cpu": t["total_cpu"],
                        "additional_cpu": cpu,
                    },
                )
            if sealed_read(times)["result"] != content_hash(result):
                raise ValueError("Different interrupted decision")
            sealed_write(path, result)
        receipt = sealed_read(times)
        result = sealed_read(path)
        if (
            result["plan"] != pin
            or result["label"] != label
            or receipt["result"] != result["artifact_sha256"]
        ):
            raise ValueError("Mismatched stability receipt")
        return {
            k: result[k]
            for k in ("artifact_sha256", "status", "previous", "additional")
        }


def run(
    source: Path, matched: Path, out: Path, workers: int, warm: bool = False
) -> dict:
    if any(
        a.resolve().is_relative_to(b.resolve())
        or b.resolve().is_relative_to(a.resolve())
        for a, b in ((source, out), (matched, out))
    ):
        raise ValueError("Use separate output")
    with _lock(out):
        plan = sealed_write(
            out / "plan.json",
            _register(source, matched) | (extra.POLICY if warm else {}),
        )
        pin = plan["artifact_sha256"]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {
                k: pool.submit(job, source, matched, out, k, pin, v, warm)
                for k, v in plan["warnings"].items()
            }
            results = {}
            for label, f in jobs.items():
                results[label] = f.result()
                print(
                    label,
                    results[label]["status"],
                    results[label]["additional"]["batches"],
                    flush=True,
                )
        if plan["code"] != _code():
            raise ValueError("Changed implementation")
        return sealed_write(
            out / "summary.json",
            {
                "plan": pin,
                "training_only": True,
                "changes_decisions": False,
                "results": results,
                "counts": dict(Counter(r["status"] for r in results.values())),
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "matched", "out"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument(
        "--warm",
        action="store_true",
        help="Run the separately budgeted two-deletion audit",
    )
    args = cli.parse_args()
    print(
        run(args.source, args.matched, args.out, args.workers, args.warm)[
            "artifact_sha256"
        ]
    )
