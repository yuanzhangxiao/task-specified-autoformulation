"""Compare deterministic curvature and structured GPT-OSS on paired T2 starts."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.research import readout_extensions as extension
from scripts import readout_transfer_prompts as prompts
from scripts import readout_transfer_screen as s

f = s.f
ARMS = ("deterministic", "gpt_oss")


def register(parent: dict, reply: dict | None) -> tuple[dict, dict]:
    """Charge every slot once. Reuse cross-arm duplicates without sharing rank."""
    names = tuple(parent["signals"])
    old = {"H", *names, *("*".join(sorted(("H", k))) for k in names)}
    keys = {}
    proposals = {}
    slots = {}
    for arm in ARMS:
        seen = set()
        ledger = slots[arm] = []
        for index, field in enumerate(prompts.SLOTS):
            if arm == ARMS[0]:
                if index >= len(parent[arm]):
                    ledger.append({"status": "unused"})
                    continue
                raw = parent[arm][index]
            elif reply is None:
                ledger.append({"status": "no_valid_reply"})
                continue
            else:
                raw = reply[field]["terms"]
            try:
                support = tuple(
                    a.key for a in prompts.grammar.compile_terms(raw, names)
                )
            except ValueError as exc:
                ledger.append({"status": "invalid", "reason": str(exc)})
                continue
            if support in seen:
                ledger.append({"status": "duplicate"})
                continue
            seen.add(support)
            if set(support) <= old:
                ledger.append({"status": "already_searched"})
                continue
            reuse = support in keys
            if not reuse:
                keys[support] = label = f"support{len(keys)}"
                proposals[label] = raw
            ledger.append({"status": "novel", "key": keys[support], "reused": reuse})
    return proposals, slots


def _fit(case, shot, table, proposals):
    """Perform one common simulation sweep with separate ordered gain profiles."""
    args, *_ = s.branch(case, shot)
    return extension.extend(*args, table, proposals)


def _job(job):
    root, digest, arm, parent, start, case, shot, table, proposals = job
    label = f"{parent}-{start}-{arm}"
    key = f.content_hash([digest, label, proposals])
    rows = f.checkpoint(
        root / "profiles", label, key, partial(_fit, case, shot, table, proposals)
    )
    for name, row in rows.items():
        if row["attempts"] != 25:
            raise ValueError("Incomplete lag profile")
        if row["best"] is not None:
            row["review"] = f.checkpoint(
                root / "reviews",
                label + "-" + name,
                f.content_hash([key, name, row]),
                partial(s.review, case, shot, row["spec"], row["best"]),
            )
    return (parent, start, arm), rows


def performance(terms: list[str], reviews: dict) -> dict:
    """Require whole-graph replay and initial order on both starts to score."""
    scores = {}
    for start in f.STARTS:
        r = reviews.get(start)
        if not r or not r.get("curves"):
            scores[start] = {
                "eligible": False,
                "issues": r["issues"] if r else ["no_active_fit"],
            }
            continue
        initial = r["initial"]
        scores[start] = {
            "eligible": not initial["margin_misses"] and "event" not in r["issues"],
            "nmse": r["nmse"],
            "per_target": r["per_target"],
            "issues": r["issues"],
            "infusion": r["infusion"],
            "sign": r["sign"]["status"],
            "pairs": initial["pairs"],
            "misses": initial["margin_misses"],
            "upstream_gap": r["upstream_gap"],
        }
    eligible = all(r["eligible"] for r in scores.values())
    return {
        "terms": terms,
        "starts": scores,
        "worst": max(r["per_target"]["U"] for r in scores.values())
        if eligible
        else None,
    }


def select(results: dict, ledger: list[dict]) -> dict:
    """Apply the frozen five-percent rule with a deterministic tie break."""
    options = ["anchor"] + [r["key"] for r in ledger if r["status"] == "novel"]
    scores = {
        k: results[k]["worst"] for k in options if results[k]["worst"] is not None
    }
    budget = sum(results[k]["attempts"] for k in options[1:])
    if budget > 150:
        raise ValueError("Exceeded fitting allowance")
    winner = None
    if scores:
        cutoff = 1.05 * min(scores.values()) + 1e-14
        winner = min(
            (k for k, v in scores.items() if v <= cutoff),
            key=lambda k: (len(results[k]["terms"]), scores[k], k),
        )
    return {
        "selected": winner,
        "worst": scores.get(winner),
        "slots": ledger,
        "attempts": budget,
        "paired_extensions": len(scores.keys() - {"anchor"}),
    }


def compare(common, ledger, trials):
    """Keep the cost of failed, shared and successful slots visible."""
    results = {
        "anchor": performance(
            common["key"].replace(s.d.LAG, "H").split("+"), common["starts"]
        )
    }
    required = {r["key"] for slots in ledger.values() for r in slots if "key" in r}
    if any(trials[start].keys() != required for start in f.STARTS):
        raise ValueError("Different proposal rosters across paired starts")
    for key, first in trials[f.STARTS[0]].items():
        rows = {start: trials[start][key] for start in f.STARTS}
        if any(row["terms"] != first["terms"] for row in rows.values()):
            raise ValueError("Different terms across paired starts")
        result = performance(
            first["terms"], {i: r.get("review") for i, r in rows.items()}
        )
        for metric in ("attempts", "inactive", "unresolved"):
            result[metric] = sum(r[metric] for r in rows.values())
        result["lags"] = {
            i: r["best"]["tau"] if r["best"] else None for i, r in rows.items()
        }
        results[key] = result
    return {
        "candidates": results,
        "arms": {arm: select(results, slots) for arm, slots in ledger.items()},
        "unique_attempts": sum(v.get("attempts", 0) for v in results.values()),
    }


def _receipts(root: Path, intake: dict):
    """Keep unfinished inference resumable. Never infer a loss from an absent job."""
    if not any("request" in row for row in intake["parents"].values()):
        return {}, {}
    audit = prompts.api.audit(root / "gpu")
    if any(r["status"] in {"pending", "reserved"} for r in audit.values()):
        raise ValueError("Incomplete inference receipts. Check job status and fetch.")
    replies = prompts.api.responses(root / "gpu")
    return audit, replies


def _code():
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(extension.__file__))
    }


def run(root: Path, workers: int, *, deterministic_only: bool = False) -> dict:
    """Bind all inputs before comparing the exact same paired starts."""
    if not 1 <= workers <= 4:
        raise ValueError("Expected one to four workers")
    intake = prompts.stage(root)
    cases, shots, summary, results = s.load(root)
    audit, replies = ({}, {}) if deterministic_only else _receipts(root, intake)
    code = _code()
    with f._lock(root):
        base_plan = f.sealed_write(
            root / "deterministic_plan.json",
            {"code": code, "request_id": intake["artifact_sha256"]},
        )
        base_digest = base_plan["artifact_sha256"]
        plan = (
            base_plan
            if deterministic_only
            else f.sealed_write(
                root / "comparison_plan.json",
                {
                    "shared": base_digest,
                    "audit": audit,
                    "replies_hash": f.content_hash(replies),
                },
            )
        )
        digest = plan["artifact_sha256"]
        jobs = []
        parents = {}
        ledgers = {}
        for name, parent in intake["parents"].items():
            if "skip" in parent:
                parents[name] = parent
                continue
            proposals, ledgers[name] = register(parent, replies.get(parent["request"]))
            if deterministic_only:
                del ledgers[name]["gpt_oss"]
            tables = s.screens(results, name, "common")
            if any(set(t["scales"]) != {*parent["signals"], s.d.LAG} for t in tables):
                raise ValueError("Different signals across paired starts")
            for arm, slots in ledgers[name].items():
                batch = {
                    r["key"]: proposals[r["key"]]
                    for r in slots
                    if r["status"] == "novel" and not r["reused"]
                }
                if not batch:
                    continue
                jobs.extend(
                    (
                        root,
                        base_digest if arm == "deterministic" else digest,
                        arm,
                        name,
                        start,
                        cases[name],
                        shots[name][start],
                        table,
                        batch,
                    )
                    for start, table in zip(f.STARTS, tables, strict=True)
                )
        with ProcessPoolExecutor(workers) as pool:
            fits = dict(pool.map(_job, jobs))
        for name, ledger in ledgers.items():
            base = summary["parents"][name]
            trials = {
                start: {
                    k: v
                    for arm in ledger
                    for k, v in fits.get((name, start, arm), {}).items()
                }
                for start in f.STARTS
            }
            parents[name] = compare(base["common"], ledger, trials) | {
                "automatic_trigger": base["triggered"],
                "upstream_issues": base["upstream"]["issues"],
                "promoted": False,
            }
            print(name, parents[name]["arms"], flush=True)
        if code != _code() or (
            not deterministic_only and (audit, replies) != _receipts(root, intake)
        ):
            raise ValueError("Changed comparison inputs")
        return f.sealed_write(
            root / ("deterministic.json" if deterministic_only else "summary.json"),
            {
                "plan": digest,
                "scope": "paired training-only diagnostic",
                "parents": parents,
                "profiles_with_reviews": {
                    "-".join(job): f.content_hash(rows) for job, rows in fits.items()
                },
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=s.ROOT)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--deterministic-only", action="store_true")
    args = cli.parse_args()
    print(
        run(args.root, args.workers, deterministic_only=args.deterministic_only)[
            "artifact_sha256"
        ]
    )
