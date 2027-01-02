"""Describe the effect of nested admission on the already locked deliveries.

The veto groups are a partition of assignments, never alternative policies.
Differences are strict minus ordinary, so a negative effect improves the loss.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.graph_completion import tally
from scripts.information_revision import comparison as c
from scripts.information_revision import tables
from scripts.separate_protection import policy

from .ledger import require, same

DESIGN = "e7f4f502c114b1f84431136e0c2895f2a164db79e0552bca2564bd829bca0b24"
NESTED = (("screen", "joint"), ("protected", "guided"))


def _read(path: Path, manifest: dict) -> list[dict]:
    require(not path.is_symlink() and p.sha(path) == manifest["sha256"])
    with path.open(encoding="utf-8", newline="") as stream:
        data = list(csv.DictReader(stream))
    require(len(data) == manifest["rows"] > 0)
    return data


def partition(prior: dict, loose: dict, strict: dict) -> tuple[str, str]:
    """Check nested winners before looking up any outcomes."""
    failures = json.loads(loose["separate_failures"])
    require(isinstance(failures, list) and not json.loads(strict["separate_failures"]))
    old = prior["model"]
    win = loose["model"]
    after = strict["model"]
    if win == old:
        require(not failures and after == old)
        return "unchanged", "prior"
    if not failures:
        require(after == win)
        return "pass", "keep"
    require(after != win)
    if set(failures) == {"nmse/0"}:
        reason = "nmse_only"
    else:
        reason = "both" if "nmse/0" in failures else "components_only"
    return reason, "prior" if after == old else "alternate"


def _by_assignment(decisions, scores, summary):
    choices = {(r["job"], r["arm"]): r for r in decisions}
    jobs = sorted({j for j, _ in choices})
    require(len(choices) == len(decisions) == len(jobs) * len(policy.ARMS))
    names = {j.split("/")[0] for j in jobs}
    require(names == set(summary["overall"]["families"]))
    reps = {j.split("/")[1] for j in jobs}
    require(len(reps) * len(names) == len(jobs))
    gates = {
        (j, strict): partition(
            choices[j, "prior"], choices[j, loose], choices[j, strict]
        )
        for j in jobs
        for strict, loose in NESTED
    }
    grouped = defaultdict(dict)
    for row in scores:
        key = row["job"], row["arm"]
        batch = row["batch"]
        require(key in choices and batch not in grouped[key])
        require(row["changed"] == choices[key]["changed"])
        grouped[key][batch] = row
    require(set(grouped) == set(choices))
    batches = sorted(summary["batches"])
    averages = {}
    for k, records in grouped.items():
        require(set(records) == set(batches))
        values = {
            m: c.mean(float(records[b][m]) for b in batches) for m in tally.METRICS
        }
        require(all(math.isfinite(v) and v >= 0 for v in values.values()))
        same(
            values["nmse"],
            sum(values[t] for t in ("mean", "first", "second", "interaction")),
        )
        averages[k] = values
    for s in names:
        for arm in policy.ARMS:
            for m in tally.METRICS:
                actual = c.mean(averages[f"{s}/{r}", arm][m] for r in sorted(reps))
                same(actual, summary["overall"]["systems"][arm][s][m])
    for j in jobs:
        for strict, loose in NESTED:
            stratum, action = gates[j, strict]
            a, b = averages[j, strict], averages[j, loose]
            prior = averages[j, "prior"]
            if action == "prior":
                require(a == prior)
            if action == "keep":
                require(a == b)
            yield {
                "job": j,
                "strict": strict,
                "ordinary": loose,
                "stratum": stratum,
                "action": action,
                "strict_nmse": a["nmse"],
                "ordinary_nmse": b["nmse"],
                "prior_nmse": prior["nmse"],
                "delta_vs_prior": a["nmse"] - prior["nmse"],
                **{f"delta_{m}": a[m] - b[m] for m in tally.METRICS},
            }


def attribution(rows: list[dict], expected: dict) -> dict:
    """Account for the full difference using each assignment exactly once."""
    out = {}
    for strict, loose in NESTED:
        pairs = [r for r in rows if r["strict"] == strict]
        require(pairs and all(r["ordinary"] == loose for r in pairs))
        strata = {}
        for key in sorted({v["stratum"] for v in pairs}):
            part = [r for r in pairs if r["stratum"] == key]
            strata[key] = {
                "actions": dict(Counter(r["action"] for r in part)),
                "systems": len({v["job"].split("/")[0] for v in part}),
                "contribution": {
                    m: math.fsum(r[f"delta_{m}"] for r in part) / len(pairs)
                    for m in tally.METRICS
                },
                "assignments": c.counts(
                    [r["strict_nmse"] for r in part], [r["ordinary_nmse"] for r in part]
                ),
            }
        for m in tally.METRICS:
            same(
                math.fsum(v["contribution"][m] for v in strata.values()),
                expected[strict][m] - expected[loose][m],
            )
        out[strict + "-" + loose] = strata
    return out


def run(audit: Path, training: str, outcomes: str, *, verify=False):
    """Join two authenticated ledgers without any fitting or model selection."""
    root = audit / "gates"
    design = (
        Path(__file__).resolve().parents[2]
        / "docs/PHASE_C_SEPARATE_PROTECTION_DIAGNOSTIC.md"
    )
    require(p.sha(design) == DESIGN)
    training_index = p.load(audit / "training/index.json", training)["panels"]
    outcomes_index = p.load(audit / "outcomes/index.json", outcomes)["panels"]
    require(training_index.keys() == outcomes_index.keys())
    files = {}
    for tag in sorted(training_index, reverse=verify):
        home = audit / "outcomes" / tag
        results = p.load(home / "summary.json", outcomes_index[tag])
        choices = _read(
            audit / "training" / tag / "choices.csv",
            training_index[tag]["files"]["choices"],
        )
        scores = _read(home / "scores.csv", results["files"]["scores"])
        if verify:
            choices.reverse()
            scores.reverse()
        rows = list(_by_assignment(choices, scores, results))
        files[tag] = {
            "table": tables._csv(root / (tag + ".csv"), rows, verify),
            "groups": attribution(rows, results["overall"]["arm"]),
        }
    return p.save(
        root / "index.json",
        {
            "training": training,
            "outcomes": outcomes,
            "design": DESIGN,
            "source": p.sha(Path(__file__)),
            "panels": files,
        },
        verify=verify,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--audit", type=Path, required=True)
    cli.add_argument("--training", required=True)
    cli.add_argument("--outcomes", required=True)
    cli.add_argument("--verify", action="store_true")
    print(run(**vars(cli.parse_args())))


if __name__ == "__main__":
    main()
