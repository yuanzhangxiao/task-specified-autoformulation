"""Summarize paired systems. Seeds, records and sensors stay together."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids

from . import fit, issue, science, train
from . import records as r

STRATA = ("physical", "included", "outside", "transfer")
METHODS = ("score", "prefix")
DRAWS = 10_000


def direction(a: float, b: float):
    if abs(a - b) <= fit.tolerance(min(a, b)):
        return "tie"
    return "lower" if a < b else "higher"


def system_means(rows):
    """Average seeds within output and outputs within system."""
    by = defaultdict(dict)
    for row in rows:
        label = row["group"], row["system"]
        i = row["output"]
        if i in by[label]:
            raise ValueError("Repeated output")
        values = row["answers"]
        by[label][i] = {
            m: {
                a: float(
                    np.mean([values[train.name(a, s)][m]["mean"] for s in r.SEEDS])
                )
                for a in r.ARMS
            }
            for m in METHODS
        }
    values = []
    for (group, sys), items in sorted(by.items()):
        if sorted(items) != list(range(len(items))):
            raise ValueError("Missing output")
        result = {
            m: {
                a: float(np.mean([items[i][m][a] for i in sorted(items)]))
                for a in r.ARMS
            }
            for m in METHODS
        }
        values.append({"group": group, "system": sys, "outputs": len(items), **result})
    return values


def paired(series, method, draws):
    vals = {a: np.array([t[method][a] for t in series]) for a in r.ARMS}
    summary = {
        "n": len(series),
        "mean": {a: float(np.mean(x)) for a, x in vals.items()},
        "median": {a: float(np.median(x)) for a, x in vals.items()},
    }
    for a, b in issue.PAIRS:
        diff = vals[a] - vals[b]
        cat = Counter(direction(x, y) for x, y in zip(vals[a], vals[b], strict=True))
        outcome = {k: cat[k] for k in ("lower", "tie", "higher")}
        if draws is not None:
            means = diff[draws].mean(axis=1)
            outcome.update(interval=np.quantile(means, [0.025, 0.975]).tolist())
        summary[f"{a}-{b}"] = outcome | {
            "difference": float(np.mean(diff)),
            "median_difference": float(np.median(diff)),
            "min": float(np.min(diff)),
            "max": float(np.max(diff)),
        }
    return summary


def panels(table):
    """Use the same paired bootstrap indices for every comparison."""
    bygroup = {g: [t for t in table if t["group"] == g] for g in STRATA}
    if sum(map(len, bygroup.values())) != len(table):
        raise ValueError("Unregistered stratum")
    rng = np.random.default_rng(20261224)
    result = {}
    bench = []
    indices = []
    for g, items in bygroup.items():
        n = len(items)
        if not n:
            continue
        ds = None
        if g != "physical":
            ds = rng.integers(0, n, (DRAWS, n))
            indices.append(ds + len(bench))
            bench.extend(items)
        result[g] = {m: paired(items, m, ds) for m in METHODS}
    if bench:
        ds = np.concatenate(indices, axis=1)
        result["simulated"] = {m: paired(bench, m, ds) for m in METHODS}
    return result


def summarize_policy(rows, arm):
    """All charges are per paired exposure including reuse of D for both seeds."""
    trials = [t["answers"][train.name(arm, s)] for t in rows for s in r.SEEDS]
    n = len(trials)
    compared = [t["alternative"] for t in trials if t["alternative"]]
    rivals = [v for v in compared if v["appreciable"]]
    controls = [t["truth"] for t in trials if t["truth"] is not None]
    return {
        "n": n,
        "avg_terms": float(np.mean([v["terms"] for v in trials])),
        "avg_states": float(np.mean([v["states"] for v in trials])),
        "training": float(np.mean([v["training"] for v in trials])),
        "refit_failures": sum(v["refit_fallback"] for v in trials),
        "issues": sum(len(v["issues"]) for v in trials),
        "prefix_issues": sum(len(v["prefix_issues"]) for v in trials),
        "alternative_issues": sum(len(v["alternative_failures"]) for v in trials),
        "charges": {
            k: sum(t["charges"][k] for t in trials) for k in trials[0]["charges"]
        },
        "exact_budget": sum(2 * r_["common"] for r_ in rows),
        "nominated_retained": sum(bool(t["profile"]["survived"]) for t in trials),
        "form_changed": sum(bool(t["profile"]["extra_distinct"]) for t in trials),
        "has_rival": len(compared),
        "different_prediction": len(rivals),
        "rival_scores": dict(
            Counter(
                direction(v["preferred_loss"], v["alternative_loss"]) for v in rivals
            )
        ),
        "routes": {
            k: sum(t["profile"][k] for t in trials)
            for k in trials[0]["profile"]
            if k != "hypotheses"
        },
        "controlled": len(controls),
        "truth": {
            k: sum(v[k] for v in controls)
            for k in controls[0]
            if isinstance(controls[0][k], bool)
        }
        if controls
        else {},
    }


def changes(rows, a, b):
    differences = Counter()
    for row in rows:
        for seed in r.SEEDS:
            left, right = [row["answers"][train.name(k, seed)] for k in (a, b)]
            gap = row["paired"][f"{a}-{b}-{seed}"]
            differences["n"] += 1
            for label in ["graph", "equations"]:
                differences[label] += int(left[label] != right[label])
            differences["substantial"] += int(gap["appreciable"])
            if gap["appreciable"]:
                differences[gap["closer"]] += 1
    return dict(differences)


def audit(rows):
    return {arm: summarize_policy(rows, arm) for arm in r.ARMS} | {
        f"{a}-{b}": changes(rows, a, b) for a, b in issue.PAIRS
    }


def proposals(root, history, keys):
    replies = {}
    for stage in ("states", "forms"):
        records = ids.read(root / f"{stage}.json", history[stage])["rows"]
        ids.exact(records, {f"{k}-{s}" for k in keys for s in r.SEEDS})
        replies[stage] = {
            "requests": sum("request" in v for v in records.values()),
            "statuses": dict(Counter(v["status"] for v in records.values())),
            "seconds": sum(v.get("seconds", 0.0) for v in records.values()),
            "tokens": sum(v.get("tokens", 0) for v in records.values()),
            "completion_tokens": sum(v.get("used", 0) for v in records.values()),
            "nominations": sum(len(v.get("states", [])) for v in records.values()),
            "discarded": sum(v.get("discarded", 0) for v in records.values()),
        }
    trials = []
    for key in keys:
        rec = ids.read(root / "decisions" / (key + ".json"), history["results"][key])
        trials.extend(rec["primary"][train.name("LF", s)] for s in r.SEEDS)
    replies["status"] = dict(
        Counter(q["status"] for t in trials for q in t["operators"])
    )
    replies["families"] = science.new_forms(trials)
    return replies


def summarize(root: Path, pin: str):
    scores = ids.read(root / "scores.json", pin)
    history = ids.read(root / "decisions.json", scores["decisions"])
    ids.exact(scores["cases"], set(history["results"]))
    rows = list(scores["cases"].values())
    table = system_means(rows)
    groups = {g: [x for x in rows if x["group"] == g] for g in STRATA}
    tracking = {g: audit(v) for g, v in groups.items() if v}
    tracking["all"] = audit(rows)
    output = {
        "scores": pin,
        "source": r.sources("compare", "science"),
        "systems": table,
        "panels": panels(table),
        "audit": tracking,
        "provider": proposals(root, history, sorted(scores["cases"])),
    }
    return ids.write(root / "summary.json", output)[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("pin")
    args = cli.parse_args()
    print(summarize(args.root, args.pin))
