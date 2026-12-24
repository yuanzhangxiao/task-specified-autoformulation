"""Forecast using locked choices and supplied commands. No future measurements."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids

from . import fit, train
from . import records as r

GAP = 0.05
PAIRS = (("L", "D"), ("LF", "L"), ("LF", "D"))


def normgap(left: np.ndarray, right: np.ndarray, scale: float):
    """Mark a discriminating intervention and time using forecasts alone."""
    delta = np.abs(left - right) / scale
    event, tick = np.unravel_index(int(np.argmax(delta)), delta.shape)
    return {
        "rms": float(np.sqrt(np.mean(delta**2))),
        "event": int(event),
        "tick": int(tick),
        "peak": float(delta[event, tick]),
        "left": float(left[event, tick]),
        "right": float(right[event, tick]),
    }


def structure(candidate):
    return sorted((v["driver"], v["mode"]) for v in candidate["terms"])


def eligible(row):
    options = [row["null"]] + [
        s["candidate"] for s in row["fits"] if s["candidate"] is not None
    ]
    kept = {v["branch"]: v for v in options if v["branch"] in row["near"]}
    if sorted(kept) != sorted(row["near"]):
        raise ValueError("Inconsistent alternatives")
    return kept


def forecast(row, cmd):
    """Refit the primary only. Compare near candidates at their stored fitting gains."""
    primary, failed = fit.rollout(row, cmd.x)
    selected = row["pick"]
    arrays = {"refit": primary[:, cmd.cut :]}
    options = eligible(row)
    failures = {}
    for branch, candidate in options.items():
        value, bad = fit.rollout(row, cmd.x, alternative=candidate)
        if bad:
            failures[str(branch)] = bad
        arrays[f"b{branch}"] = value[:, cmd.cut :]
    data = []
    ref = selected["branch"]
    if ref in options and str(ref) not in failures:
        for branch, candidate in options.items():
            if branch == ref or str(branch) in failures:
                continue
            diff = normgap(
                arrays[f"b{ref}"], arrays[f"b{branch}"], row["variance"] ** 0.5
            )
            data.append(
                diff
                | {
                    "branch": branch,
                    "different_graph": structure(candidate) != structure(selected),
                }
            )
    data.sort(key=lambda d: (-d["rms"], d["branch"]))
    other = next((v for v in data if v["different_graph"]), None)
    return arrays, {
        "issues": failed,
        "alternative_failures": failures,
        "any": data[0] if data else None,
        "alternative": other,
        "distinct_graphs": len({tuple(structure(v)) for v in options.values()}),
    }


def project(row: dict, cmd: r.Request):
    arrays = {}
    comments = {}
    for policy in train.POLICIES:
        primary = row["primary"][policy]
        values, info = forecast(primary, cmd)
        exact, bad = fit.rollout(row["prefix"][policy], cmd.x)
        arrays.update({policy + "_" + k: a for k, a in values.items()})
        arrays[policy + "_prefix"] = exact[:, cmd.cut :]
        comments[policy] = info | {"prefix_issues": bad}
    scale = row["primary"]["D"]["variance"] ** 0.5
    contrasts = {}
    for seed in r.SEEDS:
        for a, b in PAIRS:
            left, right = [train.name(x, seed) for x in (a, b)]
            contrasts[f"{a}-{b}-{seed}"] = normgap(
                arrays[left + "_refit"], arrays[right + "_refit"], scale
            )
    return arrays, {"runs": comments, "paired": contrasts}


def names(row):
    return sorted(
        [
            f"{name}_" + tail
            for name, selection in row["primary"].items()
            for tail in ["refit", "prefix", *(f"b{i}" for i in selection["near"])]
        ]
    )


def issue(root: Path, design: str, decisions: str):
    """Use all-case commit order. Verify that the set of forecasts is complete."""
    packet, history = train.open_run(root, design, decisions)
    results = {}
    for key, spec in sorted(packet["cases"].items()):
        cmd = r.request(root, key, spec)
        if cmd.cut and not np.array_equal(
            cmd.x[:, : cmd.cut], r.training(root, key, spec).full.x
        ):
            raise ValueError("Broken continuation")
        rec = ids.read(root / "decisions" / (key + ".json"), history["results"][key])
        values, diagnostics = project(rec, cmd)
        if sorted(values) != names(rec) or any(
            v.shape != cmd.x[:, cmd.cut :, 0].shape for v in values.values()
        ):
            raise ValueError("Missing predictions")
        digest = r.save(root / "issued" / (key + ".npz"), **values)
        results[key] = {"arrays": digest, "details": diagnostics}
    return ids.write(
        root / "issued.json",
        {
            "design": design,
            "decisions": decisions,
            "sources": r.sources("issue"),
            "cases": results,
        },
    )[ids.DIGEST]


def confirm(root: Path, design: str, decisions: str, pin: str):
    manifest = ids.read(root / "issued.json", pin)
    if manifest["design"] != design or manifest["decisions"] != decisions:
        raise ValueError("Different forecast protocol")
    # This replays every command and verifies every saved numerical array
    # before the evaluator can read a single outcome.
    if issue(root, design, decisions) != pin:
        raise ValueError("Different issued predictions")
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("design")
    cli.add_argument("decisions")
    a = cli.parse_args()
    print(issue(a.root, a.design, a.decisions))
