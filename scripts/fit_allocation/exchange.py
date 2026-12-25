"""Evaluate the secondary schedule-exchange diagnostic after forecast commitment."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import records as r
from scripts.transfer_hybrid import score

from . import calibrate, contest, freeze, issue, planning, routes, study
from . import statistics as stats


def recover(root: Path, pin: str, commitment: str):
    """Require numerical agreement with the prospectively issued forecasts."""
    main = ids.read(root / "outcomes.json", pin)
    index = ids.read(root / "schedules.json", commitment)
    if index["lock"] != main["lock"] or routes.run(root, index["lock"]) != commitment:
        raise ValueError("Different experiment")
    locked = ids.read(root / "trial-lock.json", index["lock"])["panels"]
    for label, keys in index["panels"].items():
        data, dest = freeze.paths(root, label)
        results = ids.read(dest / "assessment.json", main["panels"][label])
        origin = ids.read(dest / "forecasts.json", locked[label]["issued"])
        if results["forecast"] != locked[label]["issued"]:
            raise ValueError("Trial mismatch")
        registry, book = study.checked(data, dest, origin["allocation"])
        ids.exact(keys, set(book["cases"]))
        for k, item in keys.items():
            spec = book["cases"][k]
            row = ids.read(dest / "allocation" / (k + ".json"), registry["cases"][k])
            path = dest / "schedules"
            info = ids.read(path / (k + ".json"), item["selection"])
            names = sorted(info["models"])
            pred = r.load(
                path / (k + ".npz"), item["predictions"], *["p" + x for x in names]
            )
            (y,) = r.load(data / "vault" / (k + ".npz"), spec["answers"], "y")
            losses = {
                x: score.loss(y, p, row["variance"])["mean"]
                for x, p in zip(names, pred, strict=True)
            }
            base = results["cases"][k]
            ref, _ = issue.predict(row, r.request(data, k, spec))
            chosen = {}
            for key, rec in info["rows"].items():
                a = rec["chosen"]
                fit_id = rec["available"][a]["model"]
                if (
                    row["complete"][key]["model"] != fit_id
                    or losses[fit_id] != base["scores"][fit_id]["mean"]
                    or not np.array_equal(ref["p" + fit_id], pred[names.index(fit_id)])
                ):
                    raise ValueError(
                        "Selected route differs from the original forecast"
                    )
                chosen[key] = {
                    "action": a,
                    "scores": {
                        b: {
                            "error": losses[c["model"]],
                            "utility": planning.utility(c["minimum"]),
                            "trials": c["trials"],
                            "guided": c["guided"],
                        }
                        for b, c in rec["available"].items()
                    },
                }
            yield {f: base["label"][f] for f in ("group", "system", "output")} | {
                "items": chosen
            }


def paired(actions, costs, idx=None):
    """Exact conditional mean of own minus randomly reassigned schedule loss.

    Each row is a system. A permutation preserves the distribution of entire
    ordered schedules. Bootstrap weights must change *both* recipient and
    donor averages on each resample.
    """
    a = np.asarray(actions)
    data = np.asarray(costs, float)
    if (
        a.ndim != 1
        or not a.size
        or a.dtype.kind not in "iu"
        or data.ndim != 2
        or len(a) != len(data)
        or a.min() < 0
        or a.max() >= data.shape[1]
        or not np.isfinite(data).all()
    ):
        raise ValueError("Expected one valid action per system")
    own = data[np.arange(len(a)), a]
    different = data - own[:, None]
    share = np.bincount(a, minlength=data.shape[1]) / len(a)
    gap = -float(different.mean(axis=0) @ share)
    if idx is None:
        return gap, None
    if idx.ndim != 2 or idx.shape[1] != len(a):
        raise ValueError("Resample entire systems")
    draws = np.zeros(len(idx))
    for i in range(data.shape[1]):
        draws -= (a[idx] == i).mean(axis=1) * different[idx, i].mean(axis=1)
    return gap, draws


def compare(rows, arm, kind, boot):
    tasks = {}
    dist = {}
    for seed in r.SEEDS:
        x = [y["items"][contest.key(arm, seed, kind)] for y in rows]
        labels = sorted(x[0]["scores"])
        if any(set(w["scores"]) != set(labels) for w in x):
            raise ValueError("Mismatched leaf sets")
        decisions = [labels.index(w["action"]) for w in x]
        dist[str(seed)] = dict(Counter(w["action"] for w in x))
        for field in ("error", "utility", "trials", "guided"):
            matrix = [[w["scores"][s][field] for s in labels] for w in x]
            actual = stats.mean([a[i] for a, i in zip(matrix, decisions, strict=True)])
            diff, reps = paired(decisions, matrix, boot if field == "error" else None)
            tasks.setdefault(field, []).append((actual, diff, reps))
    out = {"paths": dist}
    for k, values in tasks.items():
        avg, gap, sets = zip(*values, strict=True)
        delta = stats.mean(gap)
        ci = (
            None
            if sets[0] is None
            else np.quantile(np.mean(sets, axis=0), [0.025, 0.975]).tolist()
        )
        out[k] = {
            "online": stats.mean(avg),
            "mixed": stats.mean(avg) - delta,
            "difference": delta,
            "ci": ci,
        }
    return out


def summarize(rows):
    items = sorted(rows, key=lambda x: (x["group"], x["system"]))
    if len({(x["group"], x["system"]) for x in items}) != len(items) or any(
        x["output"] != 0 for x in items
    ):
        raise ValueError("Require one output per prospective system")
    all_results = {}
    for g in sorted({x["group"] for x in items} | {"simulated"}):
        sample = [
            x
            for x in items
            if x["group"] in (stats.SIMULATED if g == "simulated" else (g,))
        ]
        if not sample:
            continue
        idx = (
            stats.stratified([x["group"] for x in sample])
            if g == "simulated" or g in stats.SIMULATED
            else None
        )
        all_results[g] = {"n": len(sample)}
        for v in calibrate.ARMS:
            all_results[g][v] = {k: compare(sample, v, k, idx) for k in routes.KINDS}
    return all_results


def run(root: Path, pin: str, commitment: str) -> str:
    tables = summarize(recover(root, pin, commitment))
    main = ids.read(root / "outcomes.json", pin)
    anchor = ids.read(root / "fresh-summary.json", main["primary"])["tables"]
    for g, t in tables.items():
        for v in calibrate.ARMS:
            for k in routes.KINDS:
                expected = anchor[g][v]["method"][k]["primary"]
                if not all(
                    np.isclose(
                        t[v][k][f]["online"], expected[f], atol=1e-14, rtol=1e-14
                    )
                    for f in ("error", "trials", "guided")
                ):
                    raise ValueError("Mismatch with main study")
    return ids.write(
        root / "exchange.json",
        {
            "outcomes": pin,
            "commitment": commitment,
            "source": ids.sha(Path(__file__)),
            "tables": tables,
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("outcomes")
    p.add_argument("schedules")
    a = p.parse_args()
    print(run(a.root, a.outcomes, a.schedules))
