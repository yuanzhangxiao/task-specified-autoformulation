"""Read the precommitted stopping decisions and score their matched-trial forecasts."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import records as r
from scripts.transfer_hybrid import score, train

from . import calibrate, contest, evidence, handoff, issue
from . import statistics as stats

SIDES = ("D", "s18", "learned", "switch")


def details(source: evidence.Source, supplement: str):
    data, dest = source.data, source.dest
    choices = ids.read(dest / "stopping.json", supplement)
    grades = ids.read(dest / "assessment.json", source.score_pin)
    main = ids.read(dest / "forecasts.json", grades["forecast"])["allocation"]
    spec = ids.read(dest / "allocation.json", main)
    book = r.release(data, spec["design"])
    expected = {
        "allocation": main,
        "calibration": handoff.STOP,
        "source": ids.sha(Path(handoff.__file__)),
        "forecast_module": ids.sha(Path(issue.__file__)),
    }
    if {k: v for k, v in choices.items() if k not in ("cases", ids.DIGEST)} != expected:
        raise ValueError("Supplement changed")
    ids.exact(choices["cases"], set(book["cases"]))
    for k, item in choices["cases"].items():
        raw = ids.read(dest / "allocation" / f"{k}.json", spec["cases"][k])
        pick = ids.read(dest / "stopping" / f"{k}.json", item["selection"])
        if pick["context"] != expected | {"key": k}:
            raise ValueError("Misaligned stopping result")
        status = grades["cases"][k]
        lab = status["label"]
        keys = sorted(pick["models"])
        arrays = r.load(
            dest / "stopping" / f"{k}.npz", item["forecasts"], *["p" + u for u in keys]
        )
        signals, issues = issue.predict(
            raw | {"models": pick["models"]}, r.request(data, k, book["cases"][k])
        )
        if issues != item["issues"] or any(
            not np.array_equal(v, signals["p" + z])
            for v, z in zip(arrays, keys, strict=True)
        ):
            raise ValueError("Supplemental forecasts diverged")
        (y,) = r.load(data / "vault" / f"{k}.npz", book["cases"][k]["answers"], "y")
        losses = {
            z: score.loss(y, v, raw["variance"])["mean"]
            for z, v in zip(keys, arrays, strict=True)
        }
        for seed in r.SEEDS:
            result = {q: lab[q] for q in ("group", "system", "output")} | {
                "seed": seed,
                "key": k,
                "cap": pick["cap"],
            }
            for arm in calibrate.ARMS:
                sw = pick["selected"][train.name(arm, seed)]
                opts = {
                    "at": sw["at"],
                    "trials": sw["trials"],
                    "sponsored": sw["sponsored"],
                }
                for tag in SIDES:
                    idx = contest.key(arm, seed, tag)
                    src = sw["source"] if tag == "switch" else idx
                    v = raw["complete"][src]
                    if pick["prefix"][idx]["trials"] != pick["cap"]:
                        raise ValueError("Unmatched expenditure")
                    opts[tag] = {
                        "error": status["scores"][v["model"]]["mean"],
                        "minimum": v["minimum"],
                        "prefix": losses[pick["prefix"][idx]["model"]],
                    }
                result[arm] = opts
            yield result


def table(links):
    all_rows = [x for s, pin in links for x in details(s, pin)]
    results = {}
    for label in [*sorted({x["group"] for x in all_rows}), "simulated"]:
        records = [
            x
            for x in all_rows
            if (
                x["group"] in stats.SIMULATED
                if label == "simulated"
                else x["group"] == label
            )
        ]
        if not records:
            continue
        groups = list(stats.by_system(records))
        idx = (
            stats.stratified([g for (g, _), _ in groups])
            if label == "simulated"
            else None
        )
        results[label] = {"count": len(groups)}
        for arm in calibrate.ARMS:
            cols = {"stops": dict(Counter(str(x[arm]["at"]) for x in records))}
            for loss in ("error", "minimum", "prefix"):
                values = {
                    k: [
                        stats.mean([w[arm][k][loss] for w in block])
                        for _, block in groups
                    ]
                    for k in SIDES
                }
                cols[loss] = {
                    "mean": stats.mean(values["switch"]),
                    "trial_baselines": {k: stats.mean(v) for k, v in values.items()},
                    "against": {
                        k: stats.paired(values["switch"], values[k], idx)
                        for k in SIDES[:-1]
                    },
                }
            results[label][arm] = cols
    return {"tables": results, "output_seed": all_rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--panel", nargs=5, action="append", required=True)
    a = cli.parse_args()
    study = [(evidence.Source(Path(s), Path(d), p, c), t) for s, d, p, c, t in a.panel]
    report = table(study) | {
        "evidence": [s.pin() | {"transfer": t} for s, t in study],
        "version": ids.sha(Path(__file__)),
    }
    print(ids.write(a.dest, report)[ids.DIGEST])
