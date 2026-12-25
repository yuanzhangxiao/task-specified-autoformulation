"""Compare final-round guidance to the original numerical and two-stream policies."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import records as r
from scripts.transfer_hybrid import score, train

from . import calibrate, contest, display, issue, late, study
from . import statistics as stats


def rows(root: Path, pin: str, result: str | None, earlier: Path | None):
    if earlier is None:
        outcomes = ids.read(root / "outcomes.json", result)
        link = outcomes["lock"]
        folder = root
    else:
        old = ids.read(root / "past-summary.json", display.OLD_MAIN)
        outcomes = {"panels": {"development": old["inputs"][0]["scores"]}}
        link = late.OLD
        folder = root / "development"
    checked = ids.read(folder / "final-round.json", pin)
    if checked["lock"] != link or late.run(root, link, earlier) != pin:
        raise ValueError("Different shared-parent commitment")
    for label, (data, dest, primary) in late.panels(root, earlier, link).items():
        enrolled, book = study.checked(data, dest, primary)
        main = ids.read(dest / "assessment.json", outcomes["panels"][label])
        if ids.read(dest / "forecasts.json", main["forecast"])["allocation"] != primary:
            raise ValueError("Did not score the original forecasts")
        jobs = checked["panels"][label]
        ids.exact(jobs, set(book["cases"]))
        for key, job in jobs.items():
            spec = book["cases"][key]
            base = ids.read(
                dest / "allocation" / (key + ".json"), enrolled["cases"][key]
            )
            original = main["cases"][key]
            dr = dest / "final-round"
            choices = ids.read(dr / (key + ".json"), job["selection"])
            names = sorted(choices["models"])
            values = r.load(
                dr / (key + ".npz"), job["forecast"], *["p" + n for n in names]
            )
            reissued, issues = issue.predict(choices, r.request(data, key, spec))
            if issues != job["issues"] or any(
                not np.array_equal(reissued["p" + n], v)
                for n, v in zip(names, values, strict=True)
            ):
                raise ValueError("Forecast changed")
            (y,) = r.load(data / "vault" / (key + ".npz"), spec["answers"], "y")
            err = {
                n: score.loss(y, v, base["variance"])["mean"]
                for n, v in zip(names, values, strict=True)
            }
            ref = choices["complete"]["D"]["model"]
            if (
                ref != base["complete"]["D"]["model"]
                or err[ref] != original["scores"][ref]["mean"]
            ):
                raise ValueError("Different numerical anchor")
            for seed in r.SEEDS:
                entry = {
                    k: original["label"][k] for k in ("group", "system", "output")
                } | {"seed": seed, "key": key, "actual_cap": choices["matched"]}
                for arm in ("D", *calibrate.ARMS):
                    word = train.name(arm, seed)
                    pick = choices["complete"][word]
                    mid = pick["model"]
                    entry[arm] = {
                        **{
                            k: pick[k]
                            for k in ("sponsored", "trials", "new_fits", "minimum")
                        },
                        "error": err[mid],
                        "matched": err[choices["prefix"][word]["model"]],
                        "selected_nomination": any(
                            choices["models"][mid]["pick"]["origins"]
                        ),
                        "changed": pick["equation"]
                        != choices["complete"]["D"]["equation"],
                        "issues": len(issues.get(mid, [])),
                    }
                    if arm != "D":
                        for method in ("learned", "s18"):
                            other = base["complete"][contest.key(arm, seed, method)][
                                "model"
                            ]
                            entry[arm][method] = original["scores"][other]["mean"]
                yield entry


def aggregate(observations, bootstrap=True):
    units = list(stats.by_system(observations))
    idx = stats.stratified([k[0] for k, _ in units]) if bootstrap else None
    out = {"n": len(units), "runs": len(observations)}

    def field(arm, key):
        return np.array(
            [stats.mean([x[arm][key] for x in group]) for _, group in units]
        )

    for arm in ("D", *calibrate.ARMS):
        v = {
            k: stats.mean(field(arm, k))
            for k in ("error", "matched", "minimum", "trials", "sponsored")
        }
        v.update(
            {
                k: sum(bool(x[arm][k]) for x in observations)
                for k in ("changed", "selected_nomination", "new_fits", "issues")
            }
        )
        if arm != "D":
            error = field(arm, "error")
            v["against"] = {
                k: stats.paired(error, field(arm, k), idx) for k in ("s18", "learned")
            }
            v["against"]["D"] = stats.paired(error, field("D", "error"), idx)
            v["matched_D"] = stats.paired(
                field(arm, "matched"), field("D", "matched"), idx
            )
        out[arm] = v
    out["realized_cap"] = stats.mean(
        [stats.mean([x["actual_cap"] for x in group]) for _, group in units]
    )
    return out


def run(root: Path, pin: str, result: str | None, earlier: Path | None):
    values = list(rows(root, pin, result, earlier))
    tables = {}
    for g in sorted({x["group"] for x in values}):
        tables[g] = aggregate(
            [x for x in values if x["group"] == g], g in stats.SIMULATED
        )
    synthetic = [x for x in values if x["group"] in stats.SIMULATED]
    if synthetic:
        tables["simulated"] = aggregate(synthetic)
    goal = root / "development" if earlier else root
    return ids.write(
        goal / "final-round-scores.json",
        {
            "lock": pin,
            "results": result or display.OLD_MAIN,
            "source": ids.sha(Path(__file__)),
            "tables": tables,
            "runs": values,
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    spec = p.add_mutually_exclusive_group(required=True)
    spec.add_argument("--earlier", type=Path)
    spec.add_argument("--outcomes")
    a = p.parse_args()
    print(run(a.root, a.pin, a.outcomes, a.earlier))
