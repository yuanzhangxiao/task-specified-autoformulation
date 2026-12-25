"""Join the frozen objective, allocation, trajectory scores and consequence checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import fit, modes, science, train
from scripts.transfer_hybrid import records as r

from . import calibrate, contest, evaluate, issue, standalone, study


@dataclass(frozen=True)
class Source:
    data: Path
    dest: Path
    score_pin: str
    cold_pin: str

    def pin(self):
        return {"scores": self.score_pin, "independent": self.cold_pin}


def load(source: Source, reproduce=True):
    """No forecasts may be dropped, including numeric failures."""
    d, folder = source.data, source.dest
    summary = ids.read(folder / "assessment.json", source.score_pin)
    lock = ids.read(folder / "forecasts.json", summary["forecast"])
    ref = lock["allocation"]
    allocation, book = study.checked(d, folder, ref)
    if (
        reproduce
        and evaluate.evaluate(d, folder, summary["forecast"]) != source.score_pin
    ):
        raise ValueError("Independent forecast replay failed")
    rec = ids.read(d / "decisions.json", allocation["reference"])
    cold = ids.read(folder / "standalone.json", source.cold_pin)
    if cold["allocation"] != ref or cold["control"] != ids.sha(
        Path(standalone.__file__)
    ):
        raise ValueError("Stale independent verification")
    states = ids.read(d / "states.json", rec["states"])["rows"]
    forms = ids.read(d / "forms.json", rec["forms"])["rows"]
    ids.exact(summary["cases"], set(book["cases"]))
    ids.exact(cold["cases"], set(book["cases"]))
    for key, spec in sorted(book["cases"].items()):
        row = ids.read(folder / "allocation" / f"{key}.json", allocation["cases"][key])
        refit = ids.read(d / "decisions" / f"{key}.json", rec["results"][key])[
            "primary"
        ]
        check = ids.read(folder / "standalone" / f"{key}.json", cold["cases"][key])
        if check["context"] != {
            "allocation": ref,
            "control": cold["control"],
            "key": key,
        } or set(check["checks"]) != {
            contest.key(v, s, m)
            for v in calibrate.ARMS
            for s in r.SEEDS
            for m in ("learned", "s18", "guarded", "race")
        }:
            raise ValueError("Missing independent policies")
        yield (
            key,
            spec,
            row,
            refit,
            check,
            summary["cases"][key],
            lock["cases"][key],
            {
                seed: (states[f"{key}-{seed}"], forms[f"{key}-{seed}"])
                for seed in r.SEEDS
            },
        )


def truth(label, record, model, invited, proposals, n):
    """Compare the realized graph with known simulator roles only in evaluation."""
    h = fit.as_hypothesis(model["pick"], model["refit"])
    payload = issue.model(record, model) | {
        "operators": invited["operators"],
        "graph": modes.graph(h.terms, len(record["scale"])),
    }
    return science.controlled(label, payload, proposals, n)


def flat(row, entry, measured, locked):
    """Join each forecast by its exact model fingerprint."""
    path = entry["model"]
    model = row["models"][path]
    h = fit.as_hypothesis(model["pick"], model["refit"])
    return {k: v for k, v in entry.items() if k not in ("ledger", "check")} | {
        "error": measured["scores"][path]["mean"],
        "selection": h.selection,
        "training": model["training"],
        "fallback": model["refit_fallback"],
        "issues": len(locked["issues"].get(path, [])),
        "terms": len(h.terms),
        "memory": sum(x.dimension for x in h.terms),
        "sponsor_count": sum(bool(x) for x in h.origins),
        "extra_count": sum(not modes.ordinary(x) for x in h.terms),
        "cost": h.cost,
        "equation": ids.content_hash([model["pick"]["terms"], model["refit"]]),
    }


def records(source: Source, reproduce=True):
    """One observation per output and seed. Averaging happens at the system level."""
    for key, spec, row, trace, _, meas, issued, language in load(source, reproduce):
        label = meas["label"]
        n = r.training(source.data, key, spec).split()[0].x.shape[1]
        for seed in r.SEEDS:
            states, forms = language[seed]
            values = {}
            proofs = {}
            for arm in calibrate.ARMS:
                guide = train.name(arm, seed)
                values[arm] = {}
                for method in (contest.ANCHOR, *contest.METHODS):
                    name = contest.key(arm, seed, method)
                    entry = row["complete"][name]
                    v = flat(row, entry, meas, issued)
                    trial = flat(row, row["prefix"][name], meas, issued)
                    model = row["models"][v["model"]]
                    src = "D" if name == "D" else guide
                    expected = states["states"] if name != "D" else []
                    token = (src, v["model"])
                    if token not in proofs:
                        proofs[token] = truth(
                            label, row, model, trace[src], expected, n
                        )
                    values[arm][method] = v | {
                        "prefix": trial,
                        "truth": proofs[token],
                        "audit": row["checks"][entry["check"]],
                    }
                values[arm]["counterfactual"] = row["ceiling"][guide]
                values[arm]["sweep"] = []
                for method in (*contest.SWEEP, "D"):
                    e = row["complete"][contest.key(arm, seed, method)]
                    values[arm]["sweep"].append(
                        {
                            "error": meas["scores"][e["model"]]["mean"],
                            **{
                                k: e[k]
                                for k in ("minimum", "guided", "sponsored", "trials")
                            },
                        }
                    )
            yield {k: label[k] for k in ("group", "system", "output")} | {
                "seed": seed,
                "key": key,
                "arms": values,
                "null": trace["D"]["null"]["selection"],
                "cost": {
                    "profiles": row["unique_profiles"],
                    "trials": row["unique_trials"],
                    "cold": 16,
                    "states": states.get("used", 0),
                    "forms": forms.get("used", 0),
                    "requests": sum(
                        "request" in t and t["request"] is not None
                        for t in (states, forms)
                    ),
                },
            }
