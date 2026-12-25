"""Group seeds and sensors within each system, then compare methods in pairs."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import records as r

from . import calibrate, contest, evidence, planning
from . import statistics as stats

METHODS = ("D", *contest.METHODS)
FIELDS = (
    "error",
    "selection",
    "training",
    "minimum",
    "slots",
    "trials",
    "invalid",
    "guided",
    "sponsored",
    "extended",
    "sponsor_count",
    "extra_count",
    "cost",
    "terms",
    "memory",
    "menus",
    "screened",
    "has_d",
    "has_structure",
    "has_core",
    "issues",
    "fallback",
)
TARGETS = ("D", "s00", "s18", "fixed", "guarded", "race", "local")


def _average(rows):
    return {k: stats.mean([v[k] for v in rows]) for k in FIELDS}


def collapse(records):
    """Preserve simultaneous costs and grouping even when the same D is reused."""
    packed = []
    for (g, name), rows in stats.by_system(records):
        if {x["seed"] for x in rows} != set(r.SEEDS):
            raise ValueError("Both registered seeds required")
        system = {"group": g, "system": name, "outputs": len(rows) // len(r.SEEDS)}
        for arm in calibrate.ARMS:
            sources = [v["arms"][arm] for v in rows]
            scores = {}
            for m in METHODS:
                items = [x[m] for x in sources]
                scores[m] = _average(items) | {
                    "prefix": _average([v["prefix"] for v in items]),
                    "regret": stats.mean(
                        [
                            planning.utility(x["counterfactual"]["floor"])
                            - planning.utility(x[m]["minimum"])
                            for x in sources
                        ]
                    ),
                    "beyond": any(
                        not stats.within(x[m]["minimum"], x["counterfactual"]["floor"])
                        for x in sources
                    ),
                }
            scores["sweep"] = {
                k: np.mean(
                    [[v[k] for v in x["sweep"]] for x in sources], axis=0
                ).tolist()
                for k in ("error", "minimum", "sponsored", "trials")
            }
            scores["floor"] = stats.mean(
                [x["counterfactual"]["floor"] for x in sources]
            )
            scores["range"] = stats.mean(
                [
                    planning.utility(x["counterfactual"]["floor"])
                    - planning.utility(max(v["minimum"] for v in x["sweep"]))
                    for x in sources
                ]
            )
            packed_arm = [v["counterfactual"] for v in sources]
            scores["shared"] = stats.mean([v["common"] for v in packed_arm])
            system[arm] = scores
        packed.append(system)
    return packed


def contrast(systems, bootstrap, arm):
    def results(m, prefix=False):
        return [x[arm][m]["prefix"] if prefix else x[arm][m] for x in systems]

    def errors(n, p=False):
        return np.array([a["error"] for a in results(n, p)])

    rows = {}
    for name in METHODS:
        profile = {}
        for p in (False, True):
            z = errors(name, p)
            profile["equal_trials" if p else "primary"] = _average(results(name, p)) | {
                "median": float(np.median(z)),
                "against": {
                    k: stats.paired(z, errors(k, p), bootstrap) for k in TARGETS
                },
                "against_coin": stats.paired(
                    z, (errors("D", p) + errors("s00", p)) / 2, bootstrap
                ),
            }
        failures = sum(v["beyond"] for v in results(name))
        rows[name] = profile | {
            "beyond": failures,
            "regret": stats.mean([x["regret"] for x in results(name)]),
        }
    sweep = {
        k: np.mean([x[arm]["sweep"][k] for x in systems], axis=0).tolist()
        for k in systems[0][arm]["sweep"]
    }
    return {
        "method": rows,
        "sweep": sweep,
        **{
            k: stats.mean([v[arm][k] for v in systems])
            for k in ("floor", "range", "shared")
        },
    }


def run_counts(values, arm):
    """These diagnostics use output-seed counts, never independent trials."""
    rows = {}
    for method in METHODS:
        cases = [x["arms"][arm][method] for x in values]
        claims = [c for v in cases for c in v["audit"]["claims"]]
        terms = [t for v in cases for t in v["audit"]["terms"]]
        truths = [x["truth"] for x in cases if x["truth"] is not None]
        truth = {
            k: sum(bool(q[k]) for q in truths)
            for k in (
                "chosen_role",
                "both_roles",
                "exact_roles",
                "true_single_map",
                "chosen_placement",
                "covered",
                "specific_suggestion",
                "nominated_role",
            )
        }
        rows[method] = {
            "runs": len(cases),
            "terms": len(terms),
            "known_structure": len(truths),
            "truth": truth,
            "allocations": dict(
                sorted(Counter(str(z["guided"]) for z in cases).items())
            ),
            "bought": sum(bool(v["sponsored"]) for v in cases),
            "sponsored": sum(bool(v["sponsor_count"]) for v in cases),
            "new_map": sum(bool(v["extra_count"]) for v in cases),
            "held_d": sum(v["has_d"] for v in cases),
            "held_structure": sum(v["has_structure"] for v in cases),
            "held_core": sum(v["has_core"] for v in cases),
            "different_from_d": sum(
                q["arms"][arm]["D"]["equation"] != v["equation"]
                for q, v in zip(values, cases, strict=True)
            ),
            "claims": dict(Counter(c["status"] for c in claims)),
            "funded_claims": dict(
                Counter(c["status"] for c in claims if c.get("sponsored"))
            ),
            "growth": sum(t["tail"]["bounded"] is False for t in terms),
            "unknown": sum(t["tail"]["bounded"] is None for t in terms),
            "drift_models": sum(
                any(t["tail"]["bounded"] is False for t in v["audit"]["terms"])
                for v in cases
            ),
            "refit_fallback": sum(v["fallback"] for v in cases),
            "forecast_issues": sum(v["issues"] for v in cases),
        }
    return rows


def table(rows, all_runs, *, sample=True):
    strata = [x["group"] for x in rows]
    idx = stats.stratified(strata) if sample else None
    out = {"n": len(rows)}
    for v in calibrate.ARMS:
        out[v] = contrast(rows, idx, v)
        out[v]["counts"] = run_counts(all_runs, v)
    for k in ("complete", "prefix"):

        def values(v, k=k):
            items = [s[v]["learned"] for s in rows]
            return np.array(
                [x["error"] if k == "complete" else x[k]["error"] for x in items]
            )

        out["learned_" + k] = stats.paired(values("LF"), values("L"), idx)
    return out


def summarize(records):
    systems = collapse(records)
    tables = {}
    for g in sorted({v["group"] for v in systems}):
        tables[g] = table(
            [r for r in systems if r["group"] == g],
            [y for y in records if y["group"] == g],
            sample=g in stats.SIMULATED,
        )
    sims = [v for v in systems if v["group"] in stats.SIMULATED]
    if sims:
        tabs = table(sims, [w for w in records if w["group"] in stats.SIMULATED])
        risk = tabs["LF"]["method"]["learned"]["beyond"]
        tabs["diagnostic_risk_upper"] = stats.upper_risk(risk, len(sims))
        tables["simulated"] = tabs
    unique = {v["key"]: v["cost"] for v in records}
    costs = {
        k: sum(v[k] for v in unique.values()) for k in ("profiles", "trials", "cold")
    }
    costs.update(
        {k: sum(v["cost"][k] for v in records) for k in ("requests", "states", "forms")}
    )
    return {"by_system": systems, "tables": tables, "cost": costs}


def run(sources: list[evidence.Source], target: Path):
    records = [x for s in sources for x in evidence.records(s)]
    summary = summarize(records)
    result = {
        "sources": calibrate.version("compare", "statistics", "evidence"),
        "inputs": [s.pin() for s in sources],
        **summary,
    }
    return ids.write(target, result)[ids.DIGEST]


def panels(tokens):
    return [evidence.Source(Path(a), Path(b), c, d) for a, b, c, d in tokens]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument(
        "--panel",
        action="append",
        required=True,
        nargs=4,
        metavar=("SOURCE", "RESULT", "SCORES", "STANDALONE"),
    )
    args = p.parse_args()
    print(run(panels(args.panel), args.target))
