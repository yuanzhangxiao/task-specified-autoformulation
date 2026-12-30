"""Join authorized release data to pre-existing decisions. No model selection."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import runner
from scripts.independent_verifier import training as public
from scripts.scratch_transfer import recount, registry, report
from scripts.scratch_transfer import statistics as ss

from . import arms, bounds, issue, statistics


@dataclass(frozen=True)
class Study:
    panel: Path
    base: Path
    root: Path
    scores: dict
    train: dict
    decision: dict
    prior: dict
    roster: dict
    files: dict
    truth: dict


def open_panel(panel: Path, base: Path, root: Path, pin: str) -> Study:
    """Open released targets only under a complete, scored and pinned comparison."""
    scores = ids.read(root / "analysis/recount.json", pin)
    files = scores["inputs"]
    train = ids.read(root / "analysis/training.json", files["assigned"])
    decision, prior, _ = issue.load_lock(panel, base, root, train["training"])
    issued = recount._locked(root / "issued/lock.json", files["issued"])
    roster = registry.cases(panel, decision["manifest"])
    truth = recount._locked(panel / "reference.json", files["truth"])["systems"]
    records = {(r["id"], r["arm"]): r for r in issued["records"]}
    if (
        not (set(roster) == set(scores["cases"]) == set(truth) == set(train["cases"]))
        or issued["manifest_sha256"] != decision["manifest"]
        or issued["arms"] != decision["arms"]
        or len(records) != len(issued["records"])
        or set(records) != {(k, tag) for k in roster for tag in decision["arms"]}
    ):
        raise ValueError("Incomplete report roster")
    return Study(
        panel, base, root, scores, train, decision, prior, roster, records, truth
    )


def _provenance(st: Study, name: str):
    folder = st.root / "fits" / name
    record = st.decision["jobs"][name]["extension"]
    run = p.load(folder / "result.json", record["result"])
    task = p.load(folder / "assignment.json", record["assignment"])
    saved = p.load(folder / "screen.json", task["screen"])
    if (
        run["registration"] != record["assignment"]
        or saved["previous"] != task["previous"]
    ):
        raise ValueError("Inconsistent pre-fit evidence")
    return saved["details"], run


def _terms(run):
    results = []
    for s in run["slots"].values():
        nomination = s.get("nomination", {})
        start = s.get("initial", {})
        fit = s["result"]
        row = {
            "slot": s["slot"],
            "source": s["source"],
            "admitted": s["admissible"],
            "nmse": fit["loss"] if fit else None,
            "calls": s["work"]["calls"],
            "term": nomination.get("term"),
            "closest": nomination.get("closest_library_cosine"),
            "factors": start.get("factors"),
            "drop": start.get("drop"),
            "receiver": start.get("receiver"),
            "source_role": start.get("source"),
            "target": start.get("target"),
            "reasons": s["reasons"],
            "deletion": s.get("deletion"),
        }
        results.append(row)
    return results


def _model(st: Study, key, rep, policy):
    label = f"{policy}.s{rep}"
    job = f"{key}/s{rep}"
    pin = st.decision["jobs"][job]["models"][label]
    if pin != st.train["cases"][key][label]["model"]:
        raise ValueError("Unrecognized model")
    if policy in arms.ADDITIONAL:
        return p.load(st.root / "fits" / job / "models" / (policy + ".json"), pin)
    return ids.read(st.base / "fits" / job / policy / "result.json", pin)


def _explain(t, model, library):
    # Attach only the display metadata of its authenticated parent.
    if model["inputs"] != library["inputs"]:
        raise ValueError("Different public task")
    extra = {
        k: library[k] for k in ("covered", "settings", "keys", "residuals", "gate")
    }
    result = runner.explain(
        t.brief,
        model | extra | {"parent": library[ids.DIGEST], ids.DIGEST: p.digest(model)},
    )
    return result["equations"]


def _forecast(st: Study, key: str, label: str) -> dict:
    path = st.root / "issued" / key / label / "forecasts.json"
    f = recount._locked(path, st.files[key, label]["sha256"])
    if f["model"] != st.train["cases"][key][label]["model"]:
        raise ValueError("Wrong plotted model")
    return {k: v["forecast"]["curve"]["targets"] for k, v in f["responses"].items()}


def _readout(st: Study, key, rep, t, future):
    """Retrieve every start and the nominated intervention before reading its gain."""
    name = f"{key}/s{rep}"
    d, run = _provenance(st, name)
    row = st.train["diagnostics"][name]
    library = _model(st, key, rep, "library")
    if (
        run["library"] != library[p.SEAL]
        or d["scope"] != row["scope"]
        or d["diagnostic"] != row["diagnostic"]
    ):
        raise ValueError("Unmatched model or diagnosis")
    tag = f"library.s{rep}"
    loss = st.scores["cases"][key][tag]["nmse"]
    scale = st.truth[key]["training_variance"]
    limits = bounds.check(t, d, future, scale, loss)
    extended = {k: _model(st, key, rep, k) for k in arms.ADDITIONAL}
    points = {"library": library, **extended}
    witnesses = d.get("bound", {}).get("witnesses", [])
    examples = []
    for witness in witnesses:
        examples.append(bounds.matched_pair(t, witness, points))
    for k, x in extended.items():
        if (
            x["result"] != p.digest(run)
            or x["selected"] != run["decisions"][k]["selected"]
        ):
            raise ValueError("Mismatched extended model")
    body = {
        "screen": d["original"],
        "scope": d["scope"],
        "intervention": d["diagnostic"],
        "bounds": limits,
        "witnesses": witnesses,
        "evidence": examples,
        "site": d.get("site"),
        "diagnostic": row,
        "trials": _terms(run),
        "attempted": {k: r["slots"] for k, r in run["decisions"].items()},
    }
    return body, {k: _explain(t, v, library) for k, v in extended.items()}


def describe(st: Study, key: str) -> dict:
    """Release forecast traces, equations and the matched training examples together."""
    item = st.roster[key]
    prompt, questions = report._public(st.panel, item)
    t = public.receive(registry.public_paths(st.panel, item)[0])
    schedule = recount._locked(
        st.panel / item["schedules"], item["sha256"]["schedules"]
    )
    batch = recount._factorial(schedule["batch"])
    truth = st.truth[key]["targets"]
    observations = {s: {k: v[int(s)] for k, v in truth.items()} for s in batch}
    future = [q | {"targets": observations[s]} for s, q in batch.items()]
    models, diagnostics = {}, {}
    for i in registry.REPS:
        r, extra = _readout(st, key, i, t, future)
        diagnostics["s" + str(i)] = r
        for k, eq in extra.items():
            models[f"{k}.s{i}"] = eq
    settings = {}
    for label in st.prior["arms"]:
        policy = label.split(".")[0]
        pin = st.train["cases"][key][label]["model"]
        eq = report._equations(st.base, key, label, policy, pin, st.prior)
        models[label] = eq["equations"]
        if policy == "library":
            settings = {"time_unit": eq["time_unit"], "aliases": eq["aliases"]}
    if set(models) != set(st.decision["arms"]):
        raise ValueError("Different equation list")
    return {
        "id": key,
        "brief": prompt,
        "schedules": questions,
        "observations": observations,
        "settings": settings,
        "equations": models,
        "diagnostics": diagnostics,
        "predictions": {k: _forecast(st, key, k) for k in models},
        "scores": st.scores["cases"][key],
        "fits": st.train["cases"][key],
        "family": st.scores["families"][key],
    }


def diagnostic_table(case: dict) -> list[dict]:
    rows = []
    for rep, v in case["diagnostics"].items():
        screen = v["screen"]
        best = screen.get("best") or {}
        means = screen.get("means", {})
        sites = v["diagnostic"]["new_terms"]
        info = v["diagnostic"]
        row = {
            "id": case["id"],
            "family": case["family"],
            "repetition": rep,
            "gate": screen["stage"],
            "scope": v["scope"],
            "intervention": v["intervention"],
            "stable_refit": screen.get("stable_refit"),
            "sites": screen.get("locations"),
            "within_sample": screen.get("within_sample"),
            "passed_keep": screen.get("passed_keep"),
            "passed_refit": screen.get("passed_refit"),
            "keep": means.get("keep"),
            "refit": means.get("refit"),
            "best_surface": best.get("mean"),
            "best_keep_wins": best.get("checks", {}).get("keep", {}).get("wins"),
            "best_refit_wins": best.get("checks", {}).get("refit", {}).get("wins"),
            "missing": " | ".join(
                w["source"] + " -> " + w["target"] for w in v["witnesses"]
            ),
            "training_lower_bound": v["bounds"].get("training"),
            "released_lower_bound": v["bounds"].get("released"),
            "operations": " | ".join(info["operations"]),
            "finish": info["finish"],
            "bound_terms": sites.get("terms"),
            "distinct": sites.get("distinct"),
            "novel": sites.get("below_099"),
        }
        for name in statistics.HYBRID:
            tag = f"{name}.{rep}"
            fit = case["fits"][tag]
            row.update(
                {
                    name + "_train": fit["training_nmse"],
                    name + "_forecast": case["scores"][tag]["nmse"],
                    name + "_source": fit["source"],
                    name + "_formal": fit["formal"],
                    name + "_choice": fit.get("decision"),
                    name + "_operation": fit.get("selected_operation"),
                    name + "_calls": fit["calls"],
                    name + "_starts": fit["starts"],
                }
            )
        rows.append(row)
    return rows


def summary_table(case: dict) -> dict:
    row = {"id": case["id"], "family": case["family"]}
    for method in (*statistics.SIMPLE, *statistics.HYBRID):
        row[method] = mean(case["scores"][k]["nmse"] for k in statistics.labels(method))
    row["ordinary"] = sum(
        v["scope"] == "ordinary" for v in case["diagnostics"].values()
    )
    row["broader"] = sum(v["scope"] == "broader" for v in case["diagnostics"].values())
    row["witness"] = sum(bool(v["witnesses"]) for v in case["diagnostics"].values())
    row["llm_kept"] = sum(
        case["fits"][k]["proposed"] for k in statistics.labels("wide_llm")
    )
    row["route_kept"] = sum(
        case["fits"][k]["source"] == "graph" for k in statistics.labels("routed")
    )
    return row


def _tally(examples, first: str, second: str):
    comparisons = []
    for case, rep, _ in examples:
        vals = ss.comparison(
            case["scores"][first + "." + rep]["nmse"],
            case["scores"][second + "." + rep]["nmse"],
        )
        comparisons.append(vals)
    return {
        "counts": dict(Counter(r["outcome"] for r in comparisons)),
        "material": dict(Counter(r["material"] for r in comparisons)),
        "delta": mean(r["delta"] for r in comparisons) if comparisons else None,
    }


def aggregate(examples: list) -> dict:
    """Count proposals separately from fitted terms, then compare matched starts."""
    language = [
        trial
        for _, _, job in examples
        for trial in job["trials"]
        if trial["source"] == "language"
    ]
    ops = [x for _, _, v in examples for x in v["diagnostic"]["operations"]]
    terms = [v["diagnostic"]["new_terms"] for _, _, v in examples]
    kept = [
        item for item in examples if item[0]["fits"]["wide_llm." + item[1]]["proposed"]
    ]
    witnesses = [e for e in examples if e[2]["witnesses"]]
    gates = Counter(x["screen"]["stage"] for _, _, x in examples)
    return {
        "fits": len(examples),
        "systems": len({c["id"] for c, _, _ in examples}),
        "gates": dict(gates),
        "witnesses": len(witnesses),
        "operations": len(ops),
        "unique_operations": len(set(ops)),
        "term_profile": {
            k: sum(t.get(k, 0) for t in terms)
            for k in ("terms", "unusable", "nonadjustable", "distinct", "below_099")
        },
        "language_starts": len(language),
        "novel_starts": sum(t["closest"] < 0.99 for t in language),
        "admitted": sum(t["admitted"] for t in language),
        "kept": len(kept),
        "kept_systems": len({c["id"] for c, _, _ in kept}),
        "kept_novel": sum(
            t["fits"]["wide_llm." + r]["closest"] < 0.99 for t, r, _ in kept
        ),
        "kept_vs_library": _tally(kept, "wide_llm", "library"),
        "vs_completion": _tally(examples, "wide_llm", "library"),
        "vs_control": _tally(examples, "wide_llm", "wide_library"),
        "route_vs_restart": _tally(examples, "routed", "restart"),
        "route_vs_library": _tally(examples, "routed", "library"),
    }


def cohorts(cases: list[dict]) -> dict:
    """Describe subsets. Do not pool repetitions for inference."""
    pairs = [(c, i, v) for c in cases for i, v in c["diagnostics"].items()]
    return {
        k: aggregate(v)
        for k, v in {
            "all": pairs,
            **{
                s: [u for u in pairs if u[2]["scope"] == s]
                for s in ("ordinary", "broader", "closed")
            },
            "routed": [u for u in pairs if u[2]["intervention"] == "missing_route"],
            "no_local_transfer": [
                u for u in pairs if u[2]["screen"]["stage"] == "no_shared_rate_evidence"
            ],
            "restart": [u for u in pairs if u[2]["intervention"] == "restart"],
        }.items()
    }
