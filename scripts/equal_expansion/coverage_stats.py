"""Post-hoc paired forecast summaries by exact deterministic coverage."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash

from . import (
    analysis,
    coverage_controls,
    coverage_join,
    coverage_replay,
    coverage_sources,
    family_space,
    membership,
    menus,
    panel,
    study,
)

PANELS = ("original", "both", "first", "second")
SPLITS = ("catalogue", "possible", "offered", "template", "literal")


def _term_summary(data: dict) -> dict:
    """Count distinct functions, correcting for scale, binding and algebraic aliases."""
    terms = coverage_join._decode(data["terms"])
    by_key = defaultdict(list)
    for i, t in enumerate(terms):
        poly = coverage_sources._poly(t)
        signature = tuple(sorted((k, v / poly[min(poly)]) for k, v in poly.items()))
        by_key[signature].append(i)
    # An independent nonzero minor separates every remaining pair, even
    # when a constant and both original input coefficients are free.
    representatives = [group[0] for group in by_key.values()]
    probes = membership.Probes(7)
    projected = membership.project(
        probes.affine(), [probes.column(terms[i]) for i in representatives]
    )
    for a, b in combinations(projected, 2):
        if not any(
            0 not in a[i] * b[j] - b[i] * a[j] for i, j in combinations(range(4), 2)
        ):
            raise ArithmeticError("Could not distinguish two selected terms")
    counts = Counter()
    for group in by_key.values():
        sizes = {
            0 if i in data["outside"] else len(data["identities"][str(i)])
            for i in group
        }
        if len(sizes) != 1:
            raise ValueError("Disagreement between aliases")
        counts[str(sizes.pop())] += 1
    return {
        "raw": len(terms),
        "distinct": len(by_key),
        "terms_needed": dict(counts),
        "aliases": list(by_key.values()),
    }


def _key(row: dict) -> tuple:
    return tuple(row[k] for k in ("id", "budget", "draw", "method"))


def combine(joined: dict, replay: dict, sources: dict) -> tuple[list, list]:
    """Pair frozen fits on their own schedules and on the common 48 schedules."""
    values = {_key(r): r for r in replay["trials"]}
    ids = {r["case"]: r["id"] for r in joined["laws"]}
    added = {
        (ids[r["case"]], r["budget"], r["draw"], r["method"]): bool(
            set(r["keys"]) & set(sources["outside"])
        )
        for r in sources["choices"]
    }
    if (
        len(values) != len(replay["trials"])
        or len(values) != len(joined["trials"])
        or len(ids) != len(joined["laws"])
        or len(set(ids.values())) != len(ids)
        or len(added) != len(sources["choices"])
        or not added.keys() <= values.keys()
        or len(values)
        != len(ids) * len(family_space.BUDGETS) * len(menus.METHODS) * len(study.SHIFTS)
    ):
        raise ValueError("Incomplete replay")
    archive, trials = defaultdict(list), []
    for item in joined["trials"]:
        key = _key(item)
        if (
            key not in values
            or item["used_20b"] != (key in added)
            or ids[item["case"]] != item["id"]
        ):
            raise ValueError("Missing or duplicate forecast")
        pair = np.asarray(values.pop(key)["events"])
        if (
            pair.shape != (2, 24)
            or not np.isfinite(pair).all()
            or np.min(pair) < 0
            or abs(
                pair[family_space.BUDGETS.index(item["budget"])].mean() - item["fresh"]
            )
            > 1e-10
        ):
            raise ValueError("Unmatched schedule or forecast error")
        row = item | {
            "original": item["fresh"],
            "first": float(pair[0].mean()),
            "second": float(pair[1].mean()),
            "both": float(pair.mean()),
            "used_outside": added.get(key, False),
        }
        trials.append(row)
        archive[key[0], key[1], key[3]].append(row)
    laws = []
    for law in joined["laws"]:
        # Sensitivity only. The generator's weighted sums all have the form
        # g(aX+bY), with sigmoid equivalent to a rescaled, shifted tanh.
        result = law | {"template": law["catalogue"] or law["group"] == "direction"}
        paired = set()
        for budget in family_space.BUDGETS:
            methods = {}
            for method in menus.METHODS:
                group = archive[law["id"], budget, method]
                if len(group) != len(study.SHIFTS) or len(
                    {r["seed"] for r in group}
                ) != len(group):
                    raise ValueError("Incomplete seeds")
                paired.add(tuple(sorted((r["draw"], r["seed"]) for r in group)))
                methods[method] = {
                    **{k: fmean(d[k] for d in group) for k in PANELS},
                    **{
                        k: sum(d[k] for d in group)
                        for k in (
                            "offered",
                            "selected_identity",
                            "used_20b",
                            "used_outside",
                        )
                    },
                }
            result[budget] = law[budget] | {"methods": methods}
        if len(paired) != 1:
            raise ValueError("Mismatched method or budget seeds")
        laws.append(result)
    return laws, trials


def summarize(laws: list[dict], budget: str, panel: str) -> dict:
    """Use one paired observation per law, keeping repetitions together."""
    if not laws:
        return {"n": 0}
    ids = analysis.paired_indices([row["group"] for row in laws])
    rows = [r[budget]["methods"] for r in laws]
    x = {m: np.array([d[m][panel] for d in rows]) for m in menus.METHODS}
    summary = {}
    for method, values in x.items():
        record = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            **{
                k: sum(r[method][k] for r in rows)
                for k in ("offered", "selected_identity", "used_20b", "used_outside")
            },
        }
        if method != "deterministic":
            diff = analysis.difference(values, x["deterministic"], ids)
            for key in ("most_helpful", "least_helpful"):
                diff[key] = laws[diff.pop(key + "_index")]["id"]
            record["vs_deterministic"] = diff
        summary[method] = record
    return {"n": len(laws), "methods": summary}


def stratify(laws: list[dict], budget: str, panel: str) -> dict:
    """Keep the same classification for all three arms and all outcomes."""
    result = {"all": summarize(laws, budget, panel)}
    for split in SPLITS:
        rows = [[], []]
        for law in laws:
            inside = law[split] if split in law else law[budget][split]
            rows[int(inside)].append(law)
        result[split] = {
            tag: summarize(group, budget, panel)
            for tag, group in zip(("outside", "inside"), rows, strict=True)
        }
    result["outside_detail"] = {
        tag: summarize(
            [r for r in laws if not r["catalogue"] and r["literal"] == flag],
            budget,
            panel,
        )
        for tag, flag in [("expressible", True), ("other", False)]
    }
    result["gap"] = {}
    for method in ("20b", "combined"):
        delta = np.array(
            [
                law[budget]["methods"][method][panel]
                - law[budget]["methods"]["deterministic"][panel]
                for law in laws
            ]
        )
        largest = int(np.argmax(abs(delta)))
        indices = np.arange(len(laws)) != largest
        result["gap"][method] = {
            "sum": float(delta.sum()),
            "largest_id": laws[largest]["id"],
            "largest_contribution": float(delta[largest]),
            "without_largest": float(delta[indices].mean()) if indices.any() else None,
            "by_group": {
                key: float(
                    delta[[bool(r.get(key, r[budget].get(key))) for r in laws]].sum()
                )
                for key in SPLITS
            },
        }
    return result


def analyze(folder: Path) -> tuple[dict, list]:
    """Validate replay provenance before joining the loss and membership tables."""
    joined = coverage_join.load(folder)
    controls = coverage_controls.load(folder, joined)
    replay = sealed_read(folder / "replay/summary.json")
    plan = sealed_read(folder / "replay/plan.json")
    sources = sealed_read(folder / "sources/summary.json")
    if (
        plan["joined"] != joined["artifact_sha256"]
        or plan["artifact_sha256"] != replay["plan"]
        or plan["script"] != content_hash(Path(coverage_replay.__file__).read_text())
        or sources["script"]
        != content_hash(Path(coverage_sources.__file__).read_text())
        or sources["plan"] != joined["plan"]
    ):
        raise ValueError("Different evaluation inputs")
    laws, trials = combine(joined, replay, sources)
    for law in laws:
        truth = panel.draw()[law["id"] - 1]
        if truth.label() != law["shape"] or truth.scale != law["scale"]:
            raise ValueError("Mismatch with the archived generating function")
        law["gain"] = truth.gain
        for budget in family_space.BUDGETS:
            ref = controls["cases"][law["case"]][budget]
            if any(
                law[budget]["methods"][m]["original"] != ref[m] for m in menus.METHODS
            ):
                raise ValueError("Different original means")
    raw = controls["untruncated"]
    wanted = {r["id"] for r in laws if r["literal"] and not r["catalogue"]}
    if Counter(r["id"] for r in raw) != Counter({i: len(study.SHIFTS) for i in wanted}):
        raise ValueError("Incomplete responses before truncation")
    return {
        "laws": laws,
        "untruncated": {
            "n": len(raw),
            "represented": sum(r["represented"] for r in raw),
        },
        "controls": {
            budget: {
                name: {
                    metric: fmean(
                        controls["cases"][law["case"]][budget][metric]
                        for law in laws
                        if law["catalogue"] == inside
                    )
                    for metric in controls["cases"][laws[0]["case"]][budget]
                }
                for name, inside in [("inside", True), ("outside", False)]
            }
            for budget in family_space.BUDGETS
        },
        "terms": _term_summary(sources),
        "max_event_change": max(r["max_change"] for r in replay["trials"]),
        "tables": {
            budget: {v: stratify(laws, budget, v) for v in PANELS}
            for budget in family_space.BUDGETS
        },
        "inputs": [g["artifact_sha256"] for g in (joined, replay, sources, controls)],
    }, trials
