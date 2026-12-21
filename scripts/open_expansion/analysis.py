"""Block-paired estimates for a blind analytic proposal experiment."""

from __future__ import annotations

import itertools
from collections import Counter
from statistics import mean

import numpy as np

from scripts.equal_expansion.analysis import counts

from . import assess, formula, simulator

SEED = 6219138
N_BOOT = 10_000
GROUPS = (*simulator.GROUPS, "overall")
COMPARISONS = (
    ("20b", "deterministic"),
    ("combined", "deterministic"),
    ("combined", "20b"),
    ("20b", "time"),
    ("combined", "time"),
    ("20b", "20b_old"),
    ("combined", "combined_old"),
    ("20b", "registry"),
    ("combined", "registry"),
    ("registry", "time"),
    ("deterministic", "common"),
    ("combined", "full"),
    ("time", "deterministic"),
)


def table(records: dict) -> list[dict]:
    """One record per law, draw and method. The oracle control is separate."""
    items = []
    for key, row in sorted(records.items()):
        law = row["score"]["law"]
        for k, decision in row["decisions"].items():
            choices = decision["choices"]
            models = choices["models"] | {"registry": decision["registry"]["winner"]}
            data = row["score"]["draws"][k]
            for method, score in data["scores"].items():
                model = models[method]
                terms = model["terms"]
                extra = [t for t in terms if t["source"] == "20b"]
                stats = {j: v for j, v in score.items() if j != "events"}
                items.append(
                    {
                        "case": key,
                        "block": law["block"],
                        "group": law["group"],
                        "draw": int(k),
                        "seed": decision["call"]["seed"],
                        "method": method,
                        "selected_20b": len(extra),
                        "new_operation": sum(not t["old_operations"] for t in extra),
                        "time_blocks": choices["blocks"],
                        "registry_blocks": decision["registry"]["count"],
                        **stats,
                    }
                )
    return items


def _operators(text: str) -> set[str]:
    shape = formula.compile_form(text)
    names = shape.tree.names()
    labels = names.intersection(formula.UNARY.keys() | formula.BINARY.keys())
    if "pow" in labels and not shape.old_operations():
        labels.add("pow_with_extended_expression")
    return labels


def calls(records: dict) -> tuple[list[dict], list[dict]]:
    raw = []
    options = []
    for key, row in sorted(records.items()):
        law = row["score"]["law"]
        for k, dec in row["decisions"].items():
            call = dec["call"]
            base = {
                "case": key,
                "group": law["group"],
                "block": law["block"],
                "draw": int(k),
                "seed": call["seed"],
            }
            choices = dec["choices"]
            raw.append(
                {
                    **base,
                    "seconds": call["seconds"],
                    "status": call["status"],
                    "tokens": call.get("usage", {}).get("total_tokens"),
                    "allowance": choices["allowance"],
                    "d_cpu": row["blocks"][0]["cpu"],
                    "llm_cpu": dec["20b"]["cpu"],
                    "combined_cpu": dec["combined"]["cpu"],
                    "time_cpu": choices["cpu_used"],
                    "time_blocks": choices["blocks"],
                    "registry_cpu": dec["registry"]["seconds"],
                    "registry_blocks": dec["registry"]["count"],
                }
            )
            slots = dec["20b"]["offers"]
            audit = row["score"]["draws"][k]["20b_profiles"]
            for i, text in enumerate(call["forms"]):
                fits = [slots[i], slots[i + 3]]
                if any(r["family"] != text for r in fits):
                    raise ValueError("Changed proposal order")
                try:
                    ops = sorted(_operators(text))
                    extended = not formula.compile_form(text).old_operations()
                except ValueError:
                    ops = []
                    extended = None
                relative = [
                    audit[j]["relative_rate"]
                    for j in (i, i + 3)
                    if "relative_rate" in audit[j]
                ]
                options.append(
                    {
                        **base,
                        "slot": i,
                        "formula": text,
                        "forward": fits[0]["status"],
                        "reverse": fits[1]["status"],
                        "profiled": any(t["status"] == "fitted" for t in fits),
                        "extended": extended,
                        "operations": ops,
                        "best_profile_rate": min(relative) if relative else None,
                    }
                )
    return raw, options


def _groups(items: list[dict], group: str) -> list[dict]:
    return [r for r in items if r["group"] == group or group == "overall"]


def bootstrap(size: int = simulator.N_BLOCKS) -> np.ndarray:
    return np.random.default_rng(SEED).integers(size, size=(N_BOOT, size))


def paired(left: np.ndarray, right: np.ndarray, ids: np.ndarray) -> dict:
    """Pair all schedules and repeats. Resample the whole three-law blocks jointly."""
    if left.shape != right.shape or left.ndim != 2 or ids.shape[1] != len(left):
        raise ValueError("Unpaired estimates")
    if len(left) < 2:
        raise ValueError("Need multiple independent blocks")
    diffs = (left - right).mean(axis=1)
    leave = (diffs.sum() - diffs) / (len(diffs) - 1)
    return {
        "difference": float(np.mean(diffs)),
        "interval": np.percentile(diffs[ids].mean(axis=1), [2.5, 97.5]).tolist(),
        "leave_block_out": [float(leave.min()), float(leave.max())],
        "practical": counts(left.ravel(), right.ravel(), True),
        "numerical": counts(left.ravel(), right.ravel(), False),
    }


def summarize(items: list[dict], ids: np.ndarray) -> dict:
    """No failed method disappears from an aggregate or pairwise comparison."""
    results, paired_results = {}, {}
    for group in GROUPS:
        groups = list(simulator.GROUPS) if group == "overall" else [group]
        cell = _groups(items, group)
        base = sorted({(r["block"], r["group"], r["draw"]) for r in cell})
        expected = list(
            itertools.product(range(ids.shape[1]), sorted(groups), range(3))
        )
        if base != expected:
            raise ValueError("Missing laws, groups or repetitions")
        methods = {}
        columns = {}
        for name in assess.METHODS:
            rows = sorted(
                (r for r in cell if r["method"] == name),
                key=lambda r: (r["block"], r["group"], r["draw"]),
            )
            if [(r["block"], r["group"], r["draw"]) for r in rows] != base:
                raise ValueError("Missing method or duplicate record")
            nfail = sum(r["status"] != "ok" for r in rows)
            fields = [r["relative_rate"] for r in rows]
            methods[name] = {
                "draws": len(rows),
                "failed": nfail,
                "mean": None,
                "median": None,
                "rate_failed": fields.count(None),
                "rate_approx": sum(
                    v is not None and v <= assess.APPROX for v in fields
                ),
                "rate_precise": sum(v is not None and v <= assess.ATOL for v in fields),
                "selected_20b": sum(r["selected_20b"] > 0 for r in rows),
                "selected_new": sum(r["new_operation"] > 0 for r in rows),
                "mean_training": mean(r["train"] for r in rows),
            }
            if nfail:
                continue
            a = np.array([r["nmse"] for r in rows], float).reshape(
                len(ids[0]), len(groups), 3
            )
            if not np.isfinite(a).all() or np.any(a < 0):
                raise ArithmeticError("Check finite nonnegative forecast losses")
            v = a.mean(axis=2)
            columns[name] = v
            methods[name].update(
                mean=float(np.mean(v)),
                median=float(np.median(v)),
                max_law=float(np.max(v)),
                mean_seed_range=float(np.mean(np.ptp(a, axis=2))),
                refined_mean=mean(r["refined_nmse"] for r in rows),
                max_grid_delta=max(r["max_grid_delta"] for r in rows),
            )
        results[group] = methods
        paired_results[group] = {
            first + " vs " + second: paired(columns[first], columns[second], ids)
            for first, second in COMPARISONS
            if first in columns and second in columns
        }
    return {"methods": results, "differences": paired_results}


def _stats(records: list[dict]) -> dict:
    return {
        "calls": len(records),
        "statuses": dict(Counter(x["status"] for x in records)),
        "tokens": sum(r["tokens"] or 0 for r in records),
        "unmetered": sum(r["tokens"] is None for r in records),
        **{
            field: {
                "total": float(np.sum([x[field] for x in records])),
                "mean": float(np.mean([x[field] for x in records])),
                "median": float(np.median([x[field] for x in records])),
            }
            for field in (
                "seconds",
                "allowance",
                "d_cpu",
                "llm_cpu",
                "combined_cpu",
                "time_cpu",
                "time_blocks",
                "registry_cpu",
                "registry_blocks",
            )
        },
    }


def extra(records: dict, requests: list[dict], options: list[dict]) -> dict:
    result = {"requests": _stats(requests), "groups": {}}
    for group in GROUPS:
        rows = [
            r
            for r in records.values()
            if group == "overall" or r["score"]["law"]["group"] == group
        ]
        formulas = _groups(options, group)
        controls = [r["score"]["supplied_score"] for r in rows]
        result["groups"][group] = {
            "proposals": len(formulas),
            "profiled": sum(r["profiled"] for r in formulas),
            "syntax_failures": sum(r["extended"] is None for r in formulas),
            "extended": sum(r["extended"] is True for r in formulas),
            "profiled_extended": sum(
                r["extended"] is True and r["profiled"] for r in formulas
            ),
            "any_approximate": sum(
                r["best_profile_rate"] is not None
                and r["best_profile_rate"] <= assess.APPROX
                for r in formulas
            ),
            "any_precise": sum(
                r["best_profile_rate"] is not None
                and r["best_profile_rate"] <= assess.ATOL
                for r in formulas
            ),
            "operators": dict(Counter(x for r in formulas for x in r["operations"])),
            "control_mean": mean(r["nmse"] for r in controls)
            if all(r["status"] == "ok" for r in controls)
            else None,
            "control_approximate": sum(
                r["relative_rate"] is not None and r["relative_rate"] <= assess.APPROX
                for r in controls
            ),
            "control_precise": sum(
                r["relative_rate"] is not None and r["relative_rate"] <= assess.ATOL
                for r in controls
            ),
            "true_max_delta": max(r["score"]["simulator_max_delta"] for r in rows),
        }
    return result
