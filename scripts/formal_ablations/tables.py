"""Flat numerical exports. Keep presentation, panel, event and target identities."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from itertools import product
from statistics import fmean

from scripts.formal_tasks.report import _json

from . import paired


def _flat(counts: dict, prefix: str = "") -> dict:
    return {prefix + k: n for k, n in counts.items()}


def _groups(groups: dict) -> dict:
    return {
        f"{key}_{kind}": n
        for key, pair in groups.items()
        for kind, n in zip(("passed", "total"), pair, strict=True)
    }


def _changes(row: dict) -> dict:
    return {
        f"{group}_{key}": n
        for group, record in row["changes"].items()
        for key, n in record.items()
    }


def scores(data: dict, *, variants: bool = False) -> Iterator[dict]:
    s = data["analysis"]
    for split, arm in product(("train", "val"), data["order"]):
        series = s[split]["arms"][arm]
        row = {"split": split, "policy": arm}
        if not variants:
            info = series["overall"]
            yield {
                **row,
                "presentations": info["variants"],
                "panels": info["panels"],
                "nmse": info["mean"],
                "equal_panel_nmse": info["panel_mean"],
                **_flat(info["event_summary"], "event_"),
                **_groups(series["matches"]),
                **s["effort"][arm],
            }
            continue
        for name, task in series["tasks"].items():
            pick = s["models"][arm][name]
            yield {
                **row,
                "presentation": name,
                "panel": task["panel"],
                "solver_choice": pick["choice"],
                "equations_id": pick["token"],
                "mathematical_id": pick["formula"],
                "paths": task["paths"],
                "scientific_conclusion": task["specification"],
                **task["summary"],
                **_groups(task["matches"]),
                **s["work"][arm][name],
            }


def changes(data: dict, *, variants: bool = False) -> Iterator[dict]:
    s = data["analysis"]
    for split, key in product(("train", "val"), data["contrasts"]):
        pair = s[split]["pairs"][key]
        labels = {
            "split": split,
            "reference": pair["left"],
            "alternative": pair["right"],
        }
        if variants:
            for name, row in pair["tasks"].items():
                yield {
                    **labels,
                    "presentation": name,
                    **{
                        k: v
                        for k, v in row.items()
                        if k not in ("changes", "event_counts")
                    },
                    **_flat(row["event_counts"], "event_"),
                    **_changes(row),
                }
            continue
        for subset, row in pair["subsets"].items():
            if not row["variants"]:
                continue
            interval = row["panel_range_without_one"] or [None, None]
            yield {
                **labels,
                "subset": subset,
                **{
                    k: v
                    for k, v in row.items()
                    if k not in ("changes", "panel_range_without_one")
                    and not isinstance(v, dict)
                },
                **_flat(row["material"], "material_"),
                **_flat(row["raw"], "strict_"),
                **_flat(row["event_counts"], "event_"),
                **_flat(row["panel_material"], "panel_"),
                "omit_panel_min": interval[0],
                "omit_panel_max": interval[1],
                **_changes(row),
            }


def detail(data: dict, kind: str) -> Iterator[dict]:
    """Iterate over all physical output histories, including unchanged models."""
    if kind not in {"targets", "criteria", "contrasts"}:
        raise ValueError("Unrecognized detail")
    s = data["analysis"]
    for split, arm in product(("train", "val"), data["order"]):
        for name, case in data["cases"].items():
            task = s[split]["arms"][arm]["tasks"][name]
            labels = {"split": split, "policy": arm, "presentation": name}
            if kind == "contrasts":
                for c in case[split]["contrasts"][arm]:
                    aux = c["changed_auxiliaries"]
                    yield {
                        **labels,
                        **c,
                        "changed_auxiliaries": _json(aux),
                        "isolated": not aux,
                        "unit": case["units"][c["target"]],
                    }
                continue
            for item, event in zip(case[split]["events"], task["events"], strict=True):
                for y in case["targets"]:
                    key = labels | {
                        "event": event["id"],
                        "target": y,
                        "unit": case["units"][y],
                    }
                    if kind == "targets":
                        pred = data["series"][item["forecasts"][arm][y]]
                        measured = data["series"][item["observed"][y]]
                        yield {
                            **key,
                            "training_sd": task["scales"][y],
                            "scored_samples": len(pred) - 1,
                            "event_nmse": event["nmse"],
                            "target_nmse": event["loss"][y],
                            "target_rmse": event["rmse"][y],
                            "start_error": pred[0] - measured[0],
                        }
                        continue
                    row = item["criteria"][arm][y]
                    for group, value in row["groups"].items():
                        for test in value["checks"]:
                            c = row["checks"][test]
                            yield {
                                **key,
                                "feature": group,
                                "criterion": test,
                                "feature_passed": not value["missed"],
                                "criterion_passed": c["ok"],
                                "observed": c["observed"],
                                "predicted": c["predicted"],
                                "absolute_tolerance": c.get("tolerance"),
                                "min_ratio": None if "tolerance" in c else 0.5,
                                "max_ratio": None if "tolerance" in c else 2.0,
                                "sample_times": _json(c.get("interval")),
                            }


def samples(data: dict) -> Iterator[dict]:
    """One observation per row, with all twelve predictions in columns."""
    arrays = data["series"]
    for name, case in data["cases"].items():
        for split in ("train", "val"):
            for e in case[split]["events"]:
                for y in case["targets"]:
                    row = {
                        "split": split,
                        "presentation": name,
                        "event": e["id"],
                        "target": y,
                        "unit": case["units"][y],
                    }
                    cols = {"time": e["time"], "observed": e["observed"][y]}
                    cols.update({k: e["forecasts"][k][y] for k in data["order"]})
                    for i, values in enumerate(
                        zip(*(arrays[v] for v in cols.values()), strict=True)
                    ):
                        yield {
                            **row,
                            "scored": i > 0,
                            **dict(zip(cols, values, strict=True)),
                        }


def decisions(data: dict) -> Iterator[dict]:
    """One row per expansion decision, even when generation ended early."""
    s = data["analysis"]
    for label, q in s["expansions"]["sites"].items():
        name = q["name"]
        prefix = "first_" if q["round"] == 1 else "last_"
        comparison = s["val"]["pairs"]["frozen__" + prefix + "20b"]["tasks"][name]
        blend = s["val"]["pairs"]["frozen__" + prefix + "combined"]["tasks"][name]
        retained = [
            x["term"]["operation"]
            for x in q["choices"]["20b"]["fits"].values()
            if x["retained"] and x["term"]["source"] == "20b"
        ]
        yield {
            "site": label,
            "presentation": name,
            "round": q["round"],
            "request_id": q["physical"],
            "triggered": q["requested"],
            "status": q["status"],
            "finish": q["reason"],
            "retained_20b_only": _json(retained),
            "frozen_val": comparison["left"],
            "only_val": comparison["right"],
            "only_change": comparison["material"],
            "combined_val": blend["right"],
            "combined_change": blend["material"],
        }


def proposals(data: dict) -> Iterator[dict]:
    for site, row in data["analysis"]["expansions"]["sites"].items():
        labels = {
            "site": site,
            "round": row["round"],
            "presentation": row["name"],
            "triggered": row["requested"],
            "request_id": row["physical"],
            "status": row["status"],
            "finish": row["reason"],
            "available": row["active"],
            "new": row["novel"],
            "screened_proposals": _json(row["diagnostics"]),
        }
        for source, choice in row["choices"].items():
            attempts = sorted(choice["fits"].values(), key=lambda x: x["tag"])
            for i, term in enumerate(choice["terms"]):
                fit = attempts[i] if attempts else None
                if fit and term != fit["term"]:
                    raise ValueError("Unmatched proposal ordering")
                yield {
                    **labels,
                    "source": source,
                    "slot": i + 1,
                    "operation": term["operation"] if term else None,
                    "term": _json(term),
                    "calls": fit["calls"] if fit else None,
                    "admitted": bool(fit["admitted"]) if fit else None,
                    "retained": fit["retained"] if fit else None,
                }


def screens(data: dict) -> Iterator[dict]:
    for name, task in data["analysis"]["construction"]["tasks"].items():
        why = task.get("reasons", {})
        yield {
            "presentation": name,
            **{
                k: task.get(k)
                for k in (
                    "engine",
                    "parent_solver",
                    "applicable",
                    "reason",
                    "accepted",
                    "ties",
                    "best",
                    "shortlist",
                    "repairs_offered",
                    "repairs_shortlisted",
                )
            },
            **{
                key: why.get(key, 0) if task["applicable"] else None
                for key in ("public", "training", "both", "error_bound", "eligible")
            },
            **{
                f"{stage}_{k}": task.get(stage, {}).get(k)
                for stage in ("early", "late")
                for k in ("fits", "calls", "cpu", "fit_cpu", "screen_cpu")
            },
            "declined_after_fit": _json(task.get("declined_after_fit")),
            "exact_matches_in_parent": _json(task.get("exact_matches_in_parent")),
        }


def panels(data: dict) -> Iterator[dict]:
    """Work out sensitivity to removing each training panel without refitting."""
    for part, key in product(("train", "val"), data["contrasts"]):
        pair = data["analysis"][part]["pairs"][key]
        by_id = defaultdict(list)
        for name, row in pair["tasks"].items():
            by_id[row["panel"]].append(name)
        changes = {
            pid: fmean(pair["tasks"][name]["delta"] for name in group)
            for pid, group in by_id.items()
        }
        for pid, group in by_id.items():
            rest = [v for k, v in changes.items() if k != pid]
            yield {
                "split": part,
                "reference": pair["left"],
                "alternative": pair["right"],
                "panel": pid,
                "members": _json(sorted(group)),
                "left": fmean(pair["tasks"][n]["left"] for n in group),
                "right": fmean(pair["tasks"][n]["right"] for n in group),
                "delta": changes[pid],
                "panel_weighted_contribution": changes[pid] / len(changes),
                "presentation_weighted_contribution": (
                    changes[pid] * len(group) / len(pair["tasks"])
                ),
                "panel_mean_delta_without_this_panel": fmean(rest) if rest else None,
            }


def turning_points(data: dict) -> Iterator[dict]:
    """Distinguish predicting two peaks from retaining the observed ordering."""
    for split, arm in product(("train", "val"), data["order"]):
        for key, case in data["cases"].items():
            cases = case[split]
            events = {e["id"]: e for e in cases["events"]}
            for x in cases["landmarks"][arm]:
                event = events[x["trajectory_id"]]
                target = x["target"]
                pattern, fit = x["observed_pair"], x["predicted_pair"]
                a, b, c = pattern["indices"]
                y = data["series"][event["observed"][target]]
                pred = data["series"][event["forecasts"][arm][target]]
                if bool(fit and pred[a] > pred[b] < pred[c]) != x["reversal_retained"]:
                    raise ValueError("Inconsistent turning-point check")
                yield {
                    "split": split,
                    "policy": arm,
                    "presentation": key,
                    "event": event["id"],
                    "target": target,
                    "unit": case["units"][target],
                    "measurement_times": _json(pattern["times"]),
                    "measured": _json([y[a], y[b], y[c]]),
                    "predicted_at_measurements": _json([pred[a], pred[b], pred[c]]),
                    "predicted_own_times": _json(fit["times"]) if fit else None,
                    "has_double_peak": bool(fit),
                    "ordering_retained": x["reversal_retained"],
                }


def tables(data: dict) -> dict[str, Iterator[dict]]:
    if set(data["order"]) != set(paired.ARMS):
        raise ValueError("Incomplete report")
    return {
        "summary": scores(data),
        "presentations": scores(data, variants=True),
        "paired": changes(data),
        "by_presentation": changes(data, variants=True),
        "by_panel": panels(data),
        "turning_points": turning_points(data),
        "prefit": screens(data),
        "decisions": decisions(data),
        "operations": proposals(data),
        **{k: detail(data, k) for k in ("targets", "criteria", "contrasts")},
        "trajectories": samples(data),
    }
