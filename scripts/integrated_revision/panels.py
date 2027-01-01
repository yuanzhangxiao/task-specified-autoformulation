"""Evidence rows for a post-issuance audit. No proposal, selection or fitting."""

from __future__ import annotations

from collections import defaultdict
from math import isfinite

from . import comparison as cmp


def columns(arm: dict) -> dict:
    """Do not turn lack of an accepted model into a pass over an empty sample."""
    loss = arm["loss"]
    eligible = loss is not None
    if eligible and (loss < 0 or not isfinite(loss)):
        raise ValueError("Invalid training loss")
    if eligible != (arm["identity"] is not None) or (not eligible and arm["support"]):
        raise ValueError("Support or identity without a model")
    base = arm["declared"] or {}
    probe = arm["conditional"]
    contrast = arm["contrast"] or {}
    pairs = contrast.get("pairs", [])
    return {
        "selected": arm["primary"],
        "identity": arm["identity"],
        "training_nmse": loss,
        "has_model": eligible,
        "supported": arm["support"],
        "coordinates": arm["variables"],
        "mesh_factor": arm["factor"],
        "choice": arm["chosen"],
        "origin": arm["origin"],
        "flag": arm["scope"]["decision"],
        "missing": base.get("missing_pairs"),
        "inactive_only": arm["dormant"],
        "plain_floor": base.get("floor"),
        "conditional_floor": probe.get("floor"),
        "forced_pairs": len(probe["pairs"]) if probe["status"] == "checked" else None,
        "silent_pairs": len(arm["silent"]) if eligible else None,
        "contrast_energy_recovered": arm["all_energy"],
        "focal_pairs": len(pairs) if pairs else None,
        "distinct_designs": contrast.get("design_pairs"),
        "visible": contrast.get("visible"),
        "right_sign": sum(q["same_direction"] for q in pairs) if pairs else None,
        "focal_energy_recovered": contrast.get("energy_recovered"),
        "focal_mse": contrast.get("mean_sq_error"),
        **{"compact_" + k: x for k, x in arm["work"].items()},
    }


def differences(left: dict, right: dict) -> dict:
    """Describe each event, retaining even vanishing raw losses and lost service."""
    a, b = left["nmse"], right["nmse"]
    delta = a - b
    t = cmp.counts([a], [b])
    return {
        "left": a,
        "right": b,
        "delta": delta,
        "change": "win" if t["win"] else "loss" if t["loss"] else "tie",
        "strict_increase": a > b,
        "strict_decrease": a < b,
        "material": bool(t["material_win"] or t["material_loss"]),
        "same_curve": left["curve"] == right["curve"],
        "same_service": left["served"] == right["served"],
        "lost_support": right["supported"] and not left["supported"],
        "gained_support": left["supported"] and not right["supported"],
        "left_route": left["route"],
        "right_route": right["route"],
    }


def record(ledger, name, family, block, scored, historical=None):
    """Group only by a preexisting training flag. No system or event lookup rule."""
    key, rep = name.split("/")
    reference = block["arms"]["reference"]
    if historical:
        if historical["last"] != reference["primary"] or not historical["unchanged"]:
            raise ValueError("Passive historical condition changed")
        stage = historical["stages"]
        flag = stage["reference"]["declared"]["missing_pairs"] > 0
        if flag != bool(reference["scope"]["missing"]):
            raise ValueError("Historical group drift")
        group = "unresolved" if flag else "others"
        library = stage["library"]["declared"]["missing_pairs"] > 0
    else:
        group, library = "fresh", None
    base = {
        "job": name,
        "system": key,
        "family": family,
        "repeat": rep,
        "group": group,
        "prior_library_failure": library,
    }
    arms = block["arms"]
    for label, fitted in sorted(arms.items()):
        position = base | {"method": label}
        forecast = scored[label + "." + rep]
        events = forecast["events"]
        if set(events) != set(cmp.SLOTS) or any(
            v["selected"] != fitted["primary"] for v in events.values()
        ):
            raise ValueError("Cross-panel or incomplete forecast")
        ledger["fits"].append(
            position
            | columns(fitted)
            | {
                "forecast_nmse": forecast["nmse"],
                "forecast_effect_a": forecast["effects"]["A"]["nmse"],
                "forecast_effect_b": forecast["effects"]["B"]["nmse"],
                "fallbacks": sum(v["fallback"] for v in events.values()),
                "persistence": sum(
                    v["route"] == "persistence" for v in events.values()
                ),
            }
        )
        for pair in (fitted["contrast"] or {}).get("pairs", []):
            ledger["training_contrasts"].append(position | pair)
        for j, v in sorted(events.items()):
            ledger["events"].append(position | {"slot": j} | v)
            for k, x in sorted(v["targets"].items()):
                ledger["target_errors"].append(
                    position | {"slot": j, "target": k, "nmse": x}
                )
        for item in fitted["slots"]:
            method = item["method"] or {}
            work = item["work"]
            ledger["attempts"].append(
                position
                | {
                    "slot": item["slot"],
                    "original": item["original"],
                    "seed": item["seed"],
                    "stamp": item["stamp"],
                    "link": item["link"],
                    "calls": work["calls"],
                    "audits": work["audits"],
                    "termination": work.get("termination"),
                    "paired": method.get("paired"),
                    "held": method.get("held"),
                    "at_bounds": method.get("at_bounds"),
                    "convergence": method.get("convergence"),
                    "progress": item["progress"],
                    "admitted_as_original": item["admitted"],
                    "original_reasons": item["reasons"],
                    "checks": item["checks"],
                }
            )
    for label, x in sorted(block["early"].items()):
        steps = x["steps"]
        a = steps["initial"]
        fields = {
            stage + "_" + k: row[k]
            for stage, row in steps.items()
            for k in ("starts", "calls")
        }
        ledger["early_work"].append(
            base
            | {
                "method": label,
                "initial_distinct": a["distinct"],
                "initial_cached": a["cached"],
                "initial_eligible": a["eligible"],
                "starts": x["starts"],
                "calls": x["calls"],
                "stages": x["flags"],
                "losses": x["losses"],
                "regressions": x["regressions"],
                "invitation": x["invitation"],
                "route": x["route"],
                "group_id": x["group"],
                **fields,
            }
        )
    for left, right in cmp.CONTRASTS:
        tag = base | {"contrast": left + "-" + right}
        a, b = (scored[z + "." + rep] for z in (left, right))
        f, g = arms[left], arms[right]
        ledger["paired_fits"].append(
            tag
            | {
                "left": a["nmse"],
                "right": b["nmse"],
                "delta": a["nmse"] - b["nmse"],
                "same_primary": f["primary"] == g["primary"],
                "same_parameters": f["identity"] == g["identity"],
                "lost_fit": f["loss"] is None and g["loss"] is not None,
                "lost_support": g["support"] and not f["support"],
                "gained_support": f["support"] and not g["support"],
                "left_training": f["loss"],
                "right_training": g["loss"],
            }
        )
        for slot in cmp.SLOTS:
            row = (
                tag | {"slot": slot} | differences(a["events"][slot], b["events"][slot])
            )
            ledger["paired_events"].append(row)
            if row["strict_increase"]:
                ledger["increases"].append(row)


def group_summaries(rows: list[dict], events: list[dict]) -> dict:
    """Disclose every raw loss, no matter how small, alongside the paired means."""
    bins = defaultdict(list)
    by_event = defaultdict(list)
    for table, buckets in ((rows, bins), (events, by_event)):
        for r in table:
            for member in ("all", r["group"]):
                buckets[member, r["contrast"]].append(r)
            if r["prior_library_failure"]:
                buckets["library", r["contrast"]].append(r)

    def count(q):
        return cmp.counts([v["left"] for v in q], [v["right"] for v in q])

    result = {}
    for (name, label), q in sorted(bins.items()):
        group = by_event[name, label]
        if len(group) != len(cmp.SLOTS) * len(q):
            raise ValueError("Unpaired events")
        result.setdefault(name, {})[label] = {
            "systems": len({v["system"] for v in q}),
            "fits": count(q),
            "events": count(group),
            "same_primary": sum(v["same_primary"] for v in q),
            "same_parameters": sum(v["same_parameters"] for v in q),
            "same_curve": sum(v["same_curve"] for v in group),
            "loss_of_fit": sum(v["lost_fit"] for v in q),
            "loss_of_support": sum(v["lost_support"] for v in q),
            "gain_of_support": sum(v["gained_support"] for v in q),
        }
    return result
