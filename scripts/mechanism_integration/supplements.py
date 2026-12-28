"""Join optional diagnostics to a locked presentation by training and evidence pins."""

from __future__ import annotations

from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import units


def scalings(root: Path, pin: str, data: dict) -> dict:
    target = root / "unit_audit"
    registry = ids.read(target / "manifest.json", pin)
    if (
        registry["orders"] != data["source"]["orders"]
        or registry["method"] != units.source()
    ):
        raise ValueError("Different unit panel")
    results = {}
    count = 0
    for name, case in data["systems"].items():
        results[name] = {}
        k = case["packet"]
        for m, card in case["cards"].items():
            tag = registry["mapping"][f"{m}/{k}"]
            result = ids.read(target / "cases" / m / k / "units.json", tag)
            if (
                result["sensors"] != card["measurement"]
                or result["selection"] != card["training"]
                or result["method"] != registry["method"]
                or result["absolute_error"]
            ):
                raise ValueError("Unpaired measurements or an arbitrary tolerance")
            model = result["mapping"]["revision"]["forecast"]
            entry = result["models"][model]
            training = ids.read(
                root / "training/cases" / m / k / "result.json", card["training"]
            )
            branch = training["strategies"]["revision"]
            selected = branch["selected"][branch["forecast"]]
            if (
                model != ids.content_hash(selected)
                or ids.content_hash(selected["fit"])
                != card["strategies"]["revision"]["digest"]
                or entry["status"] != "ready"
                or entry["sensors"].keys() != case["sensors"].keys()
            ):
                raise ValueError("Changed sensor or role")
            for sensor, claim in entry["sensors"].items():
                assignment = case["sensors"][sensor]["methods"][m]
                if (
                    claim["coordinates"].keys() != set(assignment["eligible"])
                    or bool(claim["roles"]) != assignment["linked"]
                ):
                    raise ValueError("Inconsistent participant")
            results[name][m] = entry["sensors"]
            count += 1
    if count != len(registry["mapping"]):
        raise ValueError("Unexpected enrollment")
    return results


def allocations(root: Path, pin: str, data: dict) -> dict:
    panel = ids.read(root / "allocation/results.json", pin)
    if panel["primary"] != data["source"]["parity"]:
        raise ValueError("Different allocation panel")
    if not data["systems"] or any(
        panel["assessment"].keys() != case["cards"].keys()
        for case in data["systems"].values()
    ):
        raise ValueError("Different construction conditions")
    for mode, item in panel["assessment"].items():
        if item["paired"].keys() != data["systems"].keys():
            raise ValueError("Different case roster")
        for key, case in data["systems"].items():
            for stage, action in (
                ("initial", "stop"),
                ("revision", "spend" if item["training"][key]["trigger"] else "stop"),
            ):
                model = case["cards"][mode]["strategies"][stage]
                target = item["paired"][key][action]
                expected = {
                    e["name"]: e["models"][f"{mode}/{stage}"]["nmse"]
                    for e in case["validation"]
                }
                if target["fit"] != model["digest"] or target["events"] != expected:
                    raise ValueError("Selected forecasts do not match the allocation")
    return panel["assessment"]


def specificity(root: Path, pin: str, data: dict) -> dict:
    """Match the assessment-driven search exactly, including every held curve score."""
    panel = ids.read(root / "specificity/results.json", pin)
    if (
        panel["primary"] != data["source"]["parity"]
        or panel["cases"].keys() != panel["summary"].keys()
    ):
        raise ValueError("Different expansion panel")
    for mode, cases in panel["cases"].items():
        if cases.keys() != data["systems"].keys():
            raise ValueError("Different system list")
        for name, row in cases.items():
            case = data["systems"][name]
            if case["cards"].keys() != panel["cases"].keys():
                raise ValueError("Different methods")
            actual = row["models"]["specific"]
            model = case["cards"][mode]["strategies"]["revision"]
            scores = {
                q["name"]: q["models"][f"{mode}/revision"]["nmse"]
                for q in case["validation"]
            }
            if (
                actual["events"] != scores
                or model["digest"] != actual["fit"]
                or model["additional_starts"] != actual["starts"]
            ):
                raise ValueError("Different expansion reference")
    return {"cases": panel["cases"], "summary": panel["summary"]}


def specificity_rows(panel: dict) -> list[dict]:
    """Keep common opportunities, actual work and forecast quality separate."""
    rows = []
    for mode, cases in panel["cases"].items():
        for name, case in cases.items():
            costs = case["comparison"]
            for arm, model in case["models"].items():
                work = costs["menus"][arm] if costs else {}
                time = case.get("workload", {}).get(arm, {})
                choice = model["new"] or {}
                ranks = choice.get("rank", {})
                rows.append(
                    {
                        "method": mode,
                        "system": name,
                        "revision": arm,
                        "starts": model["starts"],
                        "calls": work.get("calls", 0),
                        "failed": work.get("failed", 0),
                        "window_calls": time.get("window_calls", 0),
                        "whole_calls": time.get("whole_calls", 0),
                        "starts_with_supplied_initial": time.get(
                            "starts_with_supplied_initial", 0
                        ),
                        "recipes_available_in_other_menu": time.get(
                            "recipes_available_in_other_menu", 0
                        ),
                        "starts_with_favorable_screen": time.get(
                            "starts_with_favorable_screen", 0
                        ),
                        "structure_options": work.get("options", 0),
                        "selected_structures_in_common": costs["shared_keys"]
                        if costs
                        else None,
                        "identical_solver_requests": costs["shared_recipes"]
                        if costs
                        else None,
                        "specific_options_missing_from_broad": costs[
                            "specific_options_outside"
                        ]
                        if costs
                        else None,
                        "winning_edit": choice.get("family"),
                        "winning_structure_rank_specific": ranks.get("specific"),
                        "winning_structure_rank_broad": ranks.get("broad"),
                        "winning_start_available_in_both": all(
                            choice["same_start_available"].values()
                        )
                        if choice
                        else None,
                        "new_executable_passes": model["n_new_passed"],
                        "passing_alternative_training_nmse": (
                            model.get("alternative") or {}
                        ).get("training_loss"),
                        "passing_alternative": (model.get("alternative") or {}).get(
                            "key"
                        ),
                        "training_nmse": model["training_loss"],
                        "validation_nmse": model["validation"],
                        "status": model["grade"],
                        "endorsed": model["endorsed"],
                        "fit": model["fit"],
                    }
                )
    return rows


def unit_rows(records: dict) -> list[dict]:
    """One line per linked coordinate and numerical assumption."""
    rows = []
    for system, modes in records.items():
        for mode, sensors in modes.items():
            for name, role in sensors.items():
                for key, item in role["coordinates"].items():
                    for kind in ("fixed", "relaxed"):
                        limit = item[kind]
                        if limit is None:
                            continue
                        gain = limit["gain_at_floor"] or {}
                        rows.append(
                            {
                                "system": system,
                                "method": mode,
                                "sensor": name,
                                "participant": key,
                                "coordinates": kind,
                                "worst_error_floor": limit["error"]["value"],
                                "exact_error_floor": limit["error"]["exact"],
                                "fraction_of_range": (
                                    limit["fraction_of_range"] or {}
                                ).get("value"),
                                "attained": limit["attained"],
                                "gain_lower": gain.get("lower"),
                                "open_lower": gain.get("open_lower"),
                                "gain_upper": gain.get("upper"),
                                "at_samples": " | ".join(
                                    f"{p['event']}[{p['sample']}]"
                                    for p in limit["witness"]
                                    if "event" in p
                                ),
                            }
                        )
    return rows


def allocation_rows(records: dict) -> dict:
    """Report decisions and potential outcomes separately from primary results."""
    summaries = []
    schedules = []
    for mode, item in records.items():
        for name, summary in item["policies"].items():
            p = summary["weights"]
            summaries.append(
                {
                    "method": mode,
                    "policy": name,
                    "starts": sum(
                        w * item["paired"][k]["spend"]["starts"] for k, w in p.items()
                    ),
                    "numerical_calls": sum(
                        w * item["second_calls"][k] for k, w in p.items()
                    ),
                    "mean_validation_nmse": summary["mean"],
                    "executable_checks": summary["passed"],
                    "full_support": summary["endorsed"],
                    **{f"probability_{k}": w for k, w in p.items()},
                }
            )
        for row in (item["comparisons"] or {}).get("schedules", []):
            cases = row["extended"]
            chosen = [
                v["spend" if s in cases else "stop"] for s, v in item["paired"].items()
            ]
            schedules.append(
                {
                    "method": mode,
                    "extended": " | ".join(cases),
                    "starts": sum(z["starts"] for z in chosen),
                    "numerical_calls": sum(item["second_calls"][k] for k in cases),
                    "mean_validation_nmse": row["mean"],
                    "executable_checks": sum(z["passed"] for z in chosen),
                    "full_support": sum(z["endorsed"] for z in chosen),
                }
            )
    return {"allocation.csv": summaries, "schedules.csv": schedules}
