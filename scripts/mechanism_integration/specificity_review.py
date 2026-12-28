"""After scoring, match every reference curve and describe the blind control."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import graph
from scripts.flow_verifier import language
from scripts.formal_evaluation import identity as ids
from scripts.independent_verifier import training
from scripts.process_evidence import coordinates, proposals
from scripts.verification_feedback import priority, revise, screen, solver

from . import (
    allocation_review,
    pools,
    prepare,
    records,
    specificity,
    specificity_forecast,
)

ARMS = ("specific", "broad")


def paired(original: dict, curves: dict, mode: str, triggered: bool) -> dict:
    """Require identical observations, schedules and all overlapping forecasts."""
    if not curves or original.keys() != curves.keys():
        raise ValueError("Unpaired schedules")
    rows = {}
    for k, item in curves.items():
        reference = original[k]
        event = item["event"]
        pair = {arm: item["models"][mode + "/" + arm] for arm in ARMS}
        if (
            event in rows
            or any(item[x] != reference[x] for x in ("event", "schedule", "observed"))
            or pair["specific"] != reference["models"][mode + "/revision"]
            or (not triggered and pair["broad"] != pair["specific"])
        ):
            raise ValueError("Different evidence or reference forecast")
        rows[event] = pair
    return rows


def nomination(t, obs, claims, option: dict) -> bool:
    """Retrospective structural preference only. This is not a fitted verdict."""
    if "model" in option:
        model = graph.restore(t.brief, option["model"])
        return all(screen.possible(model, q, obs) for q in claims)
    link = coordinates.Link.restore(t.brief, option["readout"])
    return all(
        q == language.Claim("opposing_recovery", link.source, link.target, "internal")
        for q in claims
    )


def same_start(item: dict, menu: dict) -> bool:
    """Check the equations, start index and explicit vector."""
    rival = menu["options"].get(item["key"])
    if rival is None:
        return False
    j = item["start"]
    recipe = rival | {"start": j, "initial": rival["seeds"][j]}
    return solver.recipe(recipe) == solver.recipe(item)


def workload(t, menus: dict, fits: dict) -> dict:
    """Compare the start recipes and the structural screen after both locks."""
    obs = proposals.observe(t.brief, t.data, t.rows)
    claims = [
        language.Claim.read(row, t.brief.u, t.brief.y)
        for row in menus["specific"]["claims"]
    ]
    work = {}
    for arm, rows in fits.items():
        offers = [row["option"] for row in rows.values()]
        favored = []
        shared = []
        for item in offers:
            key = item["key"]
            screened = nomination(t, obs, claims, item)
            favored.append(screened)
            if (
                arm == "specific"
                and key in menus[arm]["options"]
                and screened != (not menus[arm]["options"][key]["miss"])
            ):
                raise ValueError("Screen differs from original priority")
            shared.append(
                same_start(item, menus["broad" if arm == "specific" else "specific"])
            )
        counts = [r["diagnostic"]["work"] for r in rows.values()]
        window = sum(x.get("window", {}).get("calls", 0) for x in counts)
        whole = sum(x["whole"]["calls"] for x in counts)
        if window + whole != sum(r["diagnostic"]["calls"] for r in rows.values()):
            raise ValueError("Missing optimizer calls")
        work[arm] = {
            "starts_with_supplied_initial": sum(
                o["initial"] is not None for o in offers
            ),
            "recipes_available_in_other_menu": sum(shared),
            "starts_with_favorable_screen": sum(favored),
            "window_calls": window,
            "whole_calls": whole,
        }
    return work


def trace(root: Path, entry: dict, choices: dict) -> tuple[dict, dict]:
    """Rank each selected new equation in both fixed queues after scoring."""
    if not entry["triggered"]:
        return {}, {}
    params = (entry["mode"], entry["packet"])
    new = pools.location(root / "specificity", *params)
    output = ids.read(new / "fits.json", entry["last"])
    offers = ids.read(new / "offers.json", output["offers"])
    if offers["basis"] != entry["basis"] or offers["plan"] != entry["plan"]:
        raise ValueError("Unpaired broad fit")
    src = pools.location(root / "training", *params) / "revision"
    original, reference = specificity.baseline(
        src, choices["specific"]["last"], entry["basis"]
    )
    menus = {"broad": offers["catalog"], "specific": original}
    records_by_arm = {"broad": output["rows"], "specific": reference}
    rankings = {}
    for a, menu in menus.items():
        ordered = priority.choose(menu, set(), len(menu["options"]))
        rankings[a] = {r["key"]: j for j, r in enumerate(ordered, 1)}
        for v in records_by_arm[a].values():
            x = v["option"]
            if (
                x["key"] != menu["basis"]
                and rankings[a][x["key"]] > len(records_by_arm[a]) // 2
            ):
                raise ValueError("Stored fit outside the fixed search budget")
    answer = {}
    for arm, rows in records_by_arm.items():
        chosen = choices[arm]["forecast"]
        if chosen in rows:
            option = rows[chosen]["option"]
            answer[arm] = {
                "family": option["family"],
                "key": option["key"],
                "same_start_available": {
                    k: same_start(option, menu) for k, menu in menus.items()
                },
                "rank": {a: order.get(option["key"]) for a, order in rankings.items()},
            }
    t = training.receive(root / "entry/inputs" / entry["packet"])
    return answer, workload(t, menus, records_by_arm)


def attribution(
    choices: dict, pairs: dict, overlap: dict | None, winners: dict
) -> dict:
    """Recover the actual model and work that generated each score."""
    outputs = {}
    for arm in ARMS:
        d = choices[arm]
        f = d["selected"][d["forecast"]]
        info = allocation_review.potential(d, pairs, arm)
        alt = d["supported_alternative"]
        alternate = None
        if alt and alt != d["forecast"]:
            a = d["selected"][alt]["assessment"]
            if a["grade"] != "supported":
                raise ValueError(
                    "An alternative must fulfill all executable obligations"
                )
            alternate = {"key": alt, "training_loss": a["loss"]}
        outputs[arm] = info | {
            "alternative": alternate,
            "new": winners.get(arm),
            "grade": f["assessment"]["grade"],
            "forecast": d["forecast"],
            "n_new_passed": d["admitted_support"],
            "validation": fmean(info["events"].values()),
        }
    if outputs["broad"]["starts"] != outputs["specific"]["starts"] or bool(
        outputs["broad"]["starts"]
    ) != (overlap is not None):
        raise ValueError("Unequal allowances or unreported second search")
    return {"models": outputs, "comparison": overlap}


def summary(panel: dict) -> dict:
    rows = list(panel.values())
    triggered = [x["comparison"] for x in rows if x["comparison"] is not None]
    by_arm = {}
    for arm in ARMS:
        models = [x["models"][arm] for x in rows]
        work = [c["menus"][arm] for c in triggered]
        edits = [r["models"][arm] for r in rows if r["comparison"] is not None]
        by_arm[arm] = {
            "passes": sum(r["passed"] for r in models),
            "full": sum(r["endorsed"] for r in models),
            "nmse": fmean(r["validation"] for r in models),
            "revised_nmse": fmean(r["validation"] for r in edits) if edits else None,
            "revised_passes": sum(r["passed"] for r in edits),
            "revised_endorsements": sum(r["endorsed"] for r in edits),
            "starts": sum(r["starts"] for r in models),
            "calls": sum(r["calls"] for r in work),
            "failed": sum(r["failed"] for r in work),
            "distinct_offers": sum(r["options"] for r in work),
        }
    differences = []
    for r in rows:
        a, b = (r["models"][arm]["events"] for arm in ARMS)
        if not a or a.keys() != b.keys():
            raise ValueError("Different or missing interventions")
        differences.extend(a[k] - b[k] for k in a)
    return {
        "by_arm": by_arm,
        "triggered": len(triggered),
        "paired_events": len(differences),
        "specific_lower": sum(x < 0 for x in differences),
        "equal": sum(x == 0 for x in differences),
        "specific_higher": sum(x > 0 for x in differences),
        "shared_structures": sum(m["shared_keys"] for m in triggered),
        "shared_recipes": sum(m["shared_recipes"] for m in triggered),
        "missing_from_broad": sum(m["specific_options_outside"] for m in triggered),
    }


def run(root: Path, primary: str, extra: str, *, verify=False) -> str:
    base = root / "specificity"
    a = allocation_review.validation_index(root, primary)
    b = allocation_review.validation_index(base, extra)
    index = b["book"]
    if (
        a["book"][ids.DIGEST] != index["parent"]
        or index["runtime"] != specificity_forecast.runtime()
        or index["tasks"].keys() != a["book"]["tasks"].keys()
    ):
        raise ValueError("Different development panel")
    book, sources = specificity_forecast.assemble(
        root, index["selection"], index["parent"], reverse=verify
    )
    if ids.content_hash(book) != index[ids.DIGEST]:
        raise ValueError("Different decisions")
    out = {m: {} for m in prepare.CONDITIONS}
    for k, (packet, _, case) in sources.items():
        ref = records.validation(root, a, k)
        curves = records.validation(base, b, k)
        spec = book["tasks"][k]
        for mode, strategy in case.items():
            entry = ids.read(
                pools.location(base, mode, packet) / "result.json",
                spec["selections"][mode],
            )
            if spec["system"] in out[mode]:
                raise ValueError("Duplicate panel entry")
            pair = paired(ref, curves, mode, entry["triggered"])
            choices = strategy["strategies"]
            winners, calls = trace(root, entry, choices)
            out[mode][spec["system"]] = attribution(
                choices, pair, entry["comparison"], winners
            ) | {"workload": calls}
    payload = {
        "primary": primary,
        "broad": extra,
        "cases": out,
        "summary": {m: summary(p) for m, p in out.items()},
        "sources": {
            Path(f).name: ids.sha(Path(f))
            for f in (__file__, allocation_review.__file__, records.__file__)
        },
    }
    with _lock(base):
        return revise.record(base, "results", payload, verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("primary")
    p.add_argument("extra")
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))
