"""Post-score verification and finite-panel accounting for second-search budgets."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.verification_feedback import parity, revise

from . import allocation, allocation_forecast, extend, pools, prepare, records


def validation_index(base: Path, pin: str) -> dict:
    """Require a complete independent release reconciliation."""
    folder = base / "development"
    proof = ids.read(folder / "parity.json", pin)
    book = ids.read(folder / "lock.json", proof["lock"])
    scores = ids.read(folder / "scores/manifest.json", proof["scores"])
    predict = ids.read(folder / "predictions/manifest.json", scores["predictions"])
    ask = ids.read(folder / "requests/manifest.json", scores["requests"])
    roster = book["tasks"].keys()
    if (
        proof["source"] != ids.sha(Path(parity.__file__))
        or proof["checks"].keys() != roster
        or any(
            v["tasks"].keys() != roster or v["lock"] != proof["lock"]
            for v in (scores, predict, ask)
        )
        or predict["request"] != scores["requests"]
    ):
        raise ValueError("Unreconciled roster")
    return {
        "parity": proof,
        "book": book,
        "scores": scores,
        "predict": predict,
        "ask": ask,
    }


def paired(original: dict, curves: dict, mode: str, triggered: bool) -> dict:
    """Match every stop forecast and the original policy, including served identity."""
    if not curves or original.keys() != curves.keys():
        raise ValueError("Unpaired events")
    rows = {}
    for key, x in curves.items():
        reference = original[key]
        if (
            any(x[k] != reference[k] for k in ("event", "schedule", "observed"))
            or x["event"] in rows
        ):
            raise ValueError("Changed or duplicate validation event")
        r = {c: x["models"][mode + "/" + c] for c in ("stop", "spend")}
        if (
            r["stop"] != reference["models"][mode + "/initial"]
            or r["spend" if triggered else "stop"]
            != reference["models"][mode + "/revision"]
        ):
            raise ValueError("Overlapping forecasts did not reproduce")
        rows[x["event"]] = r
    return rows


def potential(decision: dict, pairs: dict, action: str) -> dict:
    selected = decision["selected"][decision["forecast"]]
    assessment = selected["assessment"]
    tag = ids.content_hash(selected["fit"])
    errors = {}
    for name, options in pairs.items():
        item = options[action]
        score = item["score"]
        if (
            item["fit"] != "fit-" + tag
            or score["fallback"]
            or score["raw_nmse"] != score["nmse"]
            or score["status"] != "valid"
        ):
            raise ValueError("Cannot attribute a forecast to its selected fit")
        errors[name] = score["nmse"]
    return {
        "fit": tag,
        "training_loss": assessment["loss"],
        "passed": assessment["grade"] == "supported",
        "endorsed": selected["endorsed"],
        "events": errors,
        "cost": assessment["cost"],
        "starts": decision["charged"],
    }


def run(root: Path, primary: str, counterfactual: str, *, verify: bool = False) -> str:
    """Never open any curves until both extensions of the study have been scored."""
    base = root / "allocation"
    ref = validation_index(root, primary)
    pair = validation_index(base, counterfactual)
    book = pair["book"]
    keys = book["tasks"].keys()
    if (
        ref["book"][ids.DIGEST] != book["parent"]
        or book["runtime"] != allocation_forecast.runtime()
        or ref["book"]["tasks"].keys() != keys
    ):
        raise ValueError("Wrong base study")
    plan, sources = allocation_forecast.assemble(
        root, book["selection"], book["parent"], reverse=verify
    )
    if ids.content_hash(plan) != book[ids.DIGEST]:
        raise ValueError("Study selection changed")
    design = {m: {} for m in prepare.CONDITIONS}
    raw = {m: {} for m in prepare.CONDITIONS}
    charges = {m: {} for m in prepare.CONDITIONS}
    for key in sorted(keys, reverse=verify):
        item = book["tasks"][key]
        name = item["system"]
        original = records.validation(root, ref, key)
        curves = records.validation(base, pair, key)
        for mode, source in sources[key][2].items():
            folder = pools.location(base, mode, item["packet"])
            row = ids.read(folder / "result.json", item["selections"][mode])
            trigger = row["triggered"]
            both = paired(original, curves, mode, trigger)
            results = {
                k: potential(v, both, k) for k, v in source["strategies"].items()
            }
            if (
                name in design[mode]
                or results["stop"]["starts"]
                or results["spend"]["starts"] != extend.CHARGE
                or (results["stop"]["passed"] and not results["spend"]["passed"])
            ):
                raise ValueError(
                    "Different charge, duplicate subject or lost protection"
                )
            raw[mode][name] = results
            design[mode][name] = {
                "trigger": trigger,
                "training_loss": results["stop"]["training_loss"],
            }
            charges[mode][name] = row["calls"]
    assessments = {
        mode: {
            "training": training,
            "paired": raw[mode],
            "second_calls": charges[mode],
            **allocation.assess(training, raw[mode]),
        }
        for mode, training in design.items()
    }
    with _lock(base):
        return revise.record(
            base,
            "results",
            {
                "primary": primary,
                "extended": counterfactual,
                "assessment": assessments,
                "starts_per_search": extend.CHARGE,
                "sources": {
                    Path(p).name: ids.sha(Path(p))
                    for p in (__file__, records.__file__, allocation.__file__)
                },
            },
            verify,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("primary")
    p.add_argument("counterfactual")
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))
