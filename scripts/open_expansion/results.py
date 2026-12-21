"""Produce auditable method, law, proposal, resource and event records."""

from __future__ import annotations

from collections import Counter
from statistics import mean

import numpy as np

from . import analysis, formula, novelty, simulator

TARGETS = ("20b", "combined")


def _extension(f: str):
    try:
        return not formula.compile_form(f).old_operations()
    except ValueError:
        return None


def extra_comparison(records: dict) -> tuple[dict, list]:
    """Compare the same third-rotation seeds without pooling either set of ideas."""
    report = []
    for key, r in sorted(records.items()):
        original = r["decisions"][novelty.DRAW]
        truth = r["score"]["law"]
        entry = {
            "case": key,
            "block": truth["block"],
            "group": truth["group"],
            "seed": r["extra"]["call"]["seed"],
        }
        if entry["seed"] != original["call"]["seed"]:
            raise ValueError("Mismatched seeds")
        for k, fit, scored in (
            ("open", original, r["score"]["draws"][novelty.DRAW]),
            ("requested", r["extra"], r["score"]["extra"]),
        ):
            call = fit["call"]
            forms = call["forms"]
            newer = [_extension(f) for f in forms]
            offers = fit["20b"]["offers"]
            any_fit = [
                any(s["status"] == "fitted" for s in offers[i::3])
                for i in range(len(forms))
            ]
            scores = scored["scores"]
            entry.update(
                {
                    k + "_seconds": call["seconds"],
                    k + "_tokens": call.get("usage", {}).get("total_tokens"),
                    k + "_valid": int(call["status"] == "valid"),
                    k + "_slots": len(forms),
                    k + "_extended": sum(v is True for v in newer),
                    k + "_requested": int(any(newer)),
                    k + "_readable": sum(v is not None for v in newer),
                    k + "_profiled": sum(any_fit),
                    k + "_profiled_extra": sum(
                        bool(v and f) for v, f in zip(newer, any_fit, strict=True)
                    ),
                }
            )
            for m in TARGETS:
                terms = fit[m]["winner"]["terms"]
                entry[k + "_" + m] = scores[m]["nmse"]
                entry[k + "_" + m + "_selected"] = int(
                    any(t["source"] == "20b" and not t["old_operations"] for t in terms)
                )
        report.append(entry)
    summary = {}
    ids = analysis.bootstrap()
    for g in analysis.GROUPS:
        items = analysis._groups(report, g)
        data = {}
        for field in items[0]:
            if (
                field not in ("case", "block", "group", "seed")
                and field.split("_", 1)[1] not in TARGETS
            ):
                data[field] = sum(row[field] or 0 for row in items)
        data["pairs"] = len(items)
        for m in TARGETS:
            o = [r["open_" + m] for r in items]
            b = [r["requested_" + m] for r in items]
            if None not in o and None not in b:
                data[m] = {
                    "open": mean(o),
                    "requested": mean(b),
                    **analysis.paired(
                        np.array(b).reshape(len(ids[0]), -1),
                        np.array(o).reshape(len(ids[0]), -1),
                        ids,
                    ),
                }
            else:
                data[m] = {
                    "open_failures": o.count(None),
                    "extra_failures": b.count(None),
                }
        summary[g] = data
    return summary, report


def resource_summary(records: dict) -> dict:
    base = [b for r in records.values() for b in r["blocks"]]
    registry = [b for r in records.values() for b in r["registry"]]
    parts = {
        "deterministic": [r["blocks"][0] for r in records.values()],
        "all_fixed": base,
        "registry_extra": registry,
    }
    for m in TARGETS:
        parts[m] = [
            chosen[m] for r in records.values() for chosen in r["decisions"].values()
        ]
        parts["requested_" + m] = [r["extra"][m] for r in records.values()]
    output = {}
    for name, runs in parts.items():
        offers = [q for b in runs for q in b["offers"]]
        output[name] = {
            "blocks": len(runs),
            "cpu": sum(r["cpu"] for r in runs),
            "subsets": sum(r["subsets"] for r in runs),
            "fallback": sum(r["direct_recheck"] for r in runs),
            "slots": len(offers),
            "statuses": dict(Counter(q["status"] for q in offers)),
            "profiles": sum(q["evaluations"] for q in offers),
        }
    return output


def archive(records: dict) -> dict:
    """Keep fitted equations and every schedule loss in the portable report."""
    cases = {}
    for k, r in sorted(records.items()):
        score = r["score"]
        truth = simulator.Law(**score["law"])
        item = {
            "law": score["law"],
            "formula": score["form"],
            "parameters": truth.parameters(),
            "origin": float(truth.raw(0.0, 0.0)),
            "scale": score["scale"],
            "evidence": r["evidence"],
            "draws": {},
            "control": {
                "model": score["supplied_model"],
                "score": score["supplied_score"],
            },
        }
        for j, d in r["decisions"].items():
            choices = d["choices"]
            models = choices["models"] | {"registry": d["registry"]["winner"]}
            row = {
                "seed": d["call"]["seed"],
                "forms": d["call"]["forms"],
                "unfamiliar": [_extension(f) for f in d["call"]["forms"]],
                "status": d["call"]["status"],
                "seconds": d["call"]["seconds"],
                "models": models,
                "scores": dict(score["draws"][j]["scores"]),
                "offers": d["20b"]["offers"],
                "profiles": score["draws"][j]["20b_profiles"],
                "time_blocks": choices["blocks"],
                "time_used": choices["cpu_used"],
                "allowance": choices["allowance"],
                "time_choice": choices["index"],
                "registry_choice": d["registry"]["index"],
            }
            if j == novelty.DRAW:
                extra = r["extra"]
                row["requested_forms"] = extra["call"]["forms"]
                row["requested_offers"] = extra["20b"]["offers"]
                row["requested_profiles"] = score["extra"]["20b_profiles"]
                for m in TARGETS:
                    row["models"]["requested_" + m] = extra[m]["winner"]
                    row["scores"]["requested_" + m] = score["extra"]["scores"][m]
            item["draws"][j] = row
        cases[k] = item
    return cases


def all_results(records: dict) -> dict:
    entries = analysis.table(records)
    requests, formulas = analysis.calls(records)
    novelty_summary, matched = extra_comparison(records)
    summary = {
        **analysis.summarize(entries, analysis.bootstrap()),
        **analysis.extra(records, requests, formulas),
        "supplementary_prompt": novelty_summary,
        "effort": resource_summary(records),
    }
    return {
        "summary": summary,
        "fits": entries,
        "calls": requests,
        "formulas": formulas,
        "prompt_pairs": matched,
        "models": archive(records),
    }
