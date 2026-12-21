"""Join verified membership certificates to the original, frozen competitions."""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import partial
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.curve_families import grammar
from scripts.graph_release import locks

from . import (
    assess,
    breadth,
    breadth_check,
    coverage_run,
    family_space,
    membership,
    menus,
    panel,
    study,
)
from .membership import Term


def _literal(law: panel.Law) -> bool:
    """Whether the simulator's written formula passes the proposal grammar."""
    try:
        grammar.bind(grammar.compile_shape(law.label()), law.scale, "u", "v")
    except ValueError:
        return False
    return True


def _actual(
    slots: dict, primary: dict, wide: dict, decisions: dict, common: tuple[Term, ...]
) -> tuple[dict, dict]:
    """Recover exactly the two shortlists, including the wide common prefix."""
    jobs = {}
    summaries = {}
    for i, law in enumerate(panel.draw()):
        case = study.case(i)
        a, b, menu = primary[case], wide[case], decisions[case]
        if (
            tuple(Term.read(row, slots) for row in menu["base"]) != common
            or a["shape"] != law.label()
            or panel.Law(**a["law"]) != law
            or b["group"] != law.group
            or a["schedules"] == b["schedules"]
            or set(a["draws"]) != set(b["draws"])
            or len(a["draws"]) != len(study.SHIFTS)
        ):
            raise ValueError("Inconsistent pair of schedules, laws or menus")
        summaries[i] = {
            "id": i + 1,
            "case": case,
            "group": law.group,
            "shape": law.label(),
            "scale": law.scale,
            "literal": _literal(law),
            "proposed": a["fixed"],
        }
        for budget, record in zip(family_space.BUDGETS, (a, b), strict=True):
            for draw, trial in record["draws"].items():
                seed = a["draws"][draw]["response"]["seed"]
                if seed != b["draws"][draw]["seed"]:
                    raise ValueError("Unmatched draws")
                for method in menus.METHODS:
                    score = trial["scores"][method]
                    if budget == "primary":
                        offer = trial["allocation"][method]
                        terms = offer["offers"]
                        charge = offer["supports"]
                        events = score["event_nmse"]
                    else:
                        choices = menu["fixed"] | menu["draws"][draw]
                        terms = menu["prefix"] + choices[method]["offered"]
                        charge = score["subsets"]
                        events = score["events"]
                    blocks = family_space.groups(terms, slots)
                    selected = tuple(Term.read(row, slots) for row in score["terms"])
                    if (
                        len(blocks)
                        != (2 if budget == "primary" else breadth.SHARED + 2)
                        or charge != menus.charge(len(common), len(blocks))
                        or len(events) != 24
                        or abs(fmean(events) - score["fresh"]) > 1e-12
                        or len(selected) > 3
                        or not any(set(selected) <= set(common + t) for t in blocks)
                    ):
                        raise ValueError("Forecast or allocation disagrees with ledger")
                    jobs[i, budget, draw, method] = {
                        "blocks": blocks,
                        "selected": selected,
                        "seed": seed,
                        "fresh": score["fresh"],
                        "training": score["training"],
                        "fitted_terms": [t["family"] for t in score["terms"]],
                        "used_20b": any(t["source"] == "20b" for t in score["terms"]),
                    }
    return jobs, summaries


def _decode(data: list) -> tuple[Term, ...]:
    return tuple(Term(shape, scale, tuple(args)) for shape, scale, args in data)


def _crosscheck(first: tuple, second: tuple) -> None:
    """Check two independent sets of points give the same exact classifications."""
    a, b, c = first
    x, y, z = second
    if (
        a["seed"] == x["seed"]
        or a["laws"] != x["laws"]
        or b["common"] != y["common"]
        or b["blocks"] != y["blocks"]
        or c["columns"] != z["columns"]
        or c["included"] != z["included"]
        or set(c["excluded"]) != set(z["excluded"])
        or set(c["excluded"]) & set(c["included"])
        or set(c["excluded"]) | set(c["included"]) != set(map(str, range(panel.N)))
    ):
        raise ValueError("Missing or incompatible certificates")


def _extra_blocks(requests: dict, common: tuple, seed: int) -> list[dict]:
    """Check any additional LLM blocks only for the laws where they occurred."""
    if not requests:
        return []
    pairs = [sorted(v) for v in requests.values()]
    verified = membership.certify(
        membership.Probes(family_space.PROBES, seed),
        common,
        list(requests),
        panel.draw(),
        pairs,
    )
    return [
        {
            "terms": family_space.key(block),
            "checked": ids,
            "included": {
                str(i): family_space.representation((*common, *block), answer)
                for i, answer in zip(ids, entries, strict=True)
                if answer
            },
        }
        for block, ids, entries in zip(requests, pairs, verified, strict=True)
    ]


def join(root: Path, output: Path) -> dict:
    """Reconcile two independent audits, then associate archived NMSEs."""
    first, second = [coverage_run.load(output / v) for v in ("main", "repeat")]
    _crosscheck(first, second)
    cfg, blocks, full = first
    a, primary = assess.load(root)
    b, wide = breadth_check.load(root)
    h, packets, choices = breadth.load(root)
    for packet in packets.values():
        box = packet["box"]
        if box["slots"] != cfg["slots"] or list(
            box["case"]["contract"]["external_inputs"]
        ) != list(cfg["slots"]):
            raise ValueError("Unverified input transformation or variable order")
    common = _decode(blocks["common"])
    jobs, laws = _actual(cfg["slots"], primary, wide, choices, common)
    known = {_decode(v["terms"]): v for v in blocks["blocks"]}
    requests = defaultdict(set)
    for (i, budget, _draw, method), d in jobs.items():
        for block in d["blocks"]:
            if method == "deterministic" and (
                block not in known or budget not in known[block]["budgets"]
            ):
                raise ValueError("A deterministic offer was missing from the design")
            if block not in known:
                requests[block].add(i)
    folder = output / "comparison"
    with _lock(folder):
        plan = sealed_write(
            folder / "plan.json",
            {
                "script": content_hash(Path(__file__).read_text()),
                "audits": [x[0]["artifact_sha256"] for x in (first, second)],
                "experiments": [x["artifact_sha256"] for x in (a, b, h)],
                "score_only": True,
            },
        )
        pin = plan["artifact_sha256"]
        results = []
        for index, (config, _, _) in enumerate((first, second)):
            fn = partial(_extra_blocks, requests, common, config["seed"])
            proof = locks.stage(
                folder, f"llm-{index}", pin, lambda fn=fn: {"blocks": fn()}
            )
            results.append(proof["blocks"])
        if results[0] != results[1]:
            raise ValueError("Different exact classifications on repeat")
        checked = known | {_decode(r["terms"]): r for r in results[0]}
        rows = []
        for (i, budget, draw, method), trial in jobs.items():
            actual = trial.pop("blocks")
            offered = any(str(i) in checked[t]["included"] for t in actual)
            selected = bool(membership.witness(panel.draw()[i], trial.pop("selected")))
            if selected and not offered:
                raise ArithmeticError("Selected an unavailable identity")
            rows.append(
                {
                    "case": laws[i]["case"],
                    "id": i + 1,
                    "budget": budget,
                    "draw": draw,
                    "method": method,
                    "offered": offered,
                    "selected_identity": selected,
                    **trial,
                }
            )
        for i, law in laws.items():
            law["catalogue"] = str(i) in full["included"]
            law["identity"] = full["included"].get(str(i), [])
            for budget in family_space.BUDGETS:
                possible = any(
                    budget in v["budgets"] and str(i) in v["included"]
                    for v in known.values()
                )
                offered = {
                    r["offered"]
                    for r in rows
                    if r["id"] == i + 1
                    and r["budget"] == budget
                    and r["method"] == "deterministic"
                }
                if (
                    len(offered) != 1
                    or (True in offered and not possible)
                    or (possible and not law["catalogue"])
                ):
                    raise ValueError("Inconsistent membership categories")
                law[budget] = {"possible": possible, "offered": offered.pop()}
        return sealed_write(
            folder / "joined.json",
            {
                "plan": pin,
                "llm_proof": content_hash(results[0]),
                "laws": list(laws.values()),
                "trials": rows,
            },
        )


def load(output: Path) -> dict:
    folder = output / "comparison"
    data = sealed_read(folder / "joined.json")
    plan = sealed_read(folder / "plan.json")
    if data["plan"] != plan["artifact_sha256"] or plan["script"] != content_hash(
        Path(__file__).read_text()
    ):
        raise ValueError("Unverified audit join")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    saved = join(args.root, args.output)
    print(len(saved["trials"]), saved["artifact_sha256"])
