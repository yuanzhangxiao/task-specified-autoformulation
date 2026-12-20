"""Vary the meaning of one input obligation, without altering a training fit.

Five controlled readings of the same claim. A difference can contradict a ban.
An uninformative experiment cannot confirm one. These are conditional statements
about the supplied numbers and a class of initializers, with no reference labels.
"""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from math import isfinite
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import specification_revision as logic
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import score
from scripts.graph_release import contrasts, locks, release

from . import cohort, sheets

# Same tolerance sensitivity as the previous paired study plus exact equality.
# These are deterministic error budgets and never serve as noise estimates.
BUDGETS = (0.0, 0.01, 0.1, 0.5)
LABELS = {
    "reference": "require_response",
    "incomplete": "unspecified",
    "incorrect": "forbid_response",
    "over_restrictive": "current_only",
    "ambiguous": "current_or_history",
}


def _gap(w: dict) -> Fraction:
    a, b = w["values"]
    return abs(Fraction(a) - Fraction(b))


def interpret(
    input_name: str,
    observations: list[dict],
    absolute: dict,
    *,
    initialization: str = "shared_causal_initialization",
) -> dict:
    """Issue a conditional challenge only if all other causal sources agree."""
    if not absolute or any(
        isinstance(e, bool) or not isfinite(e) or e < 0 for e in absolute.values()
    ):
        raise ValueError("Invalid bound")
    matches = {}
    conflict = None
    for w in observations:
        y = w["target"]
        if _gap(w) <= 2 * Fraction(absolute[y]):
            continue
        group = w["any_of"]
        if not group:
            conflict = w
            continue
        if len(group) != 1:
            continue
        ((source, target, kind),) = group
        if source != input_name or target != y or kind not in {"path", "memory"}:
            continue
        blocks = (logic.NONE, logic.NOW) if kind == "memory" else (logic.NONE,)
        for prohibited in blocks:
            by_target = matches.setdefault(prohibited, {})
            if y not in by_target or _gap(w) > _gap(by_target[y]):
                by_target[y] = w
    evidence = {
        "driver": input_name,
        "initialization": initialization,
        "conflict": conflict,
        "excluded": matches if not conflict and initialization in logic.SHARED else {},
    }
    return {
        "witness": evidence,
        "translations": {
            LABELS[k]: logic.decide(rule, evidence)
            for k, rule in logic.variants(input_name).items()
        },
    }


def assess(rows: list[dict]) -> dict:
    """The largest gap for each clause suffices at every tolerance for its target."""
    scale = score._scales(rows)
    pairs = [w.report() for w in contrasts.bounded(rows, dict.fromkeys(scale, 0))]
    results = {}
    for budget in BUDGETS:
        error = {k: budget * v for k, v in scale.items()}
        results[str(budget)] = {
            "absolute": error,
            "inputs": {
                u: interpret(u, pairs, error) for u in sorted(rows[0]["inputs"])
            },
        }
    return results


def identity() -> dict:
    return {
        "floating": locks.revision("contrasts", "topology"),
        **{
            Path(p).name: content_hash(Path(p).read_text())
            for p in (__file__, score.__file__, logic.__file__)
        },
    }


def summarize(inputs: dict) -> dict:
    summaries = {}
    for budget in map(str, BUDGETS):
        counts = {k: Counter() for k in LABELS.values()}
        drivers, conflicts = 0, 0
        for case in inputs.values():
            for findings in case[budget]["inputs"].values():
                drivers += 1
                conflicts += int(findings["witness"]["conflict"] is not None)
                for name, row in findings["translations"].items():
                    counts[name][row["judgement"]] += 1
        summaries[budget] = {
            "inputs": drivers,
            "review_initialization": conflicts,
            "decisions": counts,
        }
    return locks.plain(summaries)


def _sheet(root: Path, inputs: dict) -> None:
    rows = []
    for label, packet in inputs.items():
        for t, budget in packet.items():
            for u, d in budget["inputs"].items():
                for op, r in d["translations"].items():
                    rows.append(
                        [
                            label,
                            t,
                            u,
                            op,
                            r["judgement"],
                            r["action"],
                            r["confidence"],
                            " ".join(r["required_responses"]),
                            " ".join(r["required_history"]),
                        ]
                    )
    sheets.write(
        root / "TRANSLATIONS.csv",
        "variant error_budget_sd input clause conclusion action evidence"
        " response_targets history_targets",
        rows,
    )


def run(root: Path, packets: list[Path]) -> dict:
    """An independent, checkpointed diagnostic. No equations or labels as input."""
    plan = cohort.manifest(root, packets)
    with _lock(root):
        code = identity()
        pin = locks.pin(root, {"public": plan, "sensitivity": BUDGETS}, code)
        data = {}
        for path in sorted(packets):
            text, rows = release.packet(path)
            key = content_hash([text, rows])
            if key != plan[path.name]["public"]:
                raise ValueError("Public data changed")
            data[path.name] = locks.stage(
                root, key, pin, lambda batch=rows: assess(batch)
            )
        if cohort.manifest(root, packets) != plan or code != identity():
            raise ValueError("Changed controls")
        record = sealed_write(
            root / "summary.json",
            {
                "plan": pin,
                "assumptions": [
                    "exact starts, inputs and auxiliary histories",
                    "shared causal initializers and unique deterministic solutions",
                    "pointwise error bounds in training target standard deviations",
                ],
                "data": content_hash(data),
                "summary": summarize(data),
            },
        )
        _sheet(root, data)
        return record


def main(args=None):
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("packets", nargs="+", type=Path)
    a = p.parse_args(args)
    print(json.dumps(run(a.root, a.packets), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
