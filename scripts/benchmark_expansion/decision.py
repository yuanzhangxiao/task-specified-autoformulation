"""What decides: the pipeline against every external baseline, by a rule fixed before.

We write that the pipeline is better than a baseline only if, with the common and with
the published budget,

1. its error is lower on at least eight of the nine systems, and
2. its median over the nine systems is lower.

The error of a method on a system is the median over its repetitions of its mean error
over the events, the column ``median_nmse`` of ``repetitions.csv``. A repetition that
misses an event has no mean error there and counts as infinite, so a method loses
systems by its failures. If both methods failed, or if both errors agree to six digits,
nobody has the lower one. The two medians over the systems are taken apart and can
belong to different systems. The second condition is not implied by the first: whoever
loses one system can have the higher median.

The announcement holds the rule (:func:`rule`) with all names. So nobody can choose the
baselines or the numbers afterwards, not even with a correction of the code. The rule is
a convention for this suite and no test of significance. Two counts beside it show how
much depends on small differences and on systems that resemble each other:

*Clear differences.* Two solutions of one model may differ by 0.001 training SD. The
root of a system's error is a root mean square over all its samples, so it changes by
0.001 SD at most, and the difference of two methods by 0.002. Only a larger difference
of the roots is called clear.

*Families.* The nine systems have seven kinds of equations. One side is lower on a
family only if it is lower on every system of it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from math import sqrt
from statistics import median

from autoformalism.benchmarks.expansion.accuracy import advantage
from scripts.benchmark_expansion import study

PIPELINE = "orion_static"
MODELS = ("gpt-oss-120b", "gemma-4-31b-it", "qwen4-35b-a3b")  # the first one decides
BASELINES = {  # and whether they use a language model
    "d3": True,
    "hdtwingen": True,
    "llm_ode": True,
    "llm_ode_published_prompt": True,
    "llm_sr": True,
    "llm_sr_expression": True,
    "pysr": False,
    "sindy": False,
    "sindy_autoencoder": False,
    "spec_sindy": True,
}
BUDGETS = ("common", "published")
ENOUGH = 8  # systems, of nine
SOLVER = 1e-3  # training SD, how far two solutions of one model may differ
DIGITS = 6  # of a difference in training SD; the later ones depend on the computer
SIDES = ("pipeline", "baseline")


def compared(model: str) -> tuple[str, list[str]]:
    """The pipeline and all baselines with one language model, without the budget."""
    names = [f"{name}.{model}" if uses else name for name, uses in BASELINES.items()]
    return f"{PIPELINE}.{model}", names


def rule() -> dict:
    """The rule as it stands in the announcement."""
    pipeline, baselines = compared(MODELS[0])
    return {
        "pipeline": pipeline,
        "baselines": baselines,
        "budgets": list(BUDGETS),
        "better_than": "with both budgets the lower median error over the repetitions "
        f"on at least {ENOUGH} of the nine systems, and the lower median over the "
        "systems. What is missing counts as infinite",
        "shown_beside_it_with": list(MODELS[1:]),
    }


def missing(names: Iterable[str]) -> list[str]:
    """Methods that the rule compares and that nobody has registered."""
    needed: dict[str, None] = {}
    for model in MODELS:
        pipeline, baselines = compared(model)
        needed |= dict.fromkeys(
            f"{name}.{budget}" for name in (pipeline, *baselines) for budget in BUDGETS
        )
    known = study.repeated(names)
    return [name for name in needed if name not in known]


def _system(system: str, family: str, ours: float, theirs: float) -> dict:
    """Who has the lower error on one system, and is the difference a clear one?"""
    gain = advantage(ours, theirs)
    gap = sqrt(theirs) - sqrt(ours) if gain else 0.0
    return {
        "system": system,
        "family": family,
        "pipeline_nmse": ours,
        "baseline_nmse": theirs,
        "lower": SIDES[gain < 0] if gain else "neither",
        "root_difference_sd": round(gap, DIGITS),
        "clear": abs(gap) > 2 * SOLVER,
    }


def _budget(ours: Mapping, theirs: Mapping, systems: list[dict]) -> dict:
    """Coverage and all counts for one baseline and one budget."""
    row: dict = {}
    for side, runs in zip(SIDES, (ours, theirs), strict=True):
        row[f"{side}_scores"] = sum(r["repetitions"] for r in runs.values())
        row[f"{side}_complete"] = sum(r["complete"] for r in runs.values())
    families: dict[str, set] = {}
    for r in systems:
        families.setdefault(r["family"], set()).add(r["lower"])
    row["systems"], row["families"] = len(systems), len(families)
    for side in SIDES:
        won = [r for r in systems if r["lower"] == side]
        row[f"{side}_lower"] = len(won)
        row[f"{side}_clearly_lower"] = sum(r["clear"] for r in won)
        row[f"{side}_lower_families"] = sum(f == {side} for f in families.values())
        row[f"{side}_median_system_nmse"] = median(r[f"{side}_nmse"] for r in systems)
    ours, theirs = (row[f"{side}_median_system_nmse"] for side in SIDES)
    row["holds"] = row["pipeline_lower"] >= ENOUGH and advantage(ours, theirs) > 0
    return row


def tables(
    repetitions: Iterable[Mapping], families: Mapping[str, str]
) -> tuple[list[dict], list[dict]]:
    """One row for every baseline and budget, and one for each of their systems.

    ``repetitions`` are the rows of ``repetitions.csv``, and ``families`` names the kind
    of equations of every system. Every language model is compared with itself. Only
    the first one decides. A baseline that the study does not hold with both budgets has
    no rows, so a rehearsal has none at all.
    """
    found: dict[str, dict[str, Mapping]] = {}
    for r in repetitions:
        if r["system"] in families:  # and not in the row over all systems
            found.setdefault(r["method"], {})[r["system"]] = r
    rows, details = [], []
    for model in MODELS:
        pipeline, baselines = compared(model)
        for baseline in baselines:
            pairs = {b: [f"{n}.{b}" for n in (pipeline, baseline)] for b in BUDGETS}
            if any(name not in found for pair in pairs.values() for name in pair):
                continue
            parts = []
            for budget, pair in pairs.items():
                ours, theirs = (found[name] for name in pair)
                head = {"language_model": model, "baseline": baseline, "budget": budget}
                systems = [
                    _system(s, families[s], r["median_nmse"], theirs[s]["median_nmse"])
                    for s, r in ours.items()
                ]
                details += [head | s for s in systems]
                parts.append(head | _budget(ours, theirs, systems))
            better = all(p["holds"] for p in parts)
            rows += [p | {"better_than_baseline": better} for p in parts]
    return rows, details


def sentences(rows: Iterable[Mapping]) -> list[str]:
    """What the rule says, one line for every baseline of the model that decides."""
    found: dict[str, list[Mapping]] = {}
    for r in rows:
        if r["language_model"] == MODELS[0]:
            found.setdefault(r["baseline"], []).append(r)
    out = []
    for baseline, parts in found.items():
        counts = " and ".join(
            f"{r['pipeline_lower']} of {r['systems']} ({r['budget']})" for r in parts
        )
        better = str(parts[0]["better_than_baseline"]) == "True"  # also from a table
        verdict = "better than" if better else "not called better than"
        out.append(f"{verdict} {baseline}: lower on {counts} systems")
    return out
