"""Grade the very same equations under each reading before judging selection.

The challenge panel was chosen without any later verdicts. Keep it separate
from any equation first selected or inspected after the new interpretation.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.joint_construction import decide, panel, training

from . import comparison, evaluation, review

ORIGINAL = "8fc97e61b88a22861279f730deffa4c99dc6189d396c011c6a1f669a3e28d72c"
READERS = ("strict", "previous", "current")


def checks(fit: dict, covered: bool) -> dict:
    """Keep graph conflicts distinct from incomplete evidence."""
    grade = decide.label(panel.candidate(fit), covered)
    blocked = [
        {
            "property": r["kind"],
            "source": r["source"],
            "target": r["target"],
            "status": r["status"],
            "citation": r.get("citation"),
            "role": r.get("role", "required"),
        }
        for r in fit["findings"]
        if r["status"] != "consistent"
    ]
    return {
        "grade": grade["grade"],
        "supported": grade["supported"],
        "covered": covered,
        "blocked": blocked,
    }


def compare(previous: dict, current: dict):
    """Match by parameter slot with unchanged loss. Do not count repeated policies."""
    old = previous["models"]
    new = current["models"]
    if not old or old.keys() != new.keys():
        raise ValueError("Changed candidate roster")
    prior = previous["reading"]["coverage"]["cited_all_bullets"]
    now = current["scope"]["coverage"]["cited_all_bullets"]
    records = {}
    for name in sorted(old):
        first = old[name]["strict"]
        former = old[name]["process"]
        latest = new[name]
        if not (
            latest["key"] == first["key"] == former["key"] == name
            and latest["loss"] == first["loss"] == former["loss"]
        ):
            raise ValueError("Different equation or vector")
        records[name] = {
            "fit": latest["loss"],
            "strict": checks(first, prior),
            "previous": checks(former, prior),
            "current": checks(latest, now),
        }
    return records


def transition(records: dict) -> dict:
    """Keep all candidates. A parameter restart is a realization, not a new graph."""
    counts = Counter(
        (row["previous"]["supported"], row["current"]["supported"])
        for row in records.values()
    )
    return {
        "n": len(records),
        "both": counts[True, True],
        "gained": counts[False, True],
        "lost": counts[True, False],
        "neither": counts[False, False],
    }


def assignment(records: dict, original: dict, new: dict, choices: dict):
    """Match anonymous exports to locked policies, and preserve the first cohort."""
    if not original or not new or (set(original) | set(new)) - records.keys():
        raise ValueError("Missing equation for blinded review")
    primaries = {n: c for n, c in choices.items() if n.endswith("/primary")}
    if set(new) != {r["key"] for r in primaries.values()}:
        raise ValueError("Incomplete follow-up")
    if {
        primaries["previous_" + name + "/primary"]["key"]
        for name in ("control", "revision")
    } - original.keys():
        raise ValueError("Lost original pair")
    if any(new[k] != original[k] for k in new.keys() & original.keys()):
        raise ValueError("Changed equation ID")
    named = {}
    for k, tag in sorted((original | new).items()):
        row = records[k]
        if tag in named:
            raise ValueError("Ambiguous equation ID")
        groups = sorted(p.split("/")[0] for p, c in primaries.items() if c["key"] == k)
        categories = {
            "strict": "strict",
            "previous_control": "previous",
            "previous_revision": "previous",
        }
        for g in groups:
            if (
                primaries[g + "/primary"]["supported"]
                != row[categories.get(g, "current")]["supported"]
            ):
                raise ValueError("Assessment differs from source")
        named[tag] = row | {
            "slot": k,
            "roles": groups,
            "initial": k in original,
            "challenge": k in original
            and not {"previous_control", "previous_revision"}.intersection(groups),
        }
    return named


def index(folder: Path, pin: str):
    ix = ids.read(folder / "index.json", pin)
    docs = ids.read(folder / "equations.json", ix["equations"])
    curves = ids.read(folder / "curves.json", ix["curves"])
    if curves["equations"] != ix["equations"] or not (
        ix["tasks"].keys() == docs["tasks"].keys() == curves["tasks"].keys()
    ):
        raise ValueError("Different anonymous exports")
    for k, labels in ix["tasks"].items():
        if not (
            set(labels.values())
            == docs["tasks"][k]["equations"].keys()
            == curves["tasks"][k].keys()
        ):
            raise ValueError("Missing curve or equation")
    return ix, docs["tasks"], curves["tasks"]


def run(base: Path, folder: Path, selection: str, followup: str):
    entries = evaluation.decisions(training.Sources.at(base, folder), selection)
    init, doc, paths = index(folder / "review", ORIGINAL)
    later, extra, series = index(folder / "followup", followup)
    if not entries.keys() == init["tasks"].keys() == later["tasks"].keys():
        raise ValueError("Incomplete blinded cohort")
    result = {}
    for key, (_, item) in sorted(entries.items()):
        a, b = doc[key]["equations"], extra[key]["equations"]
        if any(
            a[t] != b[t] or paths[key][t] != series[key][t] for t in a.keys() & b.keys()
        ):
            raise ValueError("Changed equation or curve")
        old = review.restored(folder, key)
        records = compare(old, item)
        rows = assignment(
            records, init["tasks"][key], later["tasks"][key], item["choices"]
        )
        result[key] = {
            "all": transition(records),
            "fixed_pools": {
                g: transition({k: records[k] for k in item["groups"][g]["qualified"]})
                for g in comparison.GROUPS
            },
            "review": rows,
        }
    return ids.write(
        folder / "paired.json",
        {
            "selection": selection,
            "initial": ORIGINAL,
            "followup": followup,
            "tasks": result,
            "source": ids.sha(Path(__file__)),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("selection")
    cli.add_argument("followup")
    a = cli.parse_args()
    out = run(a.base, a.folder, a.selection, a.followup)
    print(out[ids.DIGEST])
    print(
        "Supplement",
        sum(
            not r["initial"]
            for d in out["tasks"].values()
            for r in d["review"].values()
        ),
    )
