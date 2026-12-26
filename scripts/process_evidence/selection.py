"""Separate new interpretations, additional optimization and changed equations."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import audit, graph
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.hypothesis_selection import episodes, evidence, policy
from scripts.joint_construction import decide, panel, requirements

from . import determine, order, proposals, study

PRIMARY = "combined/primary"
MODES = ("process", "strict")
ARMS = ("refit", "extend", "refit-c", "extend-c")
STRICT = {"strict", "strict_old"}
POOL = (
    "recheck",
    "strict_old",
    "refit",
    "extend",
    "refit_c",
    "extend_c",
    "control",
    "flows",
    "combined",
    "strict",
)


def protocol(response: str, fitting: str):
    return {
        "primary": PRIMARY,
        "public": response,
        "training": fitting,
        "method": ids.content_hash(study.protocol(response)),
        "sources": study.fingerprint(
            (determine, decide, audit, policy, evidence, episodes, requirements)
        ),
        "selection": ids.sha(Path(__file__)),
    }


def partition(new: dict, paired: bool) -> dict[str, list[str]]:
    """Use the same retained fits for every comparison, charging failed attempts."""
    arms = {k: [] for k in ARMS}
    for name, row in sorted(new.items()):
        opt = row["option"]
        arm = opt["arm"]
        if arm not in arms or bool(opt["focus"]) != arm.endswith("-c"):
            raise ValueError("Unknown search or objective")
        if (
            not name.startswith(arm.removesuffix("-c") + "-")
            or name.endswith("-c") != opt["focus"]
        ):
            raise ValueError("Wrong attempt identity")
        arms[arm].append(name)
    if len(arms["refit"]) != len(arms["extend"]):
        raise ValueError("Mismatched structure budgets")
    for arm in ("refit", "extend"):
        expected = [k + "-c" for k in arms[arm]] if paired else []
        if arms[arm + "-c"] != expected:
            raise ValueError("Unpaired response fit")
        for k in arms[arm] if paired else []:
            other = new[k + "-c"]["option"]
            if other != new[k]["option"] | {"arm": arm + "-c", "focus": True}:
                raise ValueError("Changed starting point or graph")
    full = arms["extend"] + arms["extend-c"]
    return {
        "recheck": [],
        "strict_old": [],
        "refit": arms["refit"],
        "extend": arms["extend"],
        "refit_c": arms["refit-c"] if paired else arms["refit"],
        "extend_c": arms["extend-c"] if paired else arms["extend"],
        "control": arms["refit"] + arms["refit-c"],
        "flows": [k for k in full if "readout" not in new[k]["option"]],
        "combined": full,
        "strict": full,
    }


def decisions(legacy, candidates, extra, covered):
    """An incomplete alternative cannot displace a forecast on grade alone."""
    if set(extra) != set(POOL):
        raise ValueError("Changed pool definitions")
    models = {mode: {k: v[mode] for k, v in candidates.items()} for mode in MODES}
    if legacy - candidates.keys():
        raise ValueError("Lost a retained equation")
    result = {}
    for name in POOL:
        scope = "strict" if name in STRICT else "process"
        keys = sorted(legacy | set(extra[name]))
        eligible = [models[scope][k] for k in keys if k in candidates]
        row = decide.select(eligible, covered)
        choice = row["primary"]["key"]
        row["same_equation"] = {
            m: decide.label(models[m].get(choice), covered) for m in MODES
        }
        result[name] = row
    return result


def diagnostics(case, job, records, eligible):
    """Compare numerical fits with exact ODE bounds without using them as vetoes."""
    result = {}
    if not job["options"]:
        return result
    b = case.brief
    obs = proposals.observe(b, case.data, case.rows)
    certs = order.build(b, case.rows, case.data.info["sd"], clean=True)
    if [c.summary() for c in certs] != job["trace"]["certificates"]:
        raise ValueError("Order constraints changed")
    for k, r in sorted(records.items()):
        if k not in eligible or "model" not in r["option"]:
            continue
        m = graph.restore(b, r["option"]["model"])
        lower = order.bound(m, obs, certs)
        if lower:
            result[k] = {
                "floor": float(lower),
                "gap": r["result"]["loss"] - float(lower),
            }
    return result


def counts(records):
    out = {}
    for arm in ARMS:
        group = [v for v in records.values() if v["option"]["arm"] == arm]
        if not group:
            continue
        reasons = Counter(str(v) for r in group for v in r["result"]["issues"])
        out[arm] = {
            "attempts": len(group),
            "graphs": len({v["option"]["key"] for v in group}),
            "eligible": sum(not r["result"]["issues"] for r in group),
            "calls": sum(v["diagnostic"]["calls"] for v in group),
            "audits": sum(v["diagnostic"]["audit_integrations"] for v in group),
            "issues": dict(reasons),
        }
    return out


def assess(case: study.Case, job: dict, new: dict, tag: str):
    legacy = set(case.old["groups"][panel.MAIN]["qualified"])
    records = case.records | new
    if len(records) != len(case.records) + len(new):
        raise ValueError("Reused attempt key")
    graded = {}
    if "parent" in legacy:
        parent = panel.candidate(case.old["models"]["parent"])
        graded["parent"] = determine.inherited(parent, case.bound)
    for k, r in sorted(records.items()):
        if not r["result"]["issues"]:
            graded[k] = determine.evaluate(
                case.brief, case.data, case.rows, r, k, case.bound
            )
    if graded.keys() - new.keys() != legacy:
        raise ValueError("Changed numerical eligibility on replay")
    extra = partition(new, bool(job["contrasts"]))
    covered = case.bound["coverage"]["cited_all_bullets"]
    groups = decisions(legacy, graded, extra, covered)
    choices = {
        f"{g}/{name}": row[name]
        for g, row in groups.items()
        for name in ("primary", "scientific", "reference")
        if row[name] is not None
    }
    source = case.old["groups"][panel.MAIN]
    for name in ("primary", "scientific", "reference"):
        if source[name] is not None:
            choices["legacy/" + name] = source[name]
    selected = {c["key"] for c in choices.values()} - {"parent", "numerical_only"}
    if selected - graded.keys():
        raise ValueError("Unqualified choice")
    return locks.plain(
        {
            "plan": tag,
            "training": job[ids.DIGEST],
            **{
                k: case.old[k]
                for k in ("key", "packet", "public", "settings", "parent")
            },
            "previous": case.old[ids.DIGEST],
            "reading": case.bound,
            "paired": bool(job["contrasts"]),
            "added": extra,
            "attempts": counts(new),
            "groups": groups,
            "choices": choices,
            "models": {
                k: {m: asdict(c) for m, c in v.items()} for k, v in graded.items()
            },
            "order": diagnostics(case, job, records, graded),
            "records": {k: records[k] for k in sorted(selected)},
        }
    )


def select(base: Path, folder: Path, response: str, fitting: str, reverse=False):
    all_cases = study.enroll(base, folder, response)
    fits = study.load_fits(folder, all_cases, fitting, response)
    out = folder / "selected"
    with _lock(out):
        pin = ids.write(out / "plan.json", protocol(response, fitting))[ids.DIGEST]
        tasks = {}
        for k in sorted(all_cases, reverse=reverse):
            item = assess(all_cases[k], *fits[k], pin)
            tasks[k] = ids.write(out / k / "selection.json", item)[ids.DIGEST]
            g = item["groups"]["combined"]
            print(
                k[:7],
                g["decision"],
                g["primary"]["key"],
                g["primary"]["loss"],
                flush=True,
            )
        return ids.write(out / "manifest.json", {"plan": pin, "tasks": tasks})[
            ids.DIGEST
        ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("response")
    p.add_argument("fitting")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    print(select(a.base, a.folder, a.response, a.fitting, a.reverse))
