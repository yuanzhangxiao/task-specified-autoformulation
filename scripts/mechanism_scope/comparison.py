"""Select from fixed training pools after a public-only obligation lock."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import audit
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.hypothesis_selection import evidence, policy
from scripts.joint_construction import decide, panel, training
from scripts.process_evidence import determine, interpret, selection, study

from . import (
    ablation,
    admission,
    compiler,
    obligations,
    questions,
    reading,
    refit,
    review,
)

PRIMARY = "combined/primary"
GROUPS = ("control", "required_only", "combined")
PREVIOUS = {
    "previous_control": "control",
    "previous_revision": "combined",
    "strict": "strict",
}
PURPOSES = ("primary", "reference", "scientific")


def protocol(pin: str) -> dict:
    return {
        "public": pin,
        "nomination": reading.PUBLIC_NOMINATIONS,
        "fitting": refit.MATCHED,
        "prior_selection": review.PRIOR,
        "old_protocol": selection.protocol(reading.PUBLIC_NOMINATIONS, refit.MATCHED),
        "parent_profiles": audit.PARENT_SIGNS,
        "sources": study.fingerprint(
            (
                questions,
                reading,
                compiler,
                obligations,
                ablation,
                admission,
                refit,
                review,
                policy,
                evidence,
                decide,
                panel,
                determine,
                interpret,
                selection,
                study,
                ids,
            )
        ),
        "method": ids.sha(obligations.METHOD),
        "script": ids.sha(Path(__file__)),
        "primary": PRIMARY,
    }


def grade(case, profile, scope, earlier, records):
    """Rescore all numerically admitted training realizations, including controls."""
    eligible = {}
    others = {}
    for key, grades in sorted(earlier["models"].items()):
        model = panel.candidate(grades["strict"])
        if key == "parent":
            p = profile
            algebraic = False
        else:
            rec = records[key]
            p = admission.profile_for(case.brief, case.rows, rec)
            algebraic = "readout" in rec["option"]
        eligible[key], others[key] = admission.evaluate(
            case.brief, model, scope, p, readout=algebraic
        )
    return eligible, others


def choose(earlier, models, groups, covered):
    """Apply one common near-optimal band. Never rank partial successes as full."""
    legacy = set(earlier["groups"]["recheck"]["qualified"])
    if not legacy.issubset(models) or models.keys() != earlier["models"].keys():
        raise ValueError("Matched selection lost a fit")
    selected = {}
    for name, addition in groups.items():
        pool = [models[n] for n in sorted(legacy | set(addition)) if n in models]
        result = decide.select(pool, covered)
        if not covered:
            result["supported"] = []
            result["checklist_in_band"] = []
        selected[name] = result
        if name in ("control", "combined"):
            old = earlier["groups"][name]
            if not all(old[k] == result[k] for k in ("band", "qualified")):
                raise ValueError("Changed matched numerical pool")
            if result["reference"]["key"] != old["reference"]["key"]:
                raise ValueError("Numerical choice changed with the interpretation")
    return selected


def assess(case, profile, scope, job, new, earlier, plan):
    if earlier["reading"] != case.bound or earlier["training"] != job[ids.DIGEST]:
        raise ValueError("Different assignment or public proposal")
    records = case.records | new
    if len(records) != len(case.records) + len(new):
        raise ValueError("Slot collision")
    models, extras = grade(case, profile, scope, earlier, records)
    origins = ablation.provenance(case, new)
    members, trace = ablation.slots(new, scope, origins, bool(job["contrasts"]))
    covered = scope["coverage"]["cited_all_bullets"]
    groups = choose(earlier, models, members, covered)
    choices = {
        f"{g}/{kind}": group[kind]
        for g, group in groups.items()
        for kind in PURPOSES
        if group[kind] is not None
    }
    for g, old in PREVIOUS.items():
        choices[g + "/primary"] = earlier["groups"][old]["primary"]
    for item in choices.values():
        item_id = item["key"]
        if item_id != "numerical_only" and (
            item_id not in models or models[item_id].loss != item["loss"]
        ):
            raise ValueError("Changed selected parameter vector")
    used = {r["key"] for r in choices.values()} - {"parent", "numerical_only"}
    charges = {
        g: selection.counts({k: new[k] for k in keys}) for g, keys in members.items()
    }
    return locks.plain(
        {
            **{
                k: earlier[k]
                for k in ("key", "packet", "public", "settings", "parent", "training")
            },
            "plan": plan,
            "previous": earlier[ids.DIGEST],
            "scope": scope,
            "assignments": trace,
            "members": members,
            "charges": charges,
            "models": {k: asdict(m) for k, m in models.items()},
            "hypotheses": extras,
            "groups": groups,
            "choices": choices,
            "records": {k: records[k] for k in sorted(used)},
        }
    )


def select(base: Path, root: Path, pin: str, *, reverse=False):
    scopes = obligations.load(base, root, pin)
    src = training.Sources.at(base, root)
    parents = ids.read(src.original.replay / "edges.json", audit.PARENT_SIGNS)["tasks"]
    cases = study.enroll(base, base / reading.SOURCES, reading.PUBLIC_NOMINATIONS)
    fits = study.load_fits(root, cases, refit.MATCHED, reading.PUBLIC_NOMINATIONS)
    if {k.split("/")[0] for k in cases} != scopes.keys():
        raise ValueError("Scope does not cover every task")
    out = root / "selected"
    with _lock(out):
        plan = ids.write(out / "plan.json", protocol(pin))[ids.DIGEST]
        tasks = {}
        for k in sorted(cases, reverse=reverse):
            case = cases[k]
            original = review.restored(root, k)
            if parents[k]["parent"] != original["parent"]:
                raise ValueError("Different parent")
            parent = audit.Profile.parent(case.brief, parents[k])
            row = assess(
                case, parent, scopes[k.split("/")[0]], *fits[k], original, plan
            )
            tasks[k] = ids.write(out / k / "selection.json", row)[ids.DIGEST]
            print(
                k[:5],
                row["groups"]["combined"]["decision"],
                row["choices"][PRIMARY]["key"],
                flush=True,
            )
        if plan != ids.content_hash(protocol(pin)):
            raise ValueError("Unstable selection inputs")
        manifest = ids.write(out / "manifest.json", {"plan": plan, "tasks": tasks})[
            ids.DIGEST
        ]
        if reverse:
            ids.write(out / "replay.json", {"selection": manifest})
        return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    print(select(a.base, a.root, a.pin, reverse=a.reverse))
