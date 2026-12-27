"""Reassess immutable fitted objects with a supplied public reading, then reselect."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.effect_verifier import comparison, library, study
from scripts.feedback_paths import integrate
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_construction import replay

from . import requirements, selection

ASSESSMENT = "afe7459bdb4269cc437a0bf6bd462e6cfe0eb14bdac557639d1507a7fbed5b88"
ARCHIVE = "effect-verifier-20261227"
READER = "orion-independent-spec-20261227"
PLAN = ids.PROJECT / "docs/PHASE_C_INDEPENDENT_VERIFIER_PLAN.md"


def method() -> dict:
    return {
        "protocol": ids.sha(PLAN),
        "mapping": requirements.ROSTER,
        "previous": ASSESSMENT,
        "source": ids.sha(Path(__file__)),
        "selection": ids.sha(Path(selection.__file__)),
        "language": ids.sha(Path(requirements.__file__)),
    }


def compare(
    bundle: library.Training, scope: dict, earlier: dict, *, masked=False
) -> dict:
    """Hold the fitted graphs, training losses, numerical band and roster fixed."""
    case = bundle.group.case
    b, rows, d = case.brief, case.rows, case.data
    previous = earlier["selection"]["effects"]
    if masked:
        b, rows = replay.rename(b, rows)
        d = integrate.Data.prepare(b, rows)
        scope = comparison._strip(scope)
    probes = selection.probes(scope, b)
    winner = earlier["original"]
    prior = earlier["models"]
    if set(prior) != set(bundle.observed) or case.key != earlier["key"]:
        raise ValueError("Changed study cohort")
    models = {}
    for name in [winner, *sorted(set(prior) - {winner}, reverse=masked)]:
        old = prior[name]
        m, cost = bundle.archived(name, b, rows, d, probes)
        row = selection.record(b, scope, m, name, old["loss"], cost)
        if (
            row["witness"] != old["witness"]
            or row["cost"] != old["cost"]
            or (
                name != "parent"
                and bundle.group.fits[name]["result"]["loss"] != row["loss"]
            )
        ):
            raise ValueError("Changed fitted equation or response evidence")
        models[name] = row
    slots = previous["qualified"][::-1] if masked else previous["qualified"]
    decisions = selection.decide(b, scope, models, slots)
    for group in decisions.values():
        for decision in group.values():
            comparison._require_unchanged(previous, decision)
    return {"primary": winner, "models": models, "selection": decisions}


def outcome(bundle, scope, earlier):
    answer = compare(bundle, scope, earlier)
    if compare(bundle, scope, earlier, masked=True) != answer:
        raise ValueError("Result changed under renaming or reordered candidates")
    return answer


def records(base: Path):
    originals, _, _ = study.restore(base / ARCHIVE, ASSESSMENT)
    mappings = requirements.supplied(base / READER)
    groups = library.load(base, base / study.SCOPE, base / study.EFFECTS)
    if groups.keys() != originals.keys():
        raise ValueError("Different task roster")
    for key, bundle in sorted(groups.items()):
        b = bundle.group.case.brief
        code = requirements.prompt_hash(b)[:16]
        scope = requirements.compile_scope(b, mappings[code])
        yield code, scope, bundle, originals[key]


def run(base: Path, dest: Path, *, verify=False) -> str:
    """Keep reviews and reporting downstream of every model decision."""
    with _lock(dest):
        ticket = ids.write(dest / "plan.json", method())[ids.DIGEST]
        index = {}
        for code, scope, bundle, previous in records(base):
            parent = ids.content_hash([ticket, code, scope])

            def compare_once(b=bundle, s=scope, p=previous):
                return outcome(b, s, p)

            if verify:
                item = compare_once()
                ids.write(dest / (code + ".json"), {"plan": parent, "value": item})
            else:
                item = locks.stage(dest, code, parent, compare_once)
            index[code] = {
                "parent": parent,
                "scope": scope,
                "digest": ids.content_hash(item),
            }
            print(code, len(item["models"]), "receipts", flush=True)
        return ids.write(dest / "index.json", {"method": ticket, "records": index})[
            ids.DIGEST
        ]


def load(dest: Path, pin: str):
    index = ids.read(dest / "index.json", pin)
    if ids.content_hash(method()) != index["method"]:
        raise ValueError("Earlier verification method differs")
    out = {}
    for key, item in index["records"].items():

        def missing():
            raise ValueError("Missing assessment")

        result = locks.stage(dest, key, item["parent"], missing)
        if ids.content_hash(result) != item["digest"]:
            raise ValueError("Changed assessment")
        out[key] = result | {"scope": item["scope"]}
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--base", type=Path, default=Path("output"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    print("Assessment", run(args.base, args.root / "fixed", verify=args.verify))
