"""Checkpoint a public-only reading and an assessment of a fixed training ensemble."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import controlled_recovery
from scripts.controlled_recovery import design, signals
from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_selection import evidence, policy
from scripts.joint_construction import decide, panel, requirements
from scripts.mechanism_scope import admission, paired
from scripts.process_evidence import study

from . import checks, comparison, contract, language, library, pipeline, reader

READERS = {
    "two_step": (
        "mechanism-scope-20261227",
        "cfc8c6862fbe3c98417b0a1bd135c35404c30d988474d031772140de6406f5b1",
    ),
    "direct": (
        "mechanism-explicit-20261227",
        "9bdc1232297e0880ff76b3488bed8a424880c38d15ead8fc1a2113a9e778a5f1",
    ),
}
SCOPE = "mechanism-scope-20261227"
EFFECTS = "mechanism-effects-20261227"
PLAN = ids.PROJECT / "docs/PHASE_C_EFFECT_VERIFIER_PLAN.md"


def method(pin: str):
    """The archive names are routing information only. No reviewer labels."""
    return {
        "protocol": "required-effects-1",
        "plan": ids.sha(PLAN),
        "contract": pin,
        "reading": ids.sha(language.METHOD),
        "prior": {k: v[1] for k, v in READERS.items()},
        "library": library.method(),
        "settings": {k: list(v) for k, v in comparison.SETTINGS.items()},
        "source": ids.sha(Path(__file__)),
        "modules": study.fingerprint(
            (
                comparison,
                checks,
                contract,
                pipeline,
                library,
                reader,
                language,
                admission,
                policy,
                paired,
                decide,
                panel,
                requirements,
                controlled_recovery,
                signals,
                design,
                evidence,
            )
        ),
        "training_only": True,
    }


def past(base, keys):
    out = {k: {} for k in keys}
    for method, (folder, signature) in READERS.items():
        root = base / folder / "selected"
        previous = ids.read(root / "manifest.json", signature)
        if previous["tasks"].keys() != out.keys():
            raise ValueError("Different previous cohort")
        for key, pin in previous["tasks"].items():
            out[key][method] = ids.read(root / key / "selection.json", pin)
    return out


def audit(base: Path, folder: Path, controls: Path, plan: str, *, verify=False):
    """Resume per task. In verification mode recalculate after removing names."""
    with _lock(folder / "assessment"):
        tag = contract.lock(base, folder, controls, plan)
        resolved = ids.read(folder / "contracts.json", tag)
        dest = folder / "assessment"
        bundle = ids.write(dest / "method.json", method(tag))[ids.DIGEST]
        cases = library.load(base, base / SCOPE, base / EFFECTS)
        readers = past(base, cases)
        if any(
            {k.split("/")[0] for k in cases} != r.keys()
            for r in resolved["arms"].values()
        ):
            raise ValueError("Schedule and public statement rosters differ")
        output = {}
        for key in sorted(cases, reverse=verify):
            data = cases[key]
            ticket = {
                "method": bundle,
                "key": key,
                "original": data.group.old[ids.DIGEST],
            }
            path = dest / key / "assessment.json"
            if path.is_symlink():
                raise ValueError("Refuse redirected study data")
            if not verify and path.exists():
                artifact = sealed_read(path)
                if artifact["ticket"] != ticket or artifact["study"]["key"] != key:
                    raise ValueError("Changed assessment")
            else:
                if verify and not path.exists():
                    raise ValueError("No earlier decision to check")
                result = comparison.compare(
                    key, data, resolved["arms"], readers[key], masked=verify
                )
                artifact = ids.write(path, {"ticket": ticket, "study": result})
            output[key] = artifact[ids.DIGEST]
            print(
                "checked" if verify else "locked",
                key,
                len(artifact["study"]["models"]),
                flush=True,
            )
        if ids.content_hash(method(tag)) != bundle:
            raise ValueError("Procedure changed")
        return ids.write(
            dest / "manifest.json",
            {"method": bundle, "tasks": output, "contract": tag, "reading": plan},
        )[ids.DIGEST]


def restore(folder: Path, signature: str):
    root = folder / "assessment"
    book = ids.read(root / "manifest.json", signature)
    plan = ids.read(root / "method.json", book["method"])
    if ids.content_hash(method(book["contract"])) != plan[ids.DIGEST]:
        raise ValueError("Inconsistent assessment method")
    reading = ids.read(folder / "contracts.json", book["contract"])
    votes = ids.read(folder / "votes.json", reading["votes"])
    if not votes["plan"] == reading["plan"] == book["reading"]:
        raise ValueError("Wrong public reading")
    items = {}
    for k, t in book["tasks"].items():
        r = ids.read(root / k / "assessment.json", t)
        if (
            r["ticket"]["method"] != book["method"]
            or r["ticket"]["key"] != k
            or r["study"]["key"] != k
        ):
            raise ValueError("Wrong assessment")
        items[k] = r["study"]
    return items, reading, votes


def validate_witnesses(root: Path, items: dict, pin: str):
    """Validate an independent numerical replay after decisions have been locked."""
    m = ids.read(root / "manifest.json", pin)
    if (
        m["method"] != ids.content_hash(library.method())
        or m["tasks"].keys() != items.keys()
    ):
        raise ValueError("Numerical method or roster changed")
    counts = {"models": 0, "ports": 0, "starts": 0, "inherited": 0}
    for k, labels in m["tasks"].items():
        old = items[k]["models"]
        if old.keys() != labels.keys():
            raise ValueError("Missing recomputed models")
        origin = sealed_read(root.parent / "assessment" / k / "assessment.json")
        if origin["study"] != items[k]:
            raise ValueError("Inconsistent upstream decision set")
        for slot, digest in labels.items():
            ticket = {
                "method": m["method"],
                "key": k,
                "slot": slot,
                "fit": origin["ticket"]["original"],
            }
            name = ids.content_hash(ticket) + ".json"
            row = ids.read(root / "checks" / name, digest)
            evidence = row["computed"]
            if row["ticket"] != ticket or old[slot]["witness"] != evidence["witness"]:
                raise ValueError("Changed response certificate or evidence")
            counts["models"] += 1
            for field in ("ports", "starts", "inherited"):
                counts[field] += int(evidence[field])
    return counts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "folder", "controls"):
        cli.add_argument(name, type=Path)
    cli.add_argument("plan")
    cli.add_argument("--verify", action="store_true")
    print(audit(**vars(cli.parse_args())))
