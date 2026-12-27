"""Give the verifier each legal question, independently of the language reader.

The hypothetical answers in this diagnostic are never used by the selector.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import integrate
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_construction import replay
from scripts.mechanism_effects import cohort

from . import checks, language, library, sentences, study


def inquiry(m, atom):
    """All three evidence policies, retaining scope and numerical uncertainty."""
    out = {}
    for mode in checks.POLICIES:
        v = checks.assess(m, atom, "required", mode)
        out[mode] = {k: v[k] for k in ("status", "basis", "veto")}
        e = v["positive"].get("effect")
        if e:
            out[mode].update(effect=e)
    return out


def evidence(m, probes):
    """Report the rated question along with the quantities for alternative readings."""
    results = {a.code(): inquiry(m, a) for a in sorted(probes)}
    pairs = []
    for r in m.effects["pairs"]:
        series = r["measurements"]
        pairs.append(
            {
                "source": r["source"],
                "target": r["target"],
                "directions": {key: v["direction"] for key, v in series.items()},
                "ranges": {key: [v["min"], v["max"]] for key, v in series.items()},
                "events": {key: v["event_counts"] for key, v in series.items()},
            }
        )
    return {
        "endpoint": m.effects["endpoint"],
        "max_error": m.effects["max_discrepancy"],
        "questions": results,
        "pairs": pairs,
    }


def method(assessment: str):
    return {
        "source": ids.sha(Path(__file__)),
        "supplement": ids.sha(sentences.PLAN),
        "library": ids.content_hash(library.method()),
        "decision": assessment,
        "language": ids.sha(Path(language.__file__)),
    }


def experiment(item, training, *, masked):
    g = training.group
    case = g.case
    b, rows, d = case.brief, case.rows, case.data
    if masked:
        b, rows = replay.rename(b, rows)
        d = integrate.Data.prepare(b, rows)
    probes = {language.Atom.read(k) for k in language.choices(b.keys)}
    models = {}
    for key in sorted(item["models"], reverse=masked):
        m, _cost = training.archived(key, b, rows, d, probes)
        if library.witness(m) != item["models"][key]["witness"]:
            raise ValueError("Changed scientific evidence")
        models[key] = evidence(m, probes)
    return locks.plain(models)


def run(base, folder, assessment, *, verify=False):
    items = study.restore(folder, assessment)[0]
    cases = library.load(base, base / study.SCOPE, base / study.EFFECTS)
    if cases.keys() != items.keys():
        raise ValueError("Different training sets")
    dest = folder / "sweep"
    with _lock(dest):
        pin = ids.write(dest / "method.json", method(assessment))[ids.DIGEST]
        results = {}
        for k in sorted(cases, reverse=verify):
            ticket = {"method": pin, "key": k}
            if (
                verify
                and not (dest / "runs" / (ids.content_hash(ticket) + ".json")).exists()
            ):
                raise ValueError("Missing decisions to verify")
            r = cohort.receipt(
                dest / "runs",
                ticket,
                lambda key=k: experiment(items[key], cases[key], masked=verify),
                verify=verify,
            )
            results[k] = r[ids.DIGEST]
            print(k, len(r["computed"]), flush=True)
        if ids.content_hash(method(assessment)) != pin:
            raise ValueError("Procedure changed during analysis")
        return ids.write(dest / "manifest.json", {"method": pin, "tasks": results})[
            ids.DIGEST
        ]


def read(folder, assessment, pin, items):
    root = folder / "sweep"
    book = ids.read(root / "manifest.json", pin)
    expected = ids.content_hash(method(assessment))
    if book["method"] != expected or book["tasks"].keys() != items.keys():
        raise ValueError("Different experiment")
    groups = {}
    for k, seal in book["tasks"].items():
        ticket = {"method": expected, "key": k}
        r = ids.read(root / "runs" / (ids.content_hash(ticket) + ".json"), seal)
        if r["ticket"] != ticket or r["computed"].keys() != items[k]["models"].keys():
            raise ValueError("Different mathematical questions")
        groups[k] = r["computed"]
    return groups


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("assessment")
    cli.add_argument("--verify", action="store_true")
    print(run(**vars(cli.parse_args())))
