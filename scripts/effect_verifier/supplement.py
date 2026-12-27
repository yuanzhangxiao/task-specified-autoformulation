"""Score the separate whole-sentence reader with the original verifier and selector."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.mechanism_effects import cohort

from . import comparison, library, metrics, reader, score, sentences, study


def match(old, new):
    """The original reading is a simultaneous positive control on every realization."""
    if (
        old["original"] != new["original"]
        or old["models"].keys() != new["models"].keys()
    ):
        raise ValueError("Different roster of fitted equations")
    if old["selection"]["effects"] != new["selection"]["reverse"]:
        raise ValueError("The control selector changed")
    for slot, a in old["models"].items():
        b = new["models"][slot]
        if (
            any(
                a[k] != b[k]
                for k in ("earlier", "witness", "loss", "cost", "signature")
            )
            or a["cases"]["effects"] != b["cases"]["reverse"]
        ):
            raise ValueError("The original assessment changed")


def method(assessment, reading):
    return {
        "main": assessment,
        "new": reading,
        "plan": ids.sha(sentences.PLAN),
        "implementation": ids.sha(Path(__file__)),
        "reader": ids.sha(Path(sentences.__file__)),
        "comparison": ids.sha(Path(comparison.__file__)),
    }


def assess(base, folder, reference, assessment, plan, *, verify=False):
    previous, main, _ = study.restore(folder, assessment)
    path = folder / "sentence"
    dest = path / "assessment"
    with _lock(dest):
        pin = sentences.collect(base, path, reference / "prompts.json", plan)
        resolved = ids.read(path / "contracts.json", pin)
        if resolved["previous"] != main["previous"]:
            raise ValueError("Prior obligations differ")
        arms = {"main": resolved["rules"], "reverse": main["arms"]["main"]}
        cases = library.load(base, base / study.SCOPE, base / study.EFFECTS)
        others = study.past(base, cases)
        stamp = ids.write(dest / "method.json", method(assessment, pin))[ids.DIGEST]
        results = {}
        for k in sorted(cases, reverse=verify):
            ticket = {"method": stamp, "task": k}
            calc = cohort.receipt(
                dest / "results",
                ticket,
                lambda key=k: comparison.compare(
                    key, cases[key], arms, others[key], masked=verify
                ),
                verify=verify,
            )
            match(previous[k], calc["computed"])
            results[k] = calc[ids.DIGEST]
            print(k, len(calc["computed"]["models"]), flush=True)
        if stamp != ids.content_hash(method(assessment, pin)):
            raise ValueError("Different bound checker")
        return ids.write(
            dest / "manifest.json", {"method": stamp, "reading": pin, "tasks": results}
        )[ids.DIGEST]


def read(folder, assessment, stamp, previous):
    root = folder / "sentence"
    dest = root / "assessment"
    manifest = ids.read(dest / "manifest.json", stamp)
    tag = manifest["reading"]
    if (
        manifest["method"] != ids.content_hash(method(assessment, tag))
        or previous.keys() != manifest["tasks"].keys()
    ):
        raise ValueError("Wrong sentence experiment")
    result = {}
    for k, token in manifest["tasks"].items():
        ticket = {"method": manifest["method"], "task": k}
        row = ids.read(dest / "results" / (ids.content_hash(ticket) + ".json"), token)
        if row["ticket"] != ticket:
            raise ValueError("Mismatched task")
        result[k] = row["computed"]
        match(previous[k], result[k])
    bound = ids.read(root / "contracts.json", tag)
    return result, bound, ids.read(root / "votes.json", bound["votes"])


def summarize(base, folder, reference, assessment, stamp, sample):
    prev = study.restore(folder, assessment)[0]
    data, bound, votes = read(folder, assessment, stamp, prev)
    roster, labels, _, groups = score.join(base, folder, reference, data, sample)
    controls = metrics.controls(
        bound["controls"],
        ids.read(reference / "prompts.json", reader.CONTROL)["rows"],
        ids.read(reference / "private/answers.json", score.ANSWER)["labels"],
    )
    records = votes["receipts"]
    summary = {
        "assessment": stamp,
        "controls": controls,
        "stats": metrics.summarize(data),
        "panel": metrics.review(data, roster, labels),
        "supplement": {
            s: metrics.total(
                data[k]["models"][name]
                for k, t in groups.items()
                for name, a in t.items()
                if a == s
            )
            for s in ("loss", "hash")
        },
        "changed": metrics.changes_of_support(data),
        "usage": {
            "requests": len(records),
            "tokens": sum(r["tokens"] for r in records.values()),
            "seconds": sum(r["seconds"] for r in records.values()),
            "status": dict(
                Counter(r["status"] for row in votes["rows"] for r in row["ballots"])
            ),
        },
    }
    return ids.write(folder / "sentence" / "score.json", summary)[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "folder", "reference"):
        cli.add_argument(key, type=Path)
    cli.add_argument("assessment")
    cli.add_argument("plan")
    cli.add_argument("sample")
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    tag = assess(a.base, a.folder, a.reference, a.assessment, a.plan, verify=a.verify)
    print(tag, flush=True)
    print(summarize(a.base, a.folder, a.reference, a.assessment, tag, a.sample))
