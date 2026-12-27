"""Evaluate locked analytic answers. Kept separate from the predictor."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.formal_evaluation import identity as ids

TRUTH = {
    "identity": {"zero", "nonzero"},
    "initial": {"zero", "positive", "negative"},
    "global": {"zero", "nonpositive", "nonnegative", "changes", "unresolved"},
}


def score(matches):
    """Score complete denominators, separating withheld calls and missing labels."""
    n = len(matches)
    off = sum(y == "unresolved" for _, y in matches)
    answered = [x == y for x, y in matches if "unresolved" not in (x, y)]
    return {
        "total": n,
        "ungraded": off,
        "right": sum(answered),
        "wrong": len(answered) - sum(answered),
        "abstain": n - off - len(answered),
    }


def evaluate(choices, answers):
    if not choices or set(choices) != set(answers):
        raise ValueError("Control roster differs")
    fields = {k: [] for k in TRUTH}
    for name, row in choices.items():
        answer = answers[name]
        ids.exact(answer, {"identity", "initial", "global", "reason"})
        if not answer["reason"]:
            raise ValueError("Missing mathematical justification")
        for k, allowed in TRUTH.items():
            if {row["certificate"][k], answer[k]} - allowed:
                raise ValueError("Invalid classification")
            fields[k].append((row["certificate"][k], answer[k]))
    baselines = {}
    for name, field in (
        ("path", "identity"),
        ("point", "initial"),
        ("last", "initial"),
        ("simple", "initial"),
        ("walks", "global"),
    ):
        pairs = []
        flips = 0
        for k, row in choices.items():
            if name == "point":
                estimated = row[name]
            else:
                estimated = row["graph"][name]
                flips += int(estimated != row["transformed_graph"][name])
            if estimated == "mixed":
                estimated = "unresolved"
            if field == "global":
                estimated = {"negative": "nonpositive", "positive": "nonnegative"}.get(
                    estimated, estimated
                )
            pairs.append((estimated, answers[k][field]))
        baselines[name] = score(pairs) | {"field": field, "changed": flips}
    return {
        "methods": {k: score(v) for k, v in fields.items()},
        "baselines": baselines,
        "targets": {k: dict(Counter(a[k] for a in answers.values())) for k in TRUTH},
        "delayed": sum(
            row["point"] == "zero" and answers[k]["identity"] == "nonzero"
            for k, row in choices.items()
        ),
        "reversals": sum(a["global"] == "changes" for a in answers.values()),
    }


def run(folder: Path, predicted: str, key: Path, pin: str):
    # Verify predictions first. No method in the predictor reads the answer key.
    record = ids.read(folder / "predictions.json", predicted)
    answers = ids.read(key, pin)
    ids.exact(answers, {ids.DIGEST, "inputs", "answers"})
    if answers["inputs"] != record["inputs"]:
        raise ValueError("Answers from another panel")
    return ids.write(
        folder / "controls.json",
        {
            "predictions": predicted,
            "key": pin,
            "source": ids.sha(Path(__file__)),
            **evaluate(record["choices"], answers["answers"]),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("predicted")
    p.add_argument("key", type=Path)
    p.add_argument("pin")
    a = p.parse_args()
    print(run(a.folder, a.predicted, a.key, a.pin))
