"""Unblind external text and scientific judgments after both prediction replays."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import diagnostic, external, ledger, propositions, reasons


def language(study: dict, scores: dict) -> tuple[str, str]:
    """Keep the text control paired with the same predictions and reader."""
    if (
        study["predictions"] != scores["predictions"]
        or study["public"] != scores["scope"]
    ):
        raise ValueError("Different reader or predictions")
    return scores["key"], scores["earlier"]


def align(readers: dict, labels: tuple[dict, ...]) -> None:
    """Do not exchange scores between readers or compare incompatible tests."""
    anchors = set()
    for name, wording in zip(ledger.MODES, labels, strict=True):
        target = readers[name]
        anchors.add(language(target, wording))
        target["language"] = wording
    if len(anchors) != 1:
        raise ValueError("Different answer key or prior comparator")


def build(
    studies,
    language_seals,
    root: Path,
    text: str,
    equations: str,
    more: str | None,
    graph: str,
    stable: str,
):
    """Open evaluation inputs only after validating both independent locks."""
    a, b = studies
    data = ledger.build(a, b)
    reasons.attach(data["systems"], studies)
    align(
        data["readers"],
        tuple(
            ids.read(s.src.folder / "wording.json", pin)
            for s, pin in zip(studies, language_seals, strict=True)
        ),
    )
    reading = ids.read(root / "private/reading.json", text)
    data["text_seal"] = text
    data["clauses"] = propositions.panels(data["systems"], reading)
    data["reviews"] = external.join(
        data["systems"], studies, root, text, equations, more
    )
    data["diagnosis"] = diagnostic.assess(data)
    data["graph"] = ids.read(a.src.folder / "graph_controls.json", graph)
    data["witnesses"] = ids.read(a.src.folder / "witnesses.json", stable)
    data["audit_source"] = [
        ids.sha(Path(m))
        for m in (
            __file__,
            external.__file__,
            ledger.__file__,
            propositions.__file__,
            reasons.__file__,
            diagnostic.__file__,
        )
    ]
    return data


def run(args):
    studies = tuple(
        ledger.load(ledger.Study(folder, pins[0], pins[1]))
        for folder, pins in zip(
            (args.first, args.second), (args.paired, args.direct), strict=True
        )
    )
    data = build(
        studies,
        (args.paired[2], args.direct[2]),
        args.reviewer,
        args.reading,
        args.equations,
        args.supplement,
        args.graph,
        args.stable,
    )
    result = ids.write(args.first / "audit.json", data)
    for name in ("claims", "grid"):
        print(
            name,
            [
                (m, data["clauses"][name][m]["role"], data["clauses"][name][m]["n"])
                for m in ledger.MODES
            ],
        )
    print(result["reviews"]["summary"])
    print(result["reviews"]["selected"])
    print(result[ids.DIGEST])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("reviewer", type=Path)
    for m in ledger.MODES:
        p.add_argument(
            "--" + m, nargs=3, metavar=("COMPARISON", "PAIRS", "WORDING"), required=True
        )
    for key in ("reading", "equations", "graph", "stable"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--supplement")
    run(p.parse_args())
