"""Check logical implication and witness specificity on a finite signed graph space."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from scripts.feedback_paths import audit
from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_selection import evidence
from scripts.process_evidence import study

from . import admission, compiler, questions

# One supplied driver, a focal and a second measured variable, and a hidden one.
# These edges allow parallel, serial, returning and cross-output paths.
EDGES = (
    ("u1", "y1"),
    ("u1", "z1"),
    ("z1", "y1"),
    ("y1", "z1"),
    ("u1", "y2"),
    ("y2", "y1"),
    ("y2", "z1"),
)
ALPHABET = ("absent", "inactive", "mixed", "+", "-")


def topology(states) -> audit.Profile:
    entries = dict(zip(EDGES, states, strict=True))
    if set(entries.values()) - set(ALPHABET):
        raise ValueError("Unknown partial sign")
    edges = {k for k, v in entries.items() if v != "absent"}
    active = {k: v for k, v in entries.items() if v not in ("absent", "inactive")}
    return audit.Profile(("z1",), edges, active, None, [])


def holds(g: audit.Profile, kind: str):
    s = "y1" if kind in questions.LOCAL else "u1"
    t = "y1"
    claim = {"source": s, "target": t, "kind": kind}
    if kind in admission.RETURN | admission.PATH:
        answer = admission.route(g, kind, s, t)
    else:
        answer = evidence.classify(claim, g, None, [], set(), [])
    return answer["status"] == "consistent"


def verify(states):
    g = topology(states)
    keys = set(compiler.ENTAILS).union(*compiler.ENTAILS.values())
    facts = {k for k in keys if holds(g, k)}
    for main, implied in compiler.ENTAILS.items():
        if main in facts and not implied <= facts:
            raise ValueError(f"Inconsistent implication {main} on {states}")

    # An independent cut check includes active and potentially active
    # bypasses. Removing z1 leaves only paths via y2 or the direct edge.
    def bypass(edges):
        return ("u1", "y1") in edges or {("u1", "y2"), ("y2", "y1")} <= set(edges)

    def relay(edges):
        return ("z1", "y1") in edges and (
            ("u1", "z1") in edges or {("u1", "y2"), ("y2", "z1")} <= set(edges)
        )

    if ("hidden_relay" in facts) != relay(g.active):
        raise ValueError("Relay confused with feedback")
    if ("exclusive_relay" in facts) != (relay(g.active) and not bypass(g.declared)):
        raise ValueError("Bypass ambiguity")
    if g.test({"source": "u1", "target": "y1", "kind": "exclusive_relay"})[
        "status"
    ] == "consistent" and bypass(g.active):
        raise ValueError("Active bypass accepted")
    return facts


def exhaust(alphabet=ALPHABET):
    counts = Counter()
    frontier = Counter()
    tried = 0
    for states in product(alphabet, repeat=len(EDGES)):
        facts = verify(states)
        tried += 1
        counts.update(sorted(facts))
        for main, implied in compiler.ENTAILS.items():
            for weaker in sorted(implied):
                if weaker in facts and main not in facts:
                    frontier[f"{weaker} without {main}"] += 1
    if len(frontier) != sum(map(len, compiler.ENTAILS.values())):
        raise ValueError("No counterexample for some converse")
    return {
        "states": tried,
        "edges": [list(e) for e in EDGES],
        "alphabet": list(alphabet),
        "consistent": dict(counts),
        "converse_failures": dict(frontier),
        "implications": sum(map(len, compiler.ENTAILS.values())),
    }


def run(root: Path):
    return ids.write(
        root / "graph_controls.json",
        {
            "source": ids.sha(Path(__file__)),
            "dependencies": study.fingerprint(
                (admission, compiler, audit, evidence, questions)
            ),
            **exhaust(),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    print(run(args.folder))
