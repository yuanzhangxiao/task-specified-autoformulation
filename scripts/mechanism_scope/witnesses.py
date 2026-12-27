"""Produce explicit stable linear ODEs witnessing open choices in path requirements.

This is an independent logical control. It cannot change an interpretation,
a fit, or a selected model. Every present effect is a nonzero constant.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from scripts.feedback_paths.audit import Profile
from scripts.formal_evaluation import identity as ids

from . import compiler, graph_controls

LETTERS = (-1, 0, 1)
PREDICATES = frozenset(compiler.ENTAILS).union(*compiler.ENTAILS.values())


def edges(v: tuple[int, ...]) -> dict[tuple[str, str], int] | None:
    """Edges of an input, one output and up to two internal coordinates.

    The vector contains the direct effect followed by one triple per state.
    Delete unused coordinates. Require every active coordinate to be driven
    and to affect the output, and at least one external route to the output.
    """
    if not v or len(v) % 3 != 1 or set(v) - set(LETTERS):
        raise ValueError("Expected a signed direct edge and triples")
    out = {("u1", "y1"): v[0]} if v[0] else {}
    for i in range(1, len(v), 3):
        u, y, r = v[i : i + 3]
        if not any((u, y, r)):
            continue
        if not (r and (u or y)):
            return None
        z = f"z{1 + i // 3}"
        out[z, "y1"] = r
        if u:
            out["u1", z] = u
        if y:
            out["y1", z] = y
    return out if any(s == "u1" for s, _ in out) else None


def exact(v: tuple[int, ...]) -> set[str]:
    """Algebraic truth independent of the implementation's graph traversal."""
    triples = [v[i : i + 3] for i in range(1, len(v), 3)]
    mediated = {u * r for u, _, r in triples if u * r}
    paths = mediated | ({v[0]} if v[0] else set())
    loops = {y * r for _, y, r in triples if y * r}
    returns = {r for _, y, r in triples if y * r}
    table = {
        "hidden_relay": bool(mediated),
        "exclusive_relay": bool(mediated) and not v[0],
        "return_loop": bool(loops),
        "increases_rate": v[0] > 0,
        "decreases_rate": v[0] < 0,
        "inhibitory_return": -1 in returns,
        "excitatory_return": 1 in returns,
    }
    for sign, name in ((1, "positive"), (-1, "negative")):
        table.update(
            {
                f"{name}_path": sign in paths,
                f"{name}_loop": sign in loops,
                f"{name}_relay": sign in mediated,
            }
        )
    if set(table) != PREDICATES:
        raise ValueError("Some graph predicates have no algebraic control")
    return {k for k, value in table.items() if value}


def verify(v: tuple[int, ...]):
    """Drop isolated structures and check every literal against the active graph."""
    network = edges(v)
    if not network:
        return None
    latent = tuple(sorted({s for s, _ in network if s.startswith("z")}))
    active = {e: "+" if sign > 0 else "-" for e, sign in network.items()}
    profile = Profile(latent, set(active), active, None, [])
    expected = exact(v)
    if expected != {k for k in PREDICATES if graph_controls.holds(profile, k)}:
        raise ValueError("Path check inconsistent with the linear ODE")
    return expected


def system(v: tuple[int, ...]):
    """Give each state a distinct decay exceeding its off-diagonal row sum."""
    net = edges(v)
    if not net:
        raise ValueError("Missing input or unused coordinate")
    names = ["y1", *sorted({s for s, _ in net if s.startswith("z")})]
    equations = []
    for dst in names:
        rate = 1 + (len(v) - 1) // 3 + (int(dst[1:]) if dst != "y1" else 0)
        line = f"d{dst}/dt = -{rate} {dst}"
        for s, t in sorted(net):
            if t == dst:
                line += (" + " if net[s, t] > 0 else " - ") + s
        equations.append(line)
    return equations


def cases():
    """The order favors the fewest nonzero connections, then the smallest code."""
    ordered = sorted(
        product(LETTERS, repeat=7), key=lambda v: (sum(bool(c) for c in v), v)
    )
    return [(v, p) for v in ordered if (p := verify(v)) is not None]


def possibilities(rows, required, forbidden, query):
    """Satisfiability of a finite, signed set of predicates with and without Q."""
    if (set(required) | set(forbidden) | {query}) - PREDICATES:
        raise ValueError("Unsupported predicate")
    n = Counter()
    example = {}
    for v, facts in rows:
        if not set(required) <= facts or facts.intersection(forbidden):
            continue
        key = "with" if query in facts else "without"
        n[key] += 1
        if key not in example:
            example[key] = {"values": list(v), "equations": system(v)}
    decision = {
        (False, False): "inconsistent",
        (False, True): "required",
        (True, False): "forbidden",
        (True, True): "optional",
    }[n["without"] > 0, n["with"] > 0]
    return {
        "role": decision,
        "with": n["with"],
        "without": n["without"],
        "witness": example,
    }


def check():
    panel = cases()
    scores = {
        base: {
            q: possibilities(panel, {base}, set(), q)
            for q in sorted(PREDICATES)
            if q != base
        }
        for base in sorted(PREDICATES)
    }
    for premise, results in compiler.ENTAILS.items():
        for conclusion in results:
            if (
                scores[premise][conclusion]["role"] != "required"
                or scores[conclusion][premise]["role"] != "optional"
            ):
                raise ValueError("Missing implication or counterexample")
    return {
        "assignments": len(LETTERS) ** 7,
        "retained": len(panel),
        "properties": len(PREDICATES),
        "decisions": scores,
        "status": dict(
            Counter(r["role"] for row in scores.values() for r in row.values())
        ),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    a = cli.parse_args()
    doc = check()
    print(doc["assignments"], doc["retained"], doc["properties"], doc["status"])
    print(
        ids.write(
            a.folder / "witnesses.json", doc | {"source": ids.sha(Path(__file__))}
        )[ids.DIGEST]
    )
