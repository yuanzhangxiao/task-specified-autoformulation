"""Exhaustively check small systems against a separate reachability algorithm."""

from itertools import permutations, product

from scripts.feedback_paths.audit import Profile
from scripts.hypothesis_selection.evidence import classify


def reachable(edges, removed):
    """Close reachable nodes iteratively. No enumeration of simple paths."""
    seen = {"u1"}
    while True:
        add = {b for a, b in edges if a in seen and b not in removed} - seen
        if not add:
            return "y1" in seen
        seen |= add


def evaluate(active, hidden, key):
    return classify(
        {"source": "u1", "target": "y1", "kind": key},
        Profile(hidden, set(active), active, None, []),
        None,
        [],
        set(),
        [],
    )


def test_all_graphs_with_two_measured_and_up_to_two_hidden_states():
    # No self-loops are needed to test transport between distinct endpoints.
    checked = 0
    for hidden in (("z1",), ("z1", "z2")):
        states = ("y1", "y2", *hidden)
        possible = [(a, b) for a in ("u1", *states) for b in states if a != b]
        for mask in range(2 ** len(possible)):
            edges = {e: "+" for j, e in enumerate(possible) if mask & (1 << j)}
            verdict = evaluate(edges, hidden, "exclusive_relay")
            bypass = reachable(edges, set(hidden))
            assert verdict["veto"] == bypass
            expected = reachable(edges, set()) and not bypass
            assert expected == (verdict["status"] == "consistent")
            checked += 1
    assert checked == 2**9 + 2**16


def test_signed_simple_witnesses_even_with_cycles_and_opposing_direct_terms():
    # Independent oracle by permutations, including one hidden / one other output.
    # Each allowed edge can be absent, increasing or decreasing.
    states = ("y1", "y2", "z1")
    options = [(a, b) for a in ("u1", *states) for b in states if a != b]
    paths = [
        ("u1", "z1", "y1"),
        *(("u1", *p, "y1") for p in permutations(("y2", "z1"))),
    ]
    checked = 0
    for values in product(("", "+", "-"), repeat=len(options)):
        active = {e: s for e, s in zip(options, values, strict=True) if s}
        signs = set()
        for p in paths:
            seq = [active.get((p[i], p[i + 1])) for i in range(len(p) - 1)]
            if None not in seq:
                signs.add("-" if seq.count("-") % 2 else "+")
        for kind, wanted in (("positive_relay", "+"), ("negative_relay", "-")):
            match = evaluate(active, ("z1",), kind)
            assert (match["status"] == "consistent") == (wanted in signs)
        checked += 1
    assert checked == 3**9
