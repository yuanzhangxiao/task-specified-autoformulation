"""Shortest structural edits between unrestricted affine scalar equation families."""

from __future__ import annotations

from collections.abc import Sequence

from autoformalism.research.public_signal_equations import Term, _alias_key

_ARITY = {"constant": 0, "level": 1, "contrast": 2, "increment": 1}


def _support(terms: Sequence[Term]) -> tuple[Term, ...]:
    """Check scalar term syntax and give a support reproducible display order."""
    if not isinstance(terms, Sequence) or isinstance(terms, (str, bytes)):
        raise ValueError("Expected a sequence of scalar terms")
    for term in terms:
        if (
            not isinstance(term, Term)
            or not isinstance(term.kind, str)
            or term.kind not in _ARITY
        ):
            raise ValueError("Expected a scalar grammar term")
        if (
            not isinstance(term.channels, tuple)
            or len(term.channels) != _ARITY[term.kind]
            or any(not isinstance(c, str) or not c for c in term.channels)
            or len(set(term.channels)) != len(term.channels)
        ):
            raise ValueError("Invalid channels for scalar grammar term")
    return tuple(sorted(terms, key=lambda t: (t.kind, t.channels)))


def _rank(terms: tuple[Term, ...]) -> int:
    """Exact column rank in the grammar, independent of any measured trajectory."""
    components, other = _alias_key(tuple(dict.fromkeys(terms)))
    return sum(len(c) - 1 for c in components) + len(other)


def _extend(basis: tuple[Term, ...], terms: tuple[Term, ...]) -> tuple[Term, ...]:
    """Keep a basis and extend it to span the additional primitive terms."""
    for term in terms:
        if _rank((*basis, term)) > len(basis):
            basis = (*basis, term)
    return basis


def _display(term: Term) -> dict:
    return {"kind": term.kind, "channels": list(term.channels)}


def minimum_scalar_edits(parent: Sequence[Term], candidate: Sequence[Term]) -> dict:
    """Compute edit distance and a shortest witness for two scalar forecast families.

    Each independent primitive addition or removal costs one. Changing basis
    within a span costs zero. The public grammar must already authorize these
    channels, units and operations; a coefficient is freely fitted per term.
    Named mechanisms, tied coefficients or bounds can invalidate the equivalence.
    Intermediate supports may contain more terms than either endpoint.

    For parent span A and candidate span B, add enough primitives to reach A+B,
    re-express that span in a basis extending B, then delete its surplus terms.
    Any path must add at least dim(A+B)-dim(A) independent directions, since an
    addition can increase the dimension spanned beyond the original parent by at
    most one. Reversing the argument bounds removals by dim(A+B)-dim(B). The
    constructed path attains both bounds without requiring a primitive basis
    for the intersection. Edits are structural; every family can be refitted.
    """
    original = _support(parent)
    desired = _support(candidate)
    a = _extend((), original)
    b = _extend((), desired)
    from_parent = _extend(a, b)
    from_child = _extend(b, a)
    current = original
    operations = []

    def record(kind: str, terms: tuple[Term, ...], term: Term | None = None) -> None:
        nonlocal current
        after = _support(terms)
        if current == after:
            return
        step = {
            "operation": kind,
            "cost": int(kind != "rebase"),
            "before": [_display(t) for t in current],
            "after": [_display(t) for t in after],
        }
        if term is not None:
            step["term"] = _display(term)
        operations.append(step)
        current = after

    record("rebase", a)
    for term in from_parent[len(a) :]:
        record("add", (*current, term), term)
    record("rebase", from_child)
    for term in reversed(from_child[len(b) :]):
        record("remove", tuple(t for t in current if t != term), term)
    record("rebase", desired)

    union_rank = len(from_parent)
    return {
        "parent_rank": len(a),
        "candidate_rank": len(b),
        "union_rank": union_rank,
        "intersection_rank": len(a) + len(b) - union_rank,
        "cost": 2 * union_rank - len(a) - len(b),
        "operations": operations,
    }
