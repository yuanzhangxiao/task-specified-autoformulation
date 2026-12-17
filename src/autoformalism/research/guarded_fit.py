"""Bounded protected optimization with training-only intersample checks."""

from __future__ import annotations

from autoformalism.research import fit_protection, interval_domain, response_shape
from autoformalism.research.staged_fit_search import Search


def check(engine: Search, params: dict) -> dict:
    """Run the independent interval check at a retained parameter vector."""
    return interval_domain.audit(
        engine.contract, engine.spec, params, engine.train, engine.substeps
    )


def solve(
    search: fit_protection.ProtectedSearch,
    anchor: dict,
    rare: list[str],
    start: dict,
    *,
    initial: dict | None = None,
) -> dict:
    """Return one charged attempt, allowing one exchange of violated constraints.

    Reuse the reference events, feature weights and caps. Additional samples
    constrain the domain only. A second violation is reported, never clipped.
    """
    engine = search.e
    cuts = (initial or {}).get("witnesses", [])
    history = []
    remaining = search.limit
    current = start
    for turn in range(2):
        solver = search
        if cuts:
            extra = interval_domain.guard_rows(engine.rows, {"witnesses": cuts})
            solver = fit_protection.ProtectedSearch(
                engine, anchor, rare, remaining, extra=extra, shape=search.shape
            )
            solver.caps = search.caps.copy()
            solver.contrasts = search.contrasts
        shot = solver.run(current)
        remaining -= shot["calls"]
        if remaining < 0:
            raise ValueError("Domain correction exceeded search budget")
        params = shot["parameters"]
        audit = check(engine, params) if params is not None else None
        if not audit or not audit["witnesses"] or turn or remaining < 6:
            break
        history.append(shot | {"interval": audit})
        cuts = [*cuts, *audit["witnesses"]]
        current = params
    return shot | {
        "interval": audit,
        "domain_exchanges": history,
        "calls": search.limit - remaining,
        "jacobians": shot["jacobians"] + sum(r["jacobians"] for r in history),
    }


def describe(record: dict, curves: list) -> None:
    """Record shape and domain evidence separately from optimizer termination."""
    report = record["report"]
    report["response_shape"] = response_shape.assess(report, curves)
    reasons = record["interval"]["reasons"]
    if reasons:
        report["reasons"] = sorted(set(report["reasons"] + reasons))
