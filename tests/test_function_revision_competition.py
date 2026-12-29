"""Argument placement is trained and safe duplicates never buy more starts."""

import json

from scripts.function_revision import competition, screen
from tests.test_function_revision_screen import panel


def test_ordinary_bank_wins_without_borrowing_the_language_slots():
    site, _ = screen.locate(*panel())
    first = competition.nominate(site, screen.LIBRARY)
    assert first["coarse"]["events"] == 3
    assert first["ranked"] and first["ranked"][0]["eligible"]
    assert first["ranked"][0]["mean"] < 1e-4
    lib = competition.allocation(site, first, "library")
    assert lib and all(x["source"] == "library" for x in lib)
    # The same operation and gain-equivalent forms should not spend another fit.
    other = competition.nominate(site, ["2*T", "1/T", "nope"], previous=first["ranked"])
    assert not competition.allocation(site, other, "llm")
    assert other["redundant"]
    json.dumps(first, allow_nan=False)
    base = site.trace.panel.original
    gate = screen.escalation(site, first["ranked"], base, stable=True)
    assert not gate["ask"] and gate["reason"] == "no_repeated_advantage"


def test_independent_failures_and_cap():
    site, _ = screen.locate(*panel())
    pool = competition.nominate(site, ["__import__('os')", "T**2", "sin(T)"])
    assert pool["coarse"]["diagnostics"][0]["status"] == "invalid_operation"
    assert pool["ranked"]
    a = [{"id": i} for i in range(7)]
    b = [{"id": i + 100} for i in range(7)]
    assert competition.late(a, b[:1]) == [b[0], a[3], a[4]]
    assert competition.late(a, b) == b[:3]
    assert competition.late(a, []) == a[3:6]


def test_a_completed_negative_bank_is_distinct_from_an_unscorable_one():
    from types import SimpleNamespace

    import numpy as np

    from scripts.shape_screen.choice import Panel

    u = np.linspace(-1.0, 1.0, 9)
    x = np.tanh(u)
    residual = (3 * x) ** 4 - 4 * (3 * x) ** 2
    panel = Panel(residual, (1,) * 9, u[:, None])
    trace = SimpleNamespace(panel=panel, project=lambda _key, a: a)
    design = np.column_stack((x, x))
    basis = screen._basis(x, x, True)
    site = screen.Site(trace, "y", [{}, {}], design, panel.scores(basis), basis)
    bank = competition.nominate(site, list(screen.LIBRARY))
    assert not bank["ranked"] and competition.negative(bank)
    assert screen.escalation(
        site,
        [],
        panel.original,
        stable=True,
        negative_screen=competition.negative(bank),
    )["ask"]
    assert competition.nominate(site, ["T**4-4*T**2"])["ranked"][0]["eligible"]
    bank["coarse"]["diagnostics"][0]["unidentified"] = 1
    assert not competition.negative(bank)
