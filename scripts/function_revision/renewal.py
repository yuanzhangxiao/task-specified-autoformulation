"""Re-evaluate a possible replacement at the trajectory the fitted library reached."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import competition, field, geometry, screen


def replacement(site: screen.Site, gain: float) -> screen.Site:
    """View the *whole* correction as available to the replacement.

    The old rate gain is g. Removing it changes prediction by -g times
    its sensitivity h, to first order. Move g h to the residual and remove
    h from the refit directions. No additional term can enter this design.
    """
    panel = site.trace.panel
    if panel.refit.shape[1] < 2 or not np.isfinite(gain):
        raise ValueError("Need a gain direction beside the old parameters")
    adjusted = replace(
        panel,
        residual=panel.residual + gain * panel.refit[:, -1],
        refit=panel.refit[:, :-1],
    )
    return replace(site, trace=replace(site.trace, panel=adjusted))


def recheck(t, site: screen.Site, winner: dict):
    """Keep the port and driver scales fixed. Refresh only fitted trajectories."""
    a = winner["addition"]
    p = winner["result"]
    if a["axes"] != site.axes or a["target"] != site.target:
        raise ValueError("Winner belongs to a different location")
    active = {(e["source"], e["target"]) for e in p["edges"] if e["active"]}
    if any((v["name"], site.target) not in active for v in site.axes):
        return {"reason": "inactive_after_fit"}, None
    f = field.build(t.brief, winner["model"], a)
    point = np.asarray(p["theta"])
    tr = geometry.trace(f, t.data, point)
    panel = tr.panel
    levels = np.column_stack([tr.levels(axis) for axis in site.axes])
    basis = screen._basis(*levels.T, site.axes[0] == site.axes[1])
    probes = tr.project(site.target, basis)
    local = screen.Site(
        tr, site.target, site.axes, levels, panel.scores(probes), probes
    )
    old = screen.leftover(panel.residual, panel.refit)
    more = screen.leftover(panel.residual, np.column_stack((panel.refit, probes)))
    gain = float((old @ old - more @ more) / len(panel.sizes))
    report = {
        "at": winner["slot"],
        "increment": local.summary(),
        "distinct_gain": gain,
        "local": screen.compare_all(panel.base(), local.flexible),
    }
    if gain <= screen.margin(float(panel.original.mean())) or not screen.verdict(
        report["local"]
    ):
        return report | {"reason": "no_incremental_evidence"}, None
    offer = replacement(local, float(point[-1]))
    bank = competition.nominate(offer, list(screen.LIBRARY))
    gate = screen.escalation(
        local,
        bank["ranked"],
        panel.original,
        stable=True,
        negative_screen=competition.negative(bank),
    )
    report.update(library=bank, gate=gate, reason=gate["reason"])
    return report, offer if gate["ask"] else None


def reserve(site: screen.Site, bank: dict, prior: list[dict]) -> list[dict]:
    """Do not refit an attempted operation and argument under a rescaled gain."""
    offers = competition.allocation(site, bank, "library")
    seen = [r["addition"]["term"] for r in prior]
    return [r for r in offers if r["addition"]["term"] not in seen]
