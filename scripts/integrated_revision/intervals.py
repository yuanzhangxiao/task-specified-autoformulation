"""All later episodes of a pair matter for preservation, once for fitting."""

from __future__ import annotations

from functools import cached_property

import numpy as np

from scripts.integration_audit.training import cone

from .evidence import Evidence, _common, _first_difference


class Intervals(Evidence):
    """Retain the original minimal contradiction for the response objective.

    A previously missing input may first matter before another control changes.
    When a graph changes, also protect later segments the old graph could tell
    apart. One distinct-source set per pair and output per segment suffices.
    """

    @cached_property
    def segments(self):
        blocks = []
        names = self.t.brief.keys
        for w in self.pairs:
            a, b = self.t.rows[w.a], self.t.rows[w.b]
            n = _common(a, b)
            u, v = (r["inputs"] | r["auxiliaries"] for r in (a, b))
            change = {
                k: _first_difference(u[names[k]], v[names[k]], n) for k in self.roles
            }
            key = names[w.target]
            gap = abs(np.array(a["targets"][key][:n]) - b["targets"][key][:n])
            used = set()
            for i in np.flatnonzero(gap > 2 * self.radius[w.target]):
                visible = tuple(k for k, t in change.items() if t <= i)
                if visible not in used:
                    blocks.append((w.address(), int(i), visible))
                    used.add(visible)
        return blocks

    def lost(self, before, after):
        prior = {k: cone(before, k) for k in self.groups}
        current = {k: cone(after, k) for k in self.groups}
        return [
            (*address, first)
            for address, first, delta in self.segments
            if not prior[address[0]].isdisjoint(delta)
            and current[address[0]].isdisjoint(delta)
        ]
