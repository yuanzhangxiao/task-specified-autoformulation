"""Conditional scientific evidence from signs, cuts and shared processes.

A missing structure is evidence against the fitted realization of a reading.
The same observations can have other state-space representations.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from math import prod

from .graph import Model, mediation, paths, restore
from .public import Brief

PARENT_SIGNS = "0a853bae68e4c4c54b835bf79c770c18b5bbde742074f52e42fcf73b4fa27645"


@dataclass(frozen=True)
class Profile:
    latent: tuple[str, ...]
    declared: set[tuple[str, str]]
    active: dict[tuple[str, str], str]
    losses: set[str] | None
    details: list[dict]

    @classmethod
    def parent(cls, brief: Brief, entry: dict) -> Profile:
        lookup = {v: k for k, v in brief.keys.items()}
        # Bind the namespaces separately even if an input resembles an internal alias.
        latent = tuple(f"z{i + 1}" for i, _ in enumerate(entry["latent"]))
        lookup.update(zip(entry["latent"], latent, strict=True))
        detailed = [
            r | {"source": lookup[r["source"]], "target": lookup[r["target"]]}
            for r in entry["edges"]
        ]
        active = {
            (e["source"], e["target"]): e["sign"] for e in detailed if e["active"]
        }
        declared = {
            (e["source"], e["target"]) for e in detailed if not e["symbolic_zero"]
        }
        return cls(latent, declared, active, None, detailed)

    @classmethod
    def revised(cls, brief: Brief, trial: dict) -> Profile:
        m = restore(brief, trial["option"]["model"])
        fit = trial["result"]
        if fit["issues"]:
            raise ValueError("Need an eligible equation")
        active = {
            (e["source"], e["target"]): e["sign"] for e in fit["edges"] if e["active"]
        }
        shared = shared_loss(brief, m, fit["theta"], active)
        return cls(m.z, m.edges, active, shared, fit["edges"])

    def loop(self, t: str):
        cycles = paths(set(self.active), t, t)
        signs = []
        for loop in cycles:
            if not set(loop[1:-1]).intersection(self.latent):
                continue
            edges = [self.active[a, b] for a, b in itertools.pairwise(loop)]
            if not set(edges) <= {"+", "-"}:
                value = "variable"
            else:
                value = "-" if prod(-1 if s == "-" else 1 for s in edges) < 0 else "+"
            signs.append({"path": loop, "product": value})
        return signs

    def test(self, item: dict) -> dict:
        """Conservative evidentiary grades, without posterior probabilities."""
        s, t, k = item["source"], item["target"], item["kind"]
        if k in ("increases_rate", "decreases_rate"):
            obs = self.active.get((s, t), "absent")
            expected = "+" if k == "increases_rate" else "-"
            verdict = (
                "consistent"
                if obs == expected
                else (
                    "unresolved"
                    if obs == "mixed" or (obs == "absent" and (s, t) in self.declared)
                    else "conflict"
                )
            )
            return {"status": verdict, "observed": obs}
        if k == "negative_loop":
            signs = self.loop(t)
            if any(x["product"] == "-" for x in signs):
                status = "consistent"
            elif any(x["product"] == "variable" for x in signs) or (
                any(
                    set(p[1:-1]).intersection(self.latent)
                    for p in paths(self.declared, t, t)
                )
                and not signs
            ):
                status = "unresolved"
            else:
                status = "conflict"
            return {"status": status, "loops": signs}
        if k == "shared_loss":
            if self.losses is None:
                return {"status": "unresolved", "reason": "no explicit flow binding"}
            return {
                "status": "consistent" if t in self.losses else "unresolved",
                "explicit_joint_loss": t in self.losses,
            }
        if k == "adaptation":
            return {
                "status": "unresolved",
                "reason": "needs a sustained response comparison",
            }
        if k not in ("hidden_relay", "exclusive_relay"):
            raise ValueError("Unrecognized claim")
        trace = mediation(set(self.active), self.latent, s, t)
        potential = mediation(self.declared, self.latent, s, t)
        exclusive = k == "exclusive_relay"
        if not potential["relay"] or (exclusive and trace["bypass"]):
            status = "conflict"
        elif not trace["relay"] or (exclusive and potential["bypass"]):
            status = "unresolved"
        else:
            status = "consistent"
        return {"status": status, "active_paths": trace, "potential_paths": potential}

    def describe(self, brief: Brief, claims: list[dict]) -> dict:
        live = set(self.active)
        verdicts = [c | self.test(c) for c in claims]
        return {
            "claims": verdicts,
            "counts": {
                s: sum(c["status"] == s for c in verdicts)
                for s in ("consistent", "unresolved", "conflict")
            },
            "latent": self.latent,
            "target_driven": sorted(
                t for t in self.latent if any((s, t) in live for s in brief.y)
            ),
            "hidden_links": sorted(
                (s, t)
                for s, t in live
                if s in self.latent and t in self.latent and s != t
            ),
            "paths": [
                {"from": s, "to": t, **mediation(live, self.latent, s, t)}
                for s, t, _ in brief.clauses()
            ],
            "loops": {t: self.loop(t) for t in brief.y},
            "joint_loss": None if self.losses is None else sorted(self.losses),
            "arrows": self.details,
        }


def shared_loss(brief: Brief, m: Model, p: list[float], active: dict) -> set[str]:
    """Require a tied removal flux with varying target/stock dependencies.

    A negative contribution from the same named process is necessary.
    A negative gain, a signed factor or an unverified scale gives no credit.
    """
    safe = {k for k in brief.y if brief.task.domains[brief.keys[k]] != "unspecified"}
    safe.update(z for z, s in zip(m.z, m.hidden, strict=True) if s == "stock")
    result = set()
    for i, f in enumerate(m.flows):
        if (
            len(f.effects) != 2
            or p[i] <= 0
            or f.shape == "sin"
            or set(f.factors) - safe
            or not all(e.startswith("-") for e in f.effects)
        ):
            continue
        ends = {s[1:] for s in f.effects}
        for y in ends.intersection(brief.y):
            for z in ends.intersection(m.z):
                if {y, z} <= set(f.factors) and (z, y) in active and (y, z) in active:
                    result.add(y)
    return result


def assess(
    brief: Brief,
    fit: dict,
    raw: dict,
    claims: list[dict],
    parent: dict | None,
) -> dict:
    """Keep the primary fixed and expose any better explanation in its band."""
    reviews = {}
    if fit["parent_loss"] is not None:
        if parent is None or parent["parent"] != fit["parent"]:
            raise ValueError("Unsigned parent")
        reviews["parent"] = Profile.parent(brief, parent).describe(brief, claims)
    for code, trial in raw.items():
        if not trial["result"]["issues"]:
            reviews[code] = Profile.revised(brief, trial).describe(brief, claims)
    rows = {}
    for arm, selection in fit["selected"].items():

        def priority(k, s=selection):
            c = reviews[k]["counts"]
            loss = fit["parent_loss"] if k == "parent" else raw[k]["result"]["loss"]
            return c["conflict"], -c["consistent"], k != s["key"], loss, k

        alternative = min(selection["band"], key=priority, default=None)
        rows[arm] = {
            "primary": selection["key"],
            "in_band": alternative,
            "band": selection["band"],
        }
    return {"arms": rows, "models": reviews}
