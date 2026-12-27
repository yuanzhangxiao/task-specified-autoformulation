"""Authenticate a fixed training cohort and independently recompute the interventions.

The experiment adapter knows artifact paths and anonymous keys. The verifier
only receives channel roles, a compiled graph, fitted parameters and schedules.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import audit, fit, integrate
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_construction import replay
from scripts.mechanism_effects import cohort, evidence, partition, questions, stability
from scripts.process_evidence import determine, study

from . import checks, pipeline

PIN_NAMES = ("all", "paths", "precise")


def stripped(record):
    """The earlier decomposition stored full traces for a subset of models."""
    if "rows" not in record:
        return record
    return record | {
        "rows": [
            {k: v for k, v in row.items() if k != "series"} for row in record["rows"]
        ]
    }


def identity(profile):
    """Keep the real signs and shared removals, dropping long edge diagnostics."""
    return {
        "latent": list(profile.latent),
        "edges": sorted(profile.declared),
        "active": sorted((a, b, s) for (a, b), s in profile.active.items()),
        "shared": sorted(profile.losses) if profile.losses is not None else None,
    }


def witness(m: checks.Model):
    return ids.content_hash(
        locks.plain(
            {
                "profile": identity(m.profile),
                "effects": m.effects,
                "parts": stripped(m.parts),
                "safe": sorted(m.safe),
            }
        )
    )


@dataclass(frozen=True)
class Training:
    group: cohort.Panel
    parent: audit.Profile
    observed: dict
    decomposed: dict

    def archived(self, key, b, rows, data, probes):
        """Build the identical checker inputs without repeating the numerical solve."""
        stats = self.observed[key]
        effects = {
            k: stats[k]
            for k in (
                "endpoint",
                "starts",
                "samples",
                "states",
                "hidden",
                "training",
                "steps",
                "max_discrepancy",
                "orthant",
                "pairs",
            )
        }
        parts = self.decomposed[key]
        if key == "parent":
            return checks.Model(self.parent, None, [], set(), {}, effects, parts), ()
        return pipeline.assemble(
            b, rows, data, self.group.fits[key], probes, (effects, parts)
        )

    def independent(self, key, b, rows, data):
        """Apply the standalone interface to anonymous fitted equations."""
        if key == "parent":
            system, region, _ = self.group.build(key)
            loss = self.group.old["models"][key]["process"]["loss"]
            obs, parts = pipeline._responses(system, region, data, loss)
            return checks.Model(self.parent, None, [], set(), {}, obs, parts), ()
        return pipeline.assemble(b, rows, data, self.group.fits[key], set())

    def compare(self, key, b, rows, data):
        m, cost = self.independent(key, b, rows, data)
        raw = self.group.case
        earlier, expected = self.archived(key, raw.brief, raw.rows, raw.data, set())
        for field in ("effects", "parts", "profile", "safe"):
            if field == "effects":
                x, y = m.effects, earlier.effects
            elif field == "parts":
                x, y = stripped(m.parts), stripped(earlier.parts)
            elif field == "profile":
                x, y = identity(m.profile), identity(earlier.profile)
            else:
                x, y = m.safe, earlier.safe
            if x != y:
                raise ValueError(f"Changed {field} in {key}")
        if tuple(cost) != tuple(expected):
            raise ValueError("Changed cost")
        return {
            "witness": witness(m),
            "ports": len(m.effects["pairs"]),
            "starts": m.effects["starts"],
            "inherited": key == "parent",
        }


def sources():
    pins = evidence.pins()
    return {n: pins[n] for n in PIN_NAMES} | {"parent": audit.PARENT_SIGNS}


def load(base: Path, archive: Path, effects: Path) -> dict[str, Training]:
    """Load training fits and signs. No reviewer verdicts."""
    pins = sources()
    groups = cohort.load(base, archive)
    main = cohort.read(effects / "study", pins["all"], groups)
    parts = partition.load(effects / "routes", pins["all"], pins["paths"], groups)
    exact = stability.read(effects / "stability", pins["paths"], pins["precise"], parts)
    path = next(iter(groups.values())).src.original.replay / "edges.json"
    parents = ids.read(path, pins["parent"])["tasks"]
    out = {}
    for k, g in groups.items():
        p = audit.Profile.parent(g.case.brief, parents[k])
        final = {slot: exact.get((k, slot), r) for slot, r in parts[k].items()}
        if any(q["status"] != "computed" for q in main[k].values()):
            raise ValueError("No measurements for a member of the fixed study")
        if set(main[k]) != set(final):
            raise ValueError("Missing or additional fitted realization")
        out[k] = Training(g, p, main[k], final)
    return out


def method():
    """Seal code and numerical parents before requesting any checks."""
    return {
        "sources": sources(),
        "study": ids.content_hash(cohort.plan()),
        "code": study.fingerprint(
            (
                audit,
                checks,
                pipeline,
                integrate,
                fit,
                replay,
                determine,
                questions,
                cohort,
                partition,
                stability,
            )
        ),
        "adapter": ids.sha(Path(__file__)),
    }


def verify(base, archive, effects, folder, *, repeat=False):
    """Recalculate all responses in a neutral namespace, one receipt per model."""
    records = load(base, archive, effects)
    with _lock(folder):
        pin = ids.write(folder / "method.json", method())[ids.DIGEST]
        cases = {}
        for k in sorted(records, reverse=repeat):
            training = records[k]
            g = training.group
            b, rows = replay.rename(g.case.brief, g.case.rows)
            data = integrate.Data.prepare(b, rows)
            cases[k] = {}
            for s in sorted(training.observed, reverse=repeat):
                ticket = {"method": pin, "key": k, "slot": s, "fit": g.old[ids.DIGEST]}
                result = cohort.receipt(
                    folder / "checks",
                    ticket,
                    lambda t=s,
                    bundle=training,
                    brief=b,
                    r=rows,
                    d=data: bundle.compare(t, brief, r, d),
                    verify=repeat,
                )
                cases[k][s] = result[ids.DIGEST]
            print(k, len(cases[k]), flush=True)
        if pin != ids.content_hash(method()):
            raise ValueError("Method changed during the run")
        return ids.write(folder / "manifest.json", {"method": pin, "tasks": cases})[
            ids.DIGEST
        ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "archive", "effects", "folder"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--repeat", action="store_true")
    print(verify(**vars(cli.parse_args())))
