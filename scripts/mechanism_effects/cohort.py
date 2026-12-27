"""Reproduce fixed training fits and expose mathematical consequences by port.

No system name, scientific judgment, validation result or downstream forecast
can choose a pair or determine how that pair is tested.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.feedback_paths import graph, integrate
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import flow_solve, release
from scripts.joint_construction import training
from scripts.mechanism_scope import paired, reading, refit, review
from scripts.process_evidence import consequences, coordinates, optimize, study
from scripts.route_replay import api, edges

from . import (
    certificates,
    directions,
    linear,
    measure,
    predict,
    system,
    variations,
    walks,
)


def plan():
    sources = study.fingerprint(
        (
            certificates,
            directions,
            linear,
            measure,
            system,
            variations,
            walks,
            graph,
            integrate,
            flow_solve,
            coordinates,
            consequences,
            optimize,
            study,
            api,
            edges,
            review,
            paired,
            ids,
        )
    )
    return {
        "method": ids.sha(predict.PLAN),
        "matched": refit.MATCHED,
        "cohort": paired.ORIGINAL,
        "earlier": review.PRIOR,
        "nomination": reading.PUBLIC_NOMINATIONS,
        "sources": sources,
        "procedure": ids.sha(Path(__file__)),
        "training_only": True,
        "runtime": _runtime(),
    }


@dataclass(frozen=True)
class Panel:
    case: study.Case
    old: dict
    fits: dict
    src: training.Sources
    labels: dict

    def build(self, slot: str):
        """Bind a training realization without parsing printed equations."""
        b, data = self.case.brief, self.case.data
        if slot == "parent":
            path = self.src.original.replay / "parents" / self.case.key
            parent = api.load_parent(path, self.old["parent"])
            compiled = (
                self.src.original.pilot
                / "tasks"
                / self.case.key
                / "fit/compiled/packet"
            )
            text, rows = release.packet(compiled)
            if ids.content_hash([text, rows]) != parent["public"]:
                raise ValueError("Changed parent training packet")
            sys = system.inherited(b, data, parent, rows)
            return sys, None, {"family": "inherited", "signature": self.old["parent"]}
        row = self.fits[slot]
        opt = row["option"]
        theta = row["result"]["theta"]
        sys = system.fitted(b, data.mesh, row)
        if "model" in opt:
            m = graph.restore(b, opt["model"])
            bound = directions.field_bounds(b, data.mesh, m, theta)
            info = {"family": "differential", "signature": m.key}
        else:
            link = coordinates.Link.restore(b, opt["readout"])
            bound = directions.observation_bounds(b, link, theta)
            check = consequences.inspect(b, data.info, row, self.case.rows)
            info = {
                "family": "readout",
                "signature": ids.content_hash(opt["readout"]),
                **check,
            }
        return sys, bound, info

    def test(self, slot: str):
        sys, bound, info = self.build(slot)
        loss = self.old["models"][slot]["process"]["loss"]
        try:
            pair = measure.checked(sys, self.case.data, loss)
        except ArithmeticError as exc:
            return {**info, "status": "unresolved", "reason": str(exc)}
        return {**info, "status": "computed", **measure.report(sys, pair, bound)}


def load(base: Path, archive: Path):
    """Check roster and all training receipts by prior external commitments."""
    src = training.Sources.at(base, archive)
    cases = study.enroll(base, base / reading.SOURCES, reading.PUBLIC_NOMINATIONS)
    fits = study.load_fits(archive, cases, refit.MATCHED, reading.PUBLIC_NOMINATIONS)
    original = paired.index(archive / "review", paired.ORIGINAL)[0]["tasks"]
    if cases.keys() != original.keys():
        raise ValueError("Incomplete panel")
    out = {}
    for k, case in cases.items():
        old = review.restored(archive, k)
        book = case.records | fits[k][1]
        eligible = {name for name, row in book.items() if not row["result"]["issues"]}
        if not (
            set(original[k]) <= old["models"].keys()
            and old["models"].keys() == eligible | {"parent"}
            and not case.records.keys() & fits[k][1].keys()
            and case.data.info == old["settings"]
            and case.key == old["key"]
        ):
            raise ValueError("Inconsistent roster, eligibility, or units")
        out[k] = Panel(case, old, book, src, original[k])
    return out


def receipt(folder: Path, ticket: dict, fn, *, verify=False):
    """One immutable checkpoint per system and parameter realization."""
    path = folder / (ids.content_hash(ticket) + ".json")
    if path.is_symlink():
        raise ValueError("Linked receipt")
    if path.exists() and not verify:
        r = sealed_read(path)
        if r.get("ticket") != ticket or set(r) != {"ticket", "computed", ids.DIGEST}:
            raise ValueError("Changed effect receipt")
        return r
    return ids.write(path, {"ticket": ticket, "computed": fn()})


def run(base: Path, archive: Path, folder: Path, *, verify=False, panel_only=False):
    roster = load(base, archive)
    with _lock(folder):
        pin = ids.write(folder / "method.json", plan())[ids.DIGEST]
        manifest = {}
        for k in sorted(roster, reverse=verify):
            group = roster[k]
            slots = group.labels if panel_only else group.old["models"]
            results = {}
            for slot in sorted(slots, reverse=verify):
                ticket = {
                    "plan": pin,
                    "case": k,
                    "slot": slot,
                    "study": group.old[ids.DIGEST],
                    "data": group.case.binding,
                }
                record = receipt(
                    folder / "receipts",
                    ticket,
                    lambda s=slot, g=group: g.test(s),
                    verify=verify,
                )
                results[slot] = record[ids.DIGEST]
            print(k, len(results), flush=True)
            manifest[k] = results
        if pin != ids.content_hash(plan()):
            raise ValueError("Study implementation changed")
        name = "panel.json" if panel_only else "all.json"
        return ids.write(
            folder / name, {"plan": pin, "tasks": manifest, "panel": panel_only}
        )


def read(folder: Path, pin: str, roster):
    m = ids.read(folder / "all.json", pin)
    if (
        m["plan"] != ids.content_hash(plan())
        or m["panel"]
        or m["tasks"].keys() != roster.keys()
    ):
        raise ValueError("Unexpected implementation or panel")
    out = {}
    for k, group in roster.items():
        if group.old["models"].keys() != m["tasks"][k].keys():
            raise ValueError("Incomplete fitted roster")
        out[k] = {}
        for slot, digest in m["tasks"][k].items():
            ticket = {
                "plan": m["plan"],
                "case": k,
                "slot": slot,
                "study": group.old[ids.DIGEST],
                "data": group.case.binding,
            }
            path = folder / "receipts" / (ids.content_hash(ticket) + ".json")
            r = ids.read(path, digest)
            if r["ticket"] != ticket:
                raise ValueError("Misaligned receipt")
            out[k][slot] = r["computed"]
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--panel-only", action="store_true")
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    print(
        run(a.base, a.archive, a.folder, verify=a.verify, panel_only=a.panel_only)[
            ids.DIGEST
        ]
    )
