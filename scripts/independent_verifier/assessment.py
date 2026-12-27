"""Publish paired statistics from the registered and supplementary assessments."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import (
    display,
    link,
    outcomes,
    panel,
    requirements,
    roles,
    sources,
    tables,
    transfer,
    witness,
)


@dataclass
class Assessment:
    s: sources.Records
    original: dict
    graded: dict
    fits: dict
    fresh: dict
    attached: dict
    revised: dict
    supplemented: dict
    comparison: list
    flags: list
    pin: str

    @classmethod
    def load(cls, root: Path, base: Path, pin: str) -> Assessment:
        """Keep the primary equations, transfer probes and matched controls separate."""
        s = sources.assemble(root, base)
        archive = outcomes.panel_score(s)
        main, first = panel.assessment(s, link.ORIGINAL)
        result = panel.compare(s, main, first)
        flags = roles.stable_alternate(main, result)
        new, second = link.retrieve(root, pin)
        new_result = panel.compare(s, new, second)
        comparison = roles.matched(s, (main, first, result), (new, second, new_result))
        if s.specs.keys() != {g["code"] for g in main.values()}:
            raise ValueError("Unmatched formal programs")
        return cls(
            s,
            archive,
            main,
            first,
            result,
            new,
            second,
            new_result,
            comparison,
            flags,
            pin,
        )

    def stats(self) -> dict:
        return {
            "materials": {
                "original": transfer.PRIMARY,
                "fits": sources.FITS,
                "fresh": link.ORIGINAL,
                "linked": self.pin,
                "control_reading": sources.CONTROLS,
                "controls": sources.CONTROL_RUN,
                "reading": requirements.ROSTER,
                "scope": witness.SCOPE,
                "curves": sources.CURVES,
                "behavior": sources.EXTERNAL,
                "validity": sources.VALIDITY,
            },
            "language": tables.mapping(self.s.specs),
            "fixed": self.original,
            "transfer": self.fresh,
            "supplementary": self.supplemented,
            "paired": self.comparison,
            "sensitive": self.flags,
            "original_sensitivity": roles.stable_alternate(self.s.panel, self.original),
            "linked_sensitivity": roles.stable_alternate(
                self.attached, self.supplemented
            ),
            "controls": outcomes.controls_score(self.s.controls),
        }

    def publish(self) -> dict:
        base = self.s.root
        with _lock(base / "tables"):
            rows = tables.exports(
                base / "tables",
                self.s,
                self.original,
                self.fresh,
                self.graded,
                self.fits,
            )
            revised = tables.transfer_tables(
                self.s, self.supplemented, self.attached, self.revised
            )
            additional = {
                "participant": self.comparison,
                "orientation": self.flags,
                "linked_candidates": revised["fresh_candidates"],
                "linked_conditions": revised["conditions"],
                "linked_requirements": list(tables.clauses("linked", self.attached)),
            }
            for key, data in additional.items():
                path = base / "tables" / (key + ".csv")
                tmp = path.with_suffix(".part")
                tmp.write_text(tables.csv_text(data))
                tmp.replace(path)
                rows[key] = len(data)
            summary = self.stats() | {"tables": rows}
            return ids.write(base / "summary.json", summary)

    def details(self) -> dict:
        """Index compact model records separately from the source digests and curves."""
        from . import figures

        def row(r):
            return display.indexes(r) | {"grades": r["modes"]["effects"]["pool"]}

        archive = []
        for k, sheet in self.original["rows"].items():
            meta = self.s.curves[k]
            original = sheet["original"]
            v = self.s.panel[k]
            archive.append(
                row(sheet)
                | {
                    "key": k,
                    "name": self.s.names[k],
                    "system": self.s.design[meta["token"]]["system"],
                    "original": original,
                    "loss": v["models"][original]["loss"],
                    "behavior": sheet["behavior"][original],
                    "grade": v["models"][original]["cases"]["effects"]["grade"],
                }
            )
        fresh = [
            row(x) | {n: x[n] for n in ("system", "name", "condition", "token", "code")}
            for x in self.fresh["rows"].values()
        ]
        with _lock(self.s.root / "charts"):
            blocks = display.inspection(
                self.s,
                self.original,
                self.graded,
                self.fresh,
                self.fits,
                self.flags,
                self.s.root / "charts",
            )
            blocks["linked"] = {
                k: figures.payload(
                    display.fresh_task(
                        self.s, k, self.attached[k], row, self.revised[k], {}
                    )
                )
                for k, row in self.supplemented["rows"].items()
            }
        controls = [
            {
                k: c[k]
                for k in ("pair", "expected", "A", "b", "reason", "role", "property")
            }
            | {
                "modes": {
                    n: {"status": m["status"], "basis": m["basis"]}
                    for n, m in c["methods"].items()
                }
            }
            for c in self.s.controls
        ]
        return {
            "blocks": blocks,
            "primary": sorted(archive, key=lambda x: x["system"]),
            "fresh": sorted(fresh, key=lambda x: x["name"]),
            "readings": {k: display.checked_program(self.s, k) for k in self.s.specs},
            "controls": controls,
            "paired": self.comparison,
            "flags": self.flags,
            "renaming": self.fresh["paired"],
            "protocol": self.stats()["materials"],
            "evaluations": {
                k: x["totals"]
                for k, x in (
                    ("primary", self.original),
                    ("fresh", self.fresh),
                    ("linked", self.supplemented),
                )
            },
            "agreement": self.original["comparison"],
            "common": self.original["common"],
            "cross": self.original["behavior_by_grade"],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("supplement")
    parser.add_argument("--base", type=Path, default=Path("output"))
    args = parser.parse_args()
    test = Assessment.load(args.root, args.base, args.supplement)
    print("Findings", test.publish()[ids.DIGEST])
