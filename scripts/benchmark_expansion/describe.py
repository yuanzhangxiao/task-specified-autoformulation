"""Write the clause table, its training contrasts and the audit of internal halves.

    python -m scripts.benchmark_expansion.describe --output NEW_FOLDER

Everything is computed from the 16 training events, except one line per system that
counts how many events of the public development test schedule leave the training
range. No withheld consequence and no forecast enters. The files name design events,
so they are for method and benchmark developers, not for a learner.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from autoformalism.benchmarks.expansion import clauses, folds, release
from autoformalism.benchmarks.expansion.events import training
from autoformalism.benchmarks.expansion.holdout import development
from autoformalism.benchmarks.expansion.simulate import integrate
from autoformalism.benchmarks.expansion.systems import LAWS, SYSTEMS, System

SHORT_TIME = {"days": " days", "seconds": " s"}
INTRODUCTION = """# What each clause states, and what training can show

Development record for method and benchmark developers. Do not give it to a learner.

- **Formal predicate** is all that the frozen interface receives. It asks whether a
  route exists.
- **Also stated by the text** lists only what the sentence says. A *route* runs between
  measured quantities, and its *product of effects* multiplies the partial derivatives
  along it, evaluated on the training runs. Renaming, rescaling or flipping a hidden
  state does not change that product. With several routes, report each sign and the
  sign of their sum.
- **Training contrasts** compare two of the 16 training runs. They give the direction,
  size (in training SD) and time of the effect; the time is when it first comes within
  0.01 SD of its extreme. A model that contradicts one is wrong about the response. A
  model that passes is not thereby identified. Contrasts of one system share runs, so
  they are not independent trials.
- **Order of the runs.** The two runs have equal inputs and a shared hidden start.
  Hidden quantities that ignore the output then follow the same path in both. An
  output that is a state started at its measured value obeys one scalar equation with
  one common forcing, and two of its solutions cannot cross. A reversal therefore
  contradicts every model without a link from the output to a hidden quantity, whatever
  its equations.

"""
HEADER = (
    "System",
    "Clause, as in the prompt",
    "Formal predicate",
    "Also stated by the text, with the check on the equations",
    "Training contrast that can contradict a model, with its true value",
    "Must stay unresolved",
)


def _csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ------------------------------------------------------------------ clause contrasts
def contrast_rows(system: System) -> list[dict]:
    """Every contrast under both laws, with its events under both kinds of name."""
    out, ids = [], release.opaque_ids(system)
    for law in LAWS:
        run = integrate(system, law, training(system))
        found = clauses.readings(
            system, lambda e, k, r=run: r.output(k, e), release.training_sd(system, run)
        )
        for c, reading in zip(clauses.CONTRASTS[system.key], found, strict=True):
            measure = clauses.MEASURES[c.measure]
            out.append(
                {
                    "system": system.key,
                    "law": law,
                    "contrast": c.key,
                    "shows": c.shows,
                    "event": ids[f"train_{c.event}"],
                    "control": ids[f"train_{c.control}"],
                    "later_event": ids.get(f"train_{c.options.get('later')}", ""),
                    "event_design": c.event,
                    "control_design": c.control,
                    "output": c.output,
                    "measure": c.measure,
                    "value": reading["value"],
                    "unit": reading["unit"],
                    "time_since_change": reading["time_since_change"],
                    "time_unit": system.time_unit,
                    "rule": measure.rule,
                    "limit": measure.limit,
                    "informative": clauses.informative(c, reading),
                }
            )
    return out


def shown(system: System, row: dict) -> str:
    """One contrast with its size, time and runs, for the table."""
    value, unit = row["value"], SHORT_TIME.get(system.time_unit, " time units")
    text = {
        "SD": f"{value:+.2f} SD" if abs(value) >= 1 else f"{value:+.3f} SD",
        "share": f"{100 * value:.3g}%",
        "ratio": f"{value:.1f}",
        "time": f"after {value:g}{unit}",
    }[row["unit"]].replace("-", "\N{MINUS SIGN}")
    since = row["time_since_change"]
    if since is not None:
        text += f" after {since:g}{unit[:-1] if since == 1 else unit}"
    runs = " and ".join(f"`{row[k]}`" for k in ("event", "later_event") if row[k])
    runs += f" against `{row['control']}`"
    return f"{row['shows'][0].upper()}{row['shows'][1:]} (**{text}**, {runs})."


def clause_table(rows: list[dict]) -> str:
    """One Markdown row per clause, in five columns beside the system's name."""
    known = {(r["system"], r["contrast"]): r for r in rows if r["law"] == "canonical"}
    lines = ["| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    for system in SYSTEMS.values():
        for c in clauses.CLAUSES[system.key]:
            conditions = [
                f"**{x.kind}:** {x.says} Check: {x.equations}." for x in c.conditions
            ]
            keys = dict.fromkeys(k for x in c.conditions for k in x.contrasts)
            seen = [shown(system, known[system.key, k]) for k in keys]
            if c.beyond:
                extra = [
                    shown(system, known[system.key, k]) for k in c.beyond_contrasts
                ]
                seen.append(f"*Not stated by the text:* {c.beyond} " + " ".join(extra))
            cells = [
                f"**{system.key}** {system.title}",
                f"“{system.clause_named[c.sentence]}”",
                "<br>".join(f"`{p}`" for p in clauses.predicate(system, c)),
                "<br>".join(conditions),
                "<br>".join(seen),
                c.unresolved,
            ]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------- fold audit
def split_rows(system: System) -> tuple[list[dict], dict]:
    """Audit of both kinds of halves, and the halves themselves in public names."""
    events, ids = training(system), release.opaque_ids(system)
    order = sorted(ids, key=ids.get)
    run = integrate(system, "canonical", events)
    rows = release.event_rows(system, run, events, "hard")
    controls = {e.event_id: e.control for e in events if e.control}
    designs = {
        "alternating": folds.alternating(order),
        "grouped": folds.grouped(system),
    }
    out = []

    def line(scheme, half, found, public):
        named = {
            k: " ".join(public(v) for v in found[k])
            for k in ("start_outside", "command_outside")
        }
        out.append(
            {
                "system": system.key,
                "scheme": scheme,
                "fitted_half": half,
                "fitting_events": found["fitting_events"],
                "start_levels": found["start_levels"],
                "planned_contrasts_of_15": found["planned_contrasts"],
                "input_pairs": found["input_pairs"],
                "returned_pairs": found["returned_pairs"],
                "disjoint_returned_pairs": found["disjoint_returned_pairs"],
                "start_pairs": found["start_pairs"],
                "whole_factorials": len(found["factorials"]),
                "scored_events": found["omitted_events"],
                "scored_start_outside": len(found["start_outside"]),
                "scored_command_outside": len(found["command_outside"]),
                "events_start_outside": named["start_outside"],
                "events_command_outside": named["command_outside"],
            }
        )

    for scheme, halves in designs.items():
        for half, fit in halves.items():
            line(scheme, half, folds.audit(rows, fit, controls), ids.get)
    test = [e for e in development(system) if e.split == "test"]
    held = release.event_rows(
        system, integrate(system, "canonical", test), test, "hard"
    )
    whole = folds.audit([*rows, *held], order, controls)
    line("development test schedule", "all 16", whole, lambda e: e)
    public = {
        half: {
            "fit": sorted(ids[n] for n in fit),
            "forecast": sorted(ids[n] for n in order if n not in fit),
        }
        for half, fit in designs["grouped"].items()
    }
    return out, public


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    out: Path = parser.parse_args().output
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"use a new output folder: {out}")
    contrasts = [r for s in SYSTEMS.values() for r in contrast_rows(s)]
    _csv(out / "CONTRASTS.csv", contrasts)
    (out / "CLAUSES.md").write_text(INTRODUCTION + clause_table(contrasts))
    audits = {k: split_rows(s) for k, s in SYSTEMS.items()}
    _csv(out / "SPLITS.csv", [r for rows, _ in audits.values() for r in rows])
    halves = {
        "purpose": "optional halves for internal checks; not part of any packet",
        "chosen_from": "input schedules and declared starts only, before any fit",
        "undisturbed_run": "fitted in both halves and never scored",
        "halves": {k: public for k, (_, public) in audits.items()},
    }
    (out / "grouped_halves.json").write_text(json.dumps(halves, indent=1) + "\n")
    print(f"{len(contrasts)} contrast readings, {len(audits)} systems in {out}")


if __name__ == "__main__":
    main()
