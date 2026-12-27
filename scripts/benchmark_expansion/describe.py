"""Write the clause records, their contrasts, the output ranges and the split audit.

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
from collections import Counter
from functools import cache
from pathlib import Path

from autoformalism.benchmarks.expansion import clauses, folds, ranges, release
from autoformalism.benchmarks.expansion.accuracy import Fitting
from autoformalism.benchmarks.expansion.events import training
from autoformalism.benchmarks.expansion.grid import load
from autoformalism.benchmarks.expansion.holdout import development
from autoformalism.benchmarks.expansion.simulate import Run, integrate
from autoformalism.benchmarks.expansion.systems import LAWS, SYSTEMS, System
from scripts.benchmark_expansion import package

SHORT_TIME = {"days": " days", "seconds": " s"}
INTRODUCTION = """# What each clause states, and what training can show

Development record for method and benchmark developers. Do not give it to a learner.

The formal predicate is all that the frozen interface receives. It asks whether a route
exists. Each sentence states more than that. For every condition there are three
separate findings. None replaces another, and there is no combined verdict.

- **Equations.** What to look for in a fitted model. A *route* runs between measured
  quantities. Its *product of effects* is positive or negative as the signs of its links
  multiply. The sign of a link is that of its partial derivative over **all** training
  runs. If it changes there, the route has no single sign and the finding is unclear.
  Do not multiply derivatives of one moment: two links can act at different times, and
  their product is then zero although the route works. Flipping or rescaling a hidden
  state does not change the sign of a route. Report every route on its own. Products of
  routes with different numbers of links have different time units and must not be
  added. For a net sign use the model's own response: change the source, then read the
  output after one stated lag, or integrate it over one stated time.
- **Behaviour.** A contrast compares two or three of the 16 training runs. It gives the
  direction, size (in training SD) and time of an effect; the time is when it first
  comes within 0.01 SD of its extreme. A model that fails a contrast gives a wrong
  response. That refutes the fitted prediction. It does not refute the mechanism, and
  it does not show that the mechanism is absent from the equations. A model that agrees
  is not thereby identified. A label speaks about its one reading and not about the rest
  of the curve. A run without a valid replay is no evidence. Every contrast stands in
  one place, but contrasts share runs, so counts are not independent trials.
- **Unresolved.** What neither can settle.

## How to read the tables

**Stated by the text** is an obligation. It is worded as weakly as the sentence allows.
**Stronger readings** are what a careful reader might add, for example the sign of a
loop, a missing leak or a proportional gain. The text does not ask for them. A model
without them has not broken the sentence. A contrast stands beside a stated condition
only if every usual form of that condition can show the effect with suitable parameters.
Otherwise it stands beside the stronger reading that it needs, or below the tables.

**Old levels.** A contrast is a difference to the undisturbed run. In the data that run
is constant wherever a sentence speaks of an old level. In a model it can drift. The
difference can then return to zero although the output itself stays away from its old
level. Those contrasts are therefore read a second time from the run's own level just
before the change, and both labels are reported.

**Sizes.** The limit of 0.05 SD says which true effects are large enough to be asked
about. A model *agrees* from half to twice the true size, *differs* outside, and *fails*
if the effect is absent, reversed, or both below half of the true one and below 0.05 SD.

**Early readings** (`holds_at_first` in A6, `stage` and `scaling` in A8) use the first
one or two samples after a change. The true differences there are 0.0006 to 0.004 SD,
about as small as the numerical error of 0.001 SD that a forecast may have. Such a
reading gets a label only if the label is the same for every curve within the numerical
error, and is *indeterminate* otherwise. A forecast that states no accuracy counts as
accurate to 0.001 SD. **Even the exact curves then leave `stage` and `scaling` open, so
nobody can earn an agreement there**, and only a clear miss can be shown. An agreement
needs curves that are accurate to 0.000067 SD for `stage` and to 0.00035 SD for
`scaling`. The readings are for clean curves only: with 1% noise each sample already
scatters by 0.01 SD.

**Order of two runs (A1 to A6).** The runs have equal inputs and different measured
starts. Their order cannot reverse in a model with these three properties: the output is
itself the state of an ODE with unique solutions, started at its measured value; every
hidden quantity starts from the shared preparation and does not respond to the output;
and nothing else remembers the start. Both runs then obey the same scalar equation with
the same forcing, and two of its solutions cannot cross. The order also stays in many
models with hidden quantities that do respond. Take the output and all hidden quantities
that both respond to it and act on it. If every effect among them keeps its sign and
every feedback loop among them is positive, the order stays (a monotone system; Kamke's
theorem, see H. L. Smith, *Monotone Dynamical Systems*, 1995). The reversal in the data
contradicts every model of these two classes, whatever its equations. For any other
model, for example one whose output is an algebraic readout, only a simulation can tell.
The converse fails: a negative loop can also keep the order, so a model that does not
reverse may still have one.

**Gradual response (A8).** The second reading over the first cannot decide whether
transmission bypasses incubation. Examples for an input that ramps from 0 to 1 within
one interval and then stays:

| Rates | Ratio | Bypass |
|---|---|---|
| y' = u | 3.0 | direct only |
| y' = u^4 | 6.0 | direct only |
| z' = 10 (u - z), y' = z | 3.4 | none |
| z' = u, y' = z + 0.1 u | 6.1 | yes |
| z' = u, y' = z | 7.0 | none |
| x' = u, z' = x, y' = z | 15.0 | none |

One slow stage gives 7, several in a row give more. A model with a ratio of 9 or above
therefore *differs* and does not *fail*: its incubation is only more gradual.

**Growing effect (A8).** The first effect of extra contact doubles from day 20 to day
60. In a linear time-invariant system it would stay the same, so the response depends on
the time of the change. That does not show that contacts multiply transmission. Take
x' = -0.07 x and y' = 0.1 (u - 1) - (0.1 + x)(y - 0.1) with x(0) = 20 and y(0) = 0.1.
Its input only adds to a rate. Between the same two onsets its first effect grows by
107%, because the background slows the decay.

"""
STATED = (
    "Stated by the text",
    "The least that the equations need",
    "Behaviour in training, with its true value",
)
STRONGER = (
    "Stronger reading, not required",
    "What it adds to the equations",
    "Behaviour in training, with its true value",
)
SILENT = "No response can speak to it alone."
RULES = {  # of a comparison on the grouped halves, fixed before any fit
    "fitting": "every method fits the same events of a half",
    "selection": (
        "inside each half, from its own fitting events, before any forecast of that "
        "half is scored"
    ),
    "undisturbed_run": "fitted in both halves and never scored",
    "error_scale": (
        "population SD of each output over the clean fitting events of that half, "
        "starts included; a different scale for each half"
    ),
    "pooling": (
        "all omitted events of a system together, 8 and 7, with equal weight per "
        "event; then equal weight per system"
    ),
    "contrasts": (
        "complete, same history and start against rest are three separate counts; only "
        "complete ones are the named contrasts"
    ),
}


@cache
def _trained(key: str, law: str = "canonical") -> Run:
    return integrate(SYSTEMS[key], law, training(SYSTEMS[key]))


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
        run = _trained(system.key, law)
        found = clauses.readings(
            system,
            lambda e, k, r=run: r.output(k, e),
            release.training_sd(system, run),
            accuracy=0.0,  # the reference solver is far more accurate than any reading
        )
        for c, reading in zip(clauses.CONTRASTS[system.key], found, strict=True):
            measure, tolerated = clauses.MEASURES[c.measure], reading["tolerated_error"]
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
                    "upper_limit": measure.upper if measure.rule == "between" else "",
                    "informative": clauses.informative(c, reading),
                    "old_level": c.old_level,
                    "own_level_value": reading["own_value"],
                    "own_level_time": reading["own_time_since_change"],
                    "finest_difference_sd": reading["finest_difference"],
                    "agreement_needs_accuracy_sd": tolerated and tolerated / 2,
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
    again = " Also read from the run's own old level." if row["old_level"] else ""
    said = f"{row['shows'][0].upper()}{row['shows'][1:]}"
    return f"`{row['contrast']}`: {said} (**{text}**, {runs}).{again}"


def _condition_table(
    system: System, header: tuple, group: tuple, known: dict
) -> list[str]:
    """One row per condition, with every contrast that belongs to it."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for x in group:
        found = [shown(system, known[system.key, k]) for k in x.contrasts]
        silent = "" if x.kind == "identity" else SILENT
        equations = f"{x.equations[0].upper()}{x.equations[1:]}."
        cells = (f"**{x.kind}.** {x.says}", equations, "<br>".join(found) or silent)
        lines.append("| " + " | ".join(cells) + " |")
    return [*lines, ""]


def clause_sections(rows: list[dict]) -> str:
    """One section per sentence: obligations, stronger readings and open points."""
    known = {(r["system"], r["contrast"]): r for r in rows if r["law"] == "canonical"}
    lines = []
    for system in SYSTEMS.values():
        records = clauses.CLAUSES[system.key]
        for i, c in enumerate(records, 1):
            many = f", sentence {i} of {len(records)}" if len(records) > 1 else ""
            formal = ", ".join(f"`{p}`" for p in clauses.predicate(system, c))
            lines += [
                f"## {system.key} · {system.title}{many}",
                "",
                f"> {system.clause_named[c.sentence]}",
                "",
                f"Formal predicate: {formal}",
                "",
                *_condition_table(system, STATED, c.conditions, known),
                *_condition_table(system, STRONGER, c.stronger, known),
            ]
            if c.beyond:
                extra = [
                    shown(system, known[system.key, k]) for k in c.beyond_contrasts
                ]
                lines += [f"**Not mentioned by the text.** {c.beyond}", "", *extra, ""]
            lines += [f"**Stays open.** {c.unresolved}", ""]
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------- fold audit
def _designs(system: System) -> dict[str, dict[str, list[str]]]:
    """Fitting events of both kinds of halves, under design names."""
    ids = release.opaque_ids(system)
    order = sorted(ids, key=ids.get)
    return {"alternating": folds.alternating(order), "grouped": folds.grouped(system)}


def half_rows(system: System) -> list[dict]:
    """How every half can read every named contrast, with the value in its own SD."""
    ids, run = release.opaque_ids(system), _trained(system.key)
    rows = {
        r["trajectory_id"]: r
        for r in release.event_rows(system, run, training(system), "hard")
    }
    out = []
    for scheme, halves in _designs(system).items():
        for half, fit in halves.items():
            scales = Fitting.from_rows([rows[n] for n in fit]).scales

            def held(event, output, fit=fit):
                return run.output(output, event) if event in fit else None

            for item in folds.readable(system, fit):
                c, value = item.contrast, {}
                if c is not None:
                    value = clauses.readings(system, held, scales, [c], 0.0)[0]
                later = c.options.get("later") if c else None
                out.append(
                    {
                        "system": system.key,
                        "scheme": scheme,
                        "fitted_half": half,
                        "named_contrast": item.named,
                        "status": item.status,
                        "read_as": c.key if c else "",
                        "event": ids[f"train_{c.event}"] if c else "",
                        "control": ids[f"train_{c.control}"] if c else "",
                        "later_event": ids[f"train_{later}"] if later else "",
                        "value": value.get("value", ""),
                        "unit": value.get("unit", ""),
                        "informative": clauses.informative(c, value) if c else "",
                    }
                )
    return out


def split_rows(system: System) -> list[dict]:
    """Audit of both kinds of halves and of the public development test schedule."""
    events, ids = training(system), release.opaque_ids(system)
    order = sorted(ids, key=ids.get)
    rows = release.event_rows(system, _trained(system.key), events, "hard")
    controls = {e.event_id: e.control for e in events if e.control}
    out = []

    def line(scheme, half, found, public, fit):
        named = {
            k: " ".join(public(v) for v in found[k])
            for k in ("start_outside", "command_outside")
        }
        read = Counter(r.status for r in folds.readable(system, fit))
        out.append(
            {
                "system": system.key,
                "scheme": scheme,
                "fitted_half": half,
                "fitting_events": found["fitting_events"],
                "start_levels": found["start_levels"],
                "planned_comparisons_of_15": found["planned_comparisons"],
                "named_contrasts": sum(read.values()),
                "named_complete": read["complete"],
                "named_same_history": read["same history"],
                "named_start_against_rest": read["start against rest"],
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

    for scheme, halves in _designs(system).items():
        for half, fit in halves.items():
            line(scheme, half, folds.audit(rows, fit, controls), ids.get, fit)
    test = [e for e in development(system) if e.split == "test"]
    held = release.event_rows(
        system, integrate(system, "canonical", test), test, "hard"
    )
    whole = folds.audit([*rows, *held], order, controls)
    line("development test schedule", "all 16", whole, lambda e: e, order)
    return out


def public_halves(system: System) -> dict[str, dict[str, list[str]]]:
    """The grouped halves under the event names that a learner packet uses."""
    ids = release.opaque_ids(system)
    return {
        half: {
            "fit": sorted(ids[n] for n in fit),
            "forecast": sorted(ids[n] for n in ids if n not in fit),
        }
        for half, fit in folds.grouped(system).items()
    }


def registration() -> dict:
    """The grouped halves with the rules of a comparison on them, for one packet each.

    The repository holds this record under ``configs/``, so its first commit shows that
    the halves were fixed before a method was fitted on them.
    """
    primary = {c.system: c for c in load() if c.primary}
    halves = {}
    for key, system in SYSTEMS.items():
        packet = package.learner_packet(primary[key], _trained(key), 0)
        halves[key] = {"packet": packet.packet_id, **public_halves(system)}
    scored = sum(len(h[half]["forecast"]) for h in halves.values() for half in "AB")
    return {
        "protocol": folds.PROTOCOL,
        "purpose": "internal comparison on training events; not part of any packet",
        "chosen_from": "input schedules and declared starts only",
        "rules": RULES,
        "scored_events": scored,
        "halves": halves,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    out: Path = parser.parse_args().output
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"use a new output folder: {out}")
    contrasts = [r for s in SYSTEMS.values() for r in contrast_rows(s)]
    _csv(out / "CONTRASTS.csv", contrasts)
    (out / "CLAUSES.md").write_text(INTRODUCTION + clause_sections(contrasts))
    _csv(out / "RANGES.csv", [r for s in SYSTEMS.values() for r in ranges.declared(s)])
    _csv(out / "SPLITS.csv", [r for s in SYSTEMS.values() for r in split_rows(s)])
    by_half = [r for s in SYSTEMS.values() for r in half_rows(s)]
    _csv(out / "HALF_CONTRASTS.csv", by_half)
    text = json.dumps(registration(), indent=1) + "\n"
    (out / "grouped_halves.json").write_text(text)
    if text != folds.REGISTERED.read_text():
        raise SystemExit(f"these are not the registered halves: {folds.REGISTERED}")
    print(f"{len(contrasts)} contrast readings, {len(SYSTEMS)} systems in {out}")


if __name__ == "__main__":
    main()
