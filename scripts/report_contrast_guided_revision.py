"""Replay forecasts and explain the fitting-only sequence of intervention edits."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import independent_input_corrections as corrections
from autoformalism.research import public_signal_equations as scalar
from scripts.report_automatic_memory import _equation
from scripts.report_bounded_rehearsal import STYLE, link, number
from scripts.report_intervention_edits import isolated_events
from scripts.report_t2_meal_revision_policy import _table
from scripts.report_witness_nonlinear import _figure
from scripts.run_public_cstr_discovery import inputs, load_rows, metadata
from scripts.run_scalar_intervention_correction import old


def describe_term(term):
    factors = [
        f"({n} \N{MINUS SIGN} {c:g})"
        for n, c in zip(term["inputs"], term["centers"], strict=True)
    ]
    return (
        factors[0] + "²"
        if len(factors) == 2 and factors[0] == factors[1]
        else " ".join(factors)
    )


def forecast_frames(models: dict, data: dict, events: list, target: str) -> list:
    frames = []
    for key in events:
        if not key.startswith("train_"):
            raise ValueError("Only public training events enter this report")
        e = data[key]
        args = inputs(e, target)
        forecasts = {
            name: (corrections if "corrections" in m else scalar).forecast(m, **args)
            for name, m in models.items()
        }
        frames.append(
            {
                "id": key,
                "time": e["time"],
                "observed": e["targets"][target],
                "predictions": forecasts,
            }
        )
    return frames


def replay_panel(frames, label: str, scale: float, panel: dict) -> dict:
    """Verify each forecast against the NMSE scored by the runner on the same event."""
    stats = {}
    for frame in frames:
        key = frame["id"]
        y, pred = np.asarray(frame["observed"]), frame["predictions"][label]
        nmse = float(np.mean(((pred - y) / scale) ** 2))
        if not np.isclose(nmse, panel["events"][key]["nmse"], rtol=1e-10, atol=1e-13):
            raise ValueError("Reconstructed forecast disagrees with its event score")
        stats[key] = nmse
    return stats


def equation(fitted: dict) -> str:
    """Display all gains in the temperature and memory equations."""
    lines = _equation(fitted).splitlines()
    if "corrections" not in fitted:
        return "\n".join(lines)
    rhs = [lines[0] + " + z", f"dz/dt = -{fitted['decay']:.7g} z"]
    for term in fitted["corrections"]:
        for i, gain in enumerate(("direct_gain", "memory_gain")):
            a = term[gain]
            rhs[i] += f" {'+' if a >= 0 else '-'} {abs(a):.7g} {describe_term(term)}"
    return "\n".join([*rhs, *lines[1:], "z(0) = 0"])


def errors_by_input_direction(frame: dict, signal, reference: float) -> list:
    """Compare forecast RMSE when one input visits both sides of its reference."""
    signal = np.asarray(signal, dtype=float)
    delta = signal - reference
    tol = 64 * np.finfo(float).eps * max(1.0, abs(reference), np.max(np.abs(signal)))
    masks = {"below": delta < -tol, "above": delta > tol}
    if not all(np.any(mask) for mask in masks.values()):
        return []
    y = np.asarray(frame["observed"])
    return [
        [
            frame["id"],
            side,
            int(mask.sum()),
            *(
                number(np.sqrt(np.mean((np.asarray(pred)[mask] - y[mask]) ** 2)))
                for pred in frame["predictions"].values()
            ),
        ]
        for side, mask in masks.items()
    ]


def render(root: Path, public: Path) -> Path:
    """Recompute the reported event errors and display the sealed decisions."""
    plan, roster, fit, choice, summary = (
        sealed_read(root / f"{name}.json")
        for name in ("plan", "roster", "fitting", "choice", "summary")
    )
    if not (
        plan["train_sha256"] == old.prior._hash(public / "train.json")
        and summary["plan"] == roster["plan"] == plan["artifact_sha256"]
        and summary["roster"] == fit["roster"] == roster["artifact_sha256"]
        and summary["fitting"] == choice["fitting"] == fit["artifact_sha256"]
        and summary["choice"] == choice["artifact_sha256"]
    ):
        raise ValueError("Training packet or decision receipts differ")
    data = load_rows(public, "train")
    target, units = metadata(public)
    unit = units[target]
    families, folds = roster["families"], choice["folds"]
    models = {"Scalar": fit["parent"]["model"]}
    keys = {"Scalar": "parent"}
    for arm, family in families.items():
        key = fit["representatives"].get(arm + "_verified")
        if key:
            label = "Mixed + " + " + ".join(
                describe_term(t) for t in family["terms"][1:]
            )
            keys[label] = key
            models[label] = sealed_read(root / "fits" / f"{key}.json")["result"][
                "model"
            ]
    groups = {
        "Fitting": roster["events"],
        **{"Panel " + f.upper(): d["events"]["selection"] for f, d in folds.items()},
    }
    stats, frames = {}, {}
    for group, events in groups.items():
        panel_frames = forecast_frames(models, data, events, target)
        frames.update({x["id"]: x for x in panel_frames})
        stats[group] = {}
        for label, key in keys.items():
            if group == "Fitting":
                panel = (fit["parent"] if key == "parent" else fit["outcomes"][key])[
                    "fitting"
                ]
            else:
                panel = folds[group[-1].lower()]["fixed_comparisons"][key]
            stats[group][label] = replay_panel(
                panel_frames, label, roster["scale"], panel
            )
    sealed_write(
        root / "event-audit.json",
        {"summary": summary["artifact_sha256"], "models": keys, "event_nmse": stats},
    )
    group_table = _table(
        ["Model (best fitting run per tested family)", *groups],
        [
            [label, *(number(np.mean(list(stats[g][label].values()))) for g in groups)]
            for label in models
        ],
    )
    witness = max(
        roster["policy"]["witnesses"], key=lambda w: w.get("error_lower_bound", 0)
    )
    idx, mixed = witness["index"], witness["event"]
    other = [
        k
        for k, v in witness["other_events"].items()
        if v["sufficient_alone_toward_observation"]
    ]
    support_table = _table(
        ["Fitting event", "Measured (K)", *(name + " (K)" for name in models)],
        [
            [
                k,
                number(frames[k]["observed"][idx]),
                *(number(frames[k]["predictions"][m][idx]) for m in models),
            ]
            for k in [*other, mixed]
        ],
    )
    reach = _table(
        [
            "Event",
            "Change needed if this event alone moves (K)",
            "Measured minus scalar (K)",
        ],
        [
            [
                k,
                f"{v['required_delta_if_alone']:+.4f}",
                f"{v['observed_minus_baseline']:+.4f}",
            ]
            for k, v in witness["other_events"].items()
        ],
    )
    chosen = {fold: menu["menus"]["all"]["selected"] for fold, menu in folds.items()}
    panel_table = _table(
        [
            "Selection panel",
            "Selected fit",
            "Rule",
            "Strictly adequate",
            "Confirmation NMSE",
            "Scalar confirmation NMSE",
        ],
        [
            [
                fold.upper(),
                key,
                folds[fold]["menus"]["all"]["reason"].replace("_", " "),
                summary["confirmation"][fold]["chosen_diagnostics"][key]["strict"],
                number(summary["confirmation"][fold]["panels"][key]["mean_nmse"]),
                number(summary["confirmation"][fold]["panels"]["parent"]["mean_nmse"]),
            ]
            for fold, key in chosen.items()
        ],
    )
    support = families[next(iter(families))]["terms"][0]["inputs"]
    (other_name,) = set(support) - {roster["focus"]}
    first_term = families[next(iter(families))]["terms"][0]
    center = first_term["centers"][support.index(other_name)]
    direction_table = _table(
        [
            "Fitting event",
            f"{other_name} relative to {center:g}",
            "Samples",
            *(name + " RMSE (K)" for name in models),
        ],
        [
            row
            for key in groups["Fitting"]
            for row in errors_by_input_direction(
                frames[key], data[key]["supplied"][other_name], center
            )
        ],
    )
    separate = set(frames) - set(roster["events"])
    selections = {
        title: sorted(separate.intersection(isolated_events(data, channel)))
        for title, channel in (("jacket", other_name), ("feed", roster["focus"]))
    }
    panels = [
        (
            "Jacket cooling and the combined intervention used for fitting",
            "fitting",
            [*other, mixed],
        ),
        ("Jacket warming outside fitting", "jacket", selections["jacket"]),
        ("Feed-temperature interventions outside fitting", "feed", selections["feed"]),
    ]
    charts = "".join(
        f"<h3>{escape(title)}</h3>"
        + _figure(root, stem, [frames[k] for k in ids], target, unit)
        for title, stem, ids in panels
    )
    event_table = _table(
        ["Panel", "Event", *models],
        [
            [group, k, *(number(stats[group][m][k]) for m in models)]
            for group, events in groups.items()
            for k in events
        ],
    )
    equations = "".join(
        f"<h3>{escape(label)}</h3><pre>{escape(equation(m))}</pre>"
        for label, m in models.items()
    )
    admissions = _table(
        [
            "Candidate additions to the mixed term",
            "Rates fitted",
            "Feasible fits",
            "Passed fitting admission",
        ],
        [
            [
                " + ".join(describe_term(t) for t in families[a]["terms"][1:]),
                v["attempts"],
                v["verified"],
                v["eligible"],
            ]
            for a, v in summary["arms"].items()
        ],
    )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>Preserving the feed response while repairing jacket cooling</title>
<style>{STYLE}</style>
<main><h1>Preserving the feed response while repairing jacket cooling</h1>
<p>CSTR-hard · Eight public training events for fitting · Two panels of four
other training events, with the roles of selection and confirmation exchanged.</p>
<h2>Where the forecast improved</h2>{group_table}
<p>The squared jacket correction reduced error on all three fitting events where
it changed the temperature. On the eight separate events, six forecasts exactly
matched the scalar and the two jacket-warming forecasts became less accurate.
Only the fitting set contains a combined feed and jacket intervention.</p>
{charts}<h2>A warning visible in fitting alone</h2>
<p>On fitting events where jacket temperature visited both sides of its
reference, this diagnostic groups errors by the current input. It uses the
same complete forecasts, including their past input history. The favorable
whole-event average on 012 conceals a deterioration during warm inputs.
This diagnostic was computed after selection.</p>{direction_table}
<h2>How the algorithm chose the edits</h2>
<p>At time {witness["time"]:.1f}, a mixed-only correction satisfying the signed
temperature difference would force {mixed} to at least {witness["threshold"]:.3f} K.
Its measured temperature was {witness["observed"]:.3f} K. Setting that event to
its measured value for diagnosis gives the following change required of each
other event if the remaining forecasts stay fixed.</p>
{reach}<p>The search kept input terms that can move the necessary events in time
and vanish on feed-only schedules. It fitted the two smallest expansions with
independent immediate and delayed gains. It reserved their combination for a
failure of both smaller families on fitting admission.</p>
{admissions}<p>Actual temperatures at the same instant show how the fit shared
the correction between events.</p>{support_table}
<h2>What the selection rule rewarded</h2>{panel_table}
<p>The original rule rewards repaired shape checks while preserving earlier
passes and keeping mean NMSE within 0.10. The squared jacket edit recovered
cooling excursion, late change and turn magnitude on 010, plus excursion on
014. Six fitting shape checks still failed. The scalar scored better by NMSE
on both separate panels.</p>
<h2>Equations</h2>{equations}<h2>All event errors</h2>{event_table}
<footer>{link("event-audit.json", "Recomputed errors")}
{link("roster.json", "Fitting evidence and candidate terms")}
{link("summary.json", "Decisions")} {link("forecasts.json", "Forecast values")}
</footer></main></html>"""
    path = root / "REPORT.html"
    path.write_text(page)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--public", required=True, type=Path)
    print(render(**vars(p.parse_args())))
