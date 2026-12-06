"""Render the fitting-only input nomination and its paired training forecasts."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import run_isolated_input_revision as run
from scripts.report_bounded_rehearsal import STYLE, link, number
from scripts.report_t2_meal_revision_policy import _table
from scripts.report_witness_memory_paths import equation
from scripts.report_witness_nonlinear import _figure
from scripts.run_public_cstr_discovery import metadata


def term_text(term):
    (x, y), (a, b) = term["inputs"], term["centers"]
    left = f"({x} - {a:g})"
    return left + ("²" if (x, a) == (y, b) else f"({y} - {b:g})")


def edited_equation(model: dict) -> str:
    """Append the signed fitted gain to its receiving equation."""
    text = equation(model)
    term = model.get("added_input_product")
    if term:
        gain = term["coefficient"]
        lines = text.splitlines()
        i = {"direct": 0, "memory": 1}[term["route"]]
        lines[i] += f" {'+' if gain >= 0 else '-'} {abs(gain):.7g} {term_text(term)}"
        text = "\n".join(lines)
    return text


def _load(root, public):
    plan, roster, fit, choice, s = (
        sealed_read(root / f"{k}.json")
        for k in ("plan", "fitting-roster", "fitting", "choice", "summary")
    )
    if not (
        plan["protocol"] == "isolated-input-revision-1"
        and plan["train_sha256"] == run.prior._hash(public / "train.json")
        and plan["artifact_sha256"] == s["plan"] == roster["plan"] == choice["plan"]
        and roster["artifact_sha256"] == s["roster"] == fit["roster"]
        and fit["artifact_sha256"] == s["fitting"] == choice["fitting"]
        and choice["artifact_sha256"] == s["choice"]
        and s["arms"] == fit["arms"]
        and s["selected_term"] == roster["nomination"]["selected"]
        and s["target"] == fit["target"]
        and s["scale"] == fit["scale"]
    ):
        raise ValueError("Experiment sources or training packet differ")
    for name, fold in choice["folds"].items():
        saved = s["folds"][name]
        if saved["events"] != fold["events"] or any(
            {k: v for k, v in saved[a].items() if k != "confirmation_nmse"} != fold[a]
            for a in ("control", "expanded")
        ):
            raise ValueError("Reported choice differs from the selection receipt")
    return s, roster, fit["scalar"]


def _check_score(actual, expected):
    if not np.isclose(actual, expected, rtol=1e-11, atol=1e-14):
        raise ValueError("Forecast NMSE differs from the saved score")


def _models(root, s, roster, scalar, data):
    target, scale = s["target"], s["scale"]
    models = {"Scalar": scalar}
    for arm, label in (("control", "Unedited"), ("revision", "Edited")):
        info = s["arms"][arm]
        key = info["best_eligible"]
        if key is None:
            continue
        pair = info["outcomes"][key]["rates"]
        src = sealed_read(root / "fits" / f"{key}.json")
        if src["upstream"] != run.paths.digest([roster["artifact_sha256"], arm, pair]):
            raise ValueError("Fitted model belongs to another rate or experiment")
        model = src["result"]["model"]
        for fold in s["folds"].values():
            for phase in ("fitting", "selection"):
                rows = [data[e] for e in fold["events"][phase]]
                actual = run.panel(model, rows, target, scale)[0]["mean_nmse"]
                expected = fold["expanded"]["diagnostics"][key]["mean_nmse"][phase]
                _check_score(actual, expected)
        models[label] = model
    return models


def input_changes(row, inherited, added):
    """Identify events from their full input histories without inspecting responses."""

    def active(term):
        names = term["inputs"]
        x = np.column_stack([row["supplied"][n] for n in names])
        return run.nomination.active_on_intervals(x, [0, 1], term["centers"])

    others_constant = all(
        np.ptp(values) == 0
        for name, values in row["supplied"].items()
        if name not in added["inputs"]
    )
    return others_constant and not active(inherited) and active(added)


def _results(s):
    rates, rows = {}, []
    for arm, info in s["arms"].items():
        rates[arm] = {
            tuple(r["rates"]) for r in info["outcomes"].values() if r["eligible"]
        }
        row = info["outcomes"].get(info["best_eligible"], {})
        rows.append(
            [
                arm,
                info["requests"],
                info["verified"],
                info["eligible"],
                number(row.get("fit_nmse")),
                ", ".join(number(x) for x in row.get("rates", [])),
            ]
        )
    old, new = rates["control"], rates["revision"]
    section = _table(
        [
            "Equation",
            "Rate visits",
            "Verified fits",
            "Fitting-qualified",
            "Lowest qualified NMSE",
            "Feedback, decay",
        ],
        rows,
    )
    section += (
        f"<p>{len(old & new)} pairs had qualifying fits in both arms, "
        f"{len(old - new)} only in the unedited arm and {len(new - old)} only "
        f"in the edited arm. The union contains <strong>{len(old | new)} "
        "distinct rate pairs</strong>. A zero extra gain embeds each old equation "
        "in the larger family. Any unresolved numerical solve stays unresolved.</p>"
    )
    rows = []
    for fold, result in s["folds"].items():
        for arm in ("control", "expanded"):
            decision = result[arm]
            nmse = decision["confirmation_nmse"]
            rows.append(
                [
                    fold,
                    arm,
                    decision["selected"] or "Abstained",
                    len(decision["eligible_revisions"]),
                    number(decision["selection_nmse"]),
                    number(nmse),
                ]
            )
    return section + _table(
        [
            "Rotation",
            "Selection menu",
            "Selected",
            "Promotable revisions",
            "Selection NMSE",
            "Confirmation NMSE",
        ],
        rows,
    )


def gain_section(check: dict, roster: dict, unit: str) -> str:
    """Connect the sign conflict to the fitting events and the fixed incumbent."""
    if (
        check["roster"] != roster["artifact_sha256"]
        or check["term"] != roster["nomination"]["selected"]
        or set(check["fitting_events"]) != set(roster["fitting_events"])
    ):
        raise ValueError("Gain audit refers to different fitting evidence")
    rows = [
        [
            key,
            number(v["best_single_gain"]),
            number(v["mse_before"]),
            number(v["mse_at_nominated_gain"]),
        ]
        for key, v in check["fitting_events"].items()
        if v["best_single_gain"] is not None
    ]
    interval = check["nonworsening_interval"]
    common = (
        "all gains"
        if interval is None
        else f"[{number(interval[0])}, {number(interval[1])}]"
    )
    return (
        "<h2>What if only the new gain changes?</h2>"
        f"<p>At the original rates and coefficients, the nominated gain was "
        f"{number(check['nominated_gain'])}. The table includes every fitting event "
        "sensitive to it. The range of gains preserving or improving the mean "
        f"squared error on every fitting event is <strong>{common}</strong>. "
        "Joint fitting can also change the other coefficients.</p>"
        + _table(
            [
                "Event",
                "Best gain on this event",
                f"Original MSE ({unit}²)",
                f"MSE at nominated gain ({unit}²)",
            ],
            rows,
        )
        + link("gain-transfer.json", "Per-event gain calculations")
    )


def render(root: Path, public: Path):
    s, roster, scalar = _load(root, public)
    target, units = metadata(public)
    if s["target"] != target:
        raise ValueError("Wrong public target")
    data = run.paths.prior.fixed.pilot.load_rows(public, "train")
    models = _models(root, s, roster, scalar, data)
    addition, old = s["selected_term"], roster["old_term"]
    ns = roster["nomination"]
    sections = [
        "<h1>Can one additional input term improve the forecast?</h1>",
        "<p>CSTR-hard · public training events · one added target-equation gain</p>",
        "<h2>Fitting and forecast selection</h2>",
        _results(s),
        "<p>The control menu includes the scalar model and qualifying unedited fits. "
        "The expanded menu adds the qualifying edited fits. Both use the same "
        "rate pairs visited by the unedited continuous search. The new "
        "gain and the other linear coefficients were refitted at every pair.</p>",
        "<h2>Why the algorithm nominated this term</h2>",
        f"<p>The previous forcing {escape(term_text(old))} was zero and its model's "
        "NMSE exceeded the scalar model's on "
        f"{escape(', '.join(ns['events']))}. The algorithm ranked candidate terms "
        "by the reduction in mean NMSE predicted by fitting one common gain on these "
        "events with the previous coefficients fixed.</p>",
        _table(
            [
                "Candidate",
                "Events with active forcing",
                "Projected gain",
                "Projected NMSE reduction",
            ],
            [
                [
                    term_text(c["term"]),
                    ", ".join(c["active_events"]) or "—",
                    number(c["gain"]),
                    number(c["projected_nmse_decrease"]),
                ]
                for c in ns["candidates"]
            ],
        ),
        "<h2>Equations at the lowest fitting NMSE among qualifying rates</h2>",
    ]
    for label, model in models.items():
        sections.append(f"<h3>{label}</h3><pre>{escape(edited_equation(model))}</pre>")
    sections.append("<h2>Forecasts where only the added term's inputs vary</h2>")
    events = {k for k, row in data.items() if input_changes(row, old, addition)}
    for name, ids in [("Fitting", roster["fitting_events"])] + [
        (f"Selection {k}", v["events"]["selection"]) for k, v in s["folds"].items()
    ]:
        frames, rows = [], []
        for key in sorted(events.intersection(ids)):
            row = data[key]
            y = np.asarray(row["targets"][target])
            preds = {
                label: run.forecast(model, row, target)
                for label, model in models.items()
            }
            frames.append(
                {"id": key, "time": row["time"], "observed": y, "predictions": preds}
            )
            signals = {"Observed": y} | preds
            rows.append([key, *[number(np.ptp(x)) for x in signals.values()]])
        if frames:
            sections += [
                f"<h3>{escape(name)} events</h3>",
                _figure(
                    root, name.replace(" ", "-").lower(), frames, target, units[target]
                ),
                _table([f"Event · range ({units[target]})", "Observed", *models], rows),
            ]
    sections.append("<h2>Which earlier successes were lost?</h2>")
    rows = []
    for fold, result in s["folds"].items():
        ids = result["events"]["selection"]
        for arm, entry in s["arms"].items():
            keys = [k for k, v in entry["outcomes"].items() if v["eligible"]]
            if not keys:
                continue
            diag = result["expanded"]["diagnostics"]
            common = set.intersection(
                *[{(e, f) for e, f in diag[k]["lost"] if e in ids} for k in keys]
            )
            grouped = [
                f"{e}: "
                + ", ".join(f.replace("_", " ") for ev, f in sorted(common) if ev == e)
                for e in sorted({e for e, f in common})
            ]
            rows.append([fold, arm, len(keys), "; ".join(grouped) or "—"])
    sections += [
        _table(
            [
                "Rotation",
                "Equation",
                "Fitting-qualified",
                "Selection checks lost by every qualifying fit",
            ],
            rows,
        ),
        "<footer>"
        + "".join(
            link(f"{k}.json", label)
            for k, label in (
                ("fitting-roster", "Nomination"),
                ("fitting", "Fits"),
                ("choice", "Frozen choices"),
                ("summary", "Result"),
            )
        )
        + "</footer>",
    ]
    if (root / "gain-transfer.json").is_file():
        sections.insert(
            -1,
            gain_section(
                sealed_read(root / "gain-transfer.json"), roster, units[target]
            ),
        )
    (root / "REPORT.html").write_text(
        "<!doctype html><meta charset='utf-8'><meta name='viewport' "
        "content='width=device-width,initial-scale=1'><title>Input revision</title>"
        + f"<style>{STYLE}</style><main>"
        + "\n".join(sections)
        + "</main>",
        encoding="utf-8",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for word in ("root", "public"):
        cli.add_argument("--" + word, required=True, type=Path)
    render(**vars(cli.parse_args()))
