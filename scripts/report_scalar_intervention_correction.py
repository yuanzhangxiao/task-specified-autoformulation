"""Explain fitting gains by intervention and show where a frozen-scalar edit acts."""

from __future__ import annotations

import argparse
from html import escape
from math import fsum, isclose
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import public_signal_equations as scalar
from autoformalism.research import scalar_input_correction as correction
from autoformalism.research.isolated_contrast_bound import single_active_bounds
from autoformalism.research.isolated_input_nomination import active_on_intervals
from scripts.report_automatic_memory import _equation
from scripts.report_bounded_rehearsal import STYLE, link, number
from scripts.report_intervention_edits import predict as previous_forecast
from scripts.report_isolated_input_revision import term_text
from scripts.report_t2_meal_revision_policy import _table
from scripts.report_witness_nonlinear import _figure
from scripts.run_public_cstr_discovery import inputs, load_rows, metadata
from scripts.run_scalar_intervention_correction import old, paths


def fitting_changes(parent: dict, edit: dict) -> dict:
    """Attribute the change in equal-event mean NMSE to the individual events."""
    if not parent or set(parent) != set(edit):
        raise ValueError("Need paired fitting events")
    changes = {}
    for key in sorted(parent):
        p, e = (v[key]["nmse"] for v in (parent, edit))
        if not key.startswith("train_") or not np.isfinite([p, e]).all():
            raise ValueError("Expected finite training scores")
        changes[key] = {"parent": p, "edited": e, "contribution": (p - e) / len(parent)}
    return changes


def active_events(data: dict, term: dict) -> list[str]:
    """List events with a nonzero product somewhere along the interpolated inputs."""
    pairs = term["inputs"]
    active = []
    for key, row in data.items():
        x = np.column_stack([row["supplied"][k] for k in pairs])
        if active_on_intervals(x, [0, 1], term["centers"]):
            active.append(key)
    return sorted(active)


def audit_previous(folder: Path, data: dict) -> tuple[dict, str]:
    """Use the prior memory edit selected by fitting NMSE for the paired example."""
    fitting = sealed_read(folder / "fitting.json")
    summary = sealed_read(folder / "summary.json")
    if fitting["artifact_sha256"] != summary["fitting"]:
        raise ValueError("Previous fitting and summary receipts differ")
    key = fitting["arms"]["edit-1"]["best_eligible"]
    outcome = fitting["outcomes"][key]
    prev = sealed_read(folder / "fitting-roster.json")
    if (
        prev["artifact_sha256"] != fitting["roster"]
        or prev["edits"][0]["route"] != "memory"
    ):
        raise ValueError("Expected the previous fitting-selected memory route")
    scores = fitting_changes(
        fitting["scalar_fitting"]["events"], outcome["fitting_events"]
    )
    mean_change = fsum(s["contribution"] for s in scores.values())
    if not isclose(
        mean_change,
        fitting["scalar_fitting"]["mean_nmse"] - outcome["fit_nmse"],
        abs_tol=1e-12,
    ):
        raise ValueError("Paired errors do not reproduce the archived mean difference")
    rows = []
    for k, s in scores.items():
        varied = ", ".join(n for n, v in data[k]["supplied"].items() if np.ptp(v))
        rows.append(
            [
                k,
                varied or "Constant inputs",
                number(s["parent"]),
                number(s["edited"]),
                number(s["contribution"]),
            ]
        )
    return scores, _table(
        [
            "Fitting event",
            "Varying inputs",
            "Scalar NMSE",
            "Previous memory edit NMSE",
            "Contribution to mean reduction",
        ],
        rows,
    )


def forecasts(models: dict, data: dict, events: list, target: str) -> list[dict]:
    """Forecast from public inputs and the target value at the first sample."""
    frames = []
    for key in events:
        row = data[key]
        predictions = {}
        for name, model in models.items():
            if "correction" in model:
                y = correction.forecast(model, **inputs(row, target))
            elif "added_input_product" in model:
                y = previous_forecast(model, row, target)
            else:
                y = scalar.forecast(model, **inputs(row, target))
            predictions[name] = y
        frames.append(
            {
                "id": key,
                "time": row["time"],
                "observed": row["targets"][target],
                "predictions": predictions,
            }
        )
    return frames


def support_audit(data, fitting_scores, terms):
    """Bound fitting loss from below using unaffected events."""
    rows = {}
    fit = set(fitting_scores)
    for arm, term in terms.items():
        active = set(active_events(data, term))
        rows[arm] = {
            "fit_active": sorted(fit & active),
            "selection_active": sorted(active - fit),
            "minimum_possible_fit_nmse": fsum(
                fitting_scores[k]["parent"] for k in fit - active
            )
            / len(fit),
        }
    return rows


def held_feed_plot(root, models, data, target, focus, fit_keys, unit):
    other = [
        k
        for k, e in data.items()
        if k not in fit_keys
        and {n for n, v in e["supplied"].items() if np.ptp(v) > 0} == {focus}
    ]
    return _figure(
        root, "feed-only", forecasts(models, data, other, target), target, unit
    )


def render(root: Path, public: Path, previous: Path):
    """Report eligibility, input support and event-level errors."""
    plan, roster, fit, choice, summary = (
        sealed_read(root / f"{k}.json")
        for k in ("plan", "roster", "fitting", "choice", "summary")
    )
    if not (
        plan["train_sha256"] == old.prior._hash(public / "train.json")
        and summary["plan"] == roster["plan"] == plan["artifact_sha256"]
        and summary["roster"] == fit["roster"] == roster["artifact_sha256"]
        and summary["fitting"] == choice["fitting"] == fit["artifact_sha256"]
        and summary["choice"] == choice["artifact_sha256"]
    ):
        raise ValueError("Study receipts or training packet differ")
    data = load_rows(public, "train")
    target, units = metadata(public)
    scores, previous_table = audit_previous(previous, data)
    original = sealed_read(previous / "fitting.json")
    if (
        original["scalar"] != fit["parent"]["model"]
        or target != roster["target"]
        or set(scores) != set(roster["events"])
    ):
        raise ValueError("The paired experiments require identical fitting evidence")
    terms = {k: v["term"] for k, v in roster["families"].items()}
    support = support_audit(data, scores, terms)
    cases = {k: data[k] for k in scores}
    base = fit["parent"]["model"]
    curves = {k: scalar.forecast(base, **inputs(e, target)) for k, e in cases.items()}
    observations = {k: e["targets"][target] for k, e in cases.items()}
    proofs, bounds, rows = {}, {}, []
    for arm, term in terms.items():
        profile = support[arm]
        nom = roster["families"][arm]
        if profile["fit_active"] != nom["active_fitting"] or not isclose(
            profile["minimum_possible_fit_nmse"],
            nom["inactive_nmse_floor"],
            rel_tol=1e-12,
            abs_tol=1e-14,
        ):
            raise ValueError("Forcing support or inactive-event floor differs")
        bounds[arm] = single_active_bounds(
            roster["protections"]["contrast_bounds"],
            set(profile["fit_active"]),
            observations,
            curves,
        )
        proofs[arm] = {}
        for key, outcome in fit["outcomes"].items():
            if key.split("/")[0] != arm:
                continue
            record = sealed_read(root / "fits" / f"{key}.json")
            if record["upstream"] != paths.digest(
                [roster["artifact_sha256"], key, term, outcome["decay"]]
            ):
                raise ValueError("Fit attached to a different term or rate")
            proof = record["result"].get("conflict")
            if proof and proof["status"] == "certified_infeasible":
                proofs[arm][key] = [r["row"] for r in proof["multipliers"]]
        detail = summary["arms"][arm]
        rows.append(
            [
                term_text(term),
                ", ".join(profile["fit_active"]) or "—",
                ", ".join(profile["selection_active"]) or "None",
                number(profile["minimum_possible_fit_nmse"]),
                detail["attempts"],
                len(proofs[arm]),
                detail["eligible"],
            ]
        )
    audit = sealed_write(
        root / "intervention-audit.json",
        {
            "summary": summary["artifact_sha256"],
            "previous_fitting": original["artifact_sha256"],
            "previous_event_losses": scores,
            "support": support,
            "single_active_error_bounds": bounds,
            "conflicting_rows": proofs,
        },
    )
    prior_key = original["arms"]["edit-1"]["best_eligible"]
    prior_roster = sealed_read(previous / "fitting-roster.json")
    prior_receipt = sealed_read(previous / "fits" / f"{prior_key}.json")
    rates = original["outcomes"][prior_key]["rates"]
    if prior_receipt["upstream"] != paths.digest(
        [prior_roster["artifact_sha256"], prior_key, rates, prior_roster["edits"][0]]
    ):
        raise ValueError("Previous plotted model belongs to a different fitting trial")
    prior_model = prior_receipt["result"]["model"]
    models = {"Scalar parent": base, "Previous memory edit": prior_model}
    for arm in terms:
        rep = fit["representatives"].get(arm + "_eligible")
        if rep:
            models[arm] = sealed_read(root / "fits" / f"{rep}.json")["result"]["model"]
    note = (
        "<p>All 36 trials failed during fitting. The curves therefore show the "
        "retained scalar and the earlier jointly refitted memory model.</p>"
        if sum(len(p) for p in proofs.values()) == summary["requests"] == 36
        else "<p>Curves include the fitting-qualified representative of each "
        "new family where available.</p>"
    )
    sections = [
        "<h1>Repairing the reactor model while preserving its feed response</h1>",
        "<h2>What happened to the new corrections?</h2>",
        note,
        _table(
            [
                "Term",
                "Active fitting events",
                "Active separate training events",
                "Best possible fitting NMSE, lower bound",
                "Rates tried",
                "Certified infeasible",
                "Passed fitting",
            ],
            rows,
        ),
        "<p>Each correction can enter the target equation immediately and through "
        "a memory state. The original scalar coefficients remain fixed. "
        "The lower bound assumes perfect forecasts on every active fitting event. "
        "Certificates apply at the sampled decay rates.</p>",
        _table(
            ["Panel", "Selected", "Selection NMSE", "Confirmation NMSE"],
            [
                [
                    name.upper(),
                    d["menus"]["all"]["selected"],
                    number(d["menus"]["all"]["selection_nmse"]),
                    number(
                        summary["confirmation"][name]["panels"][
                            d["menus"]["all"]["selected"]
                        ]["mean_nmse"]
                    ),
                ]
                for name, d in choice["folds"].items()
            ],
        ),
        "<pre>"
        + escape(_equation(base))
        + "\n\nWith P from the table and f the scalar right-hand side,\n"
        "dT/dt = f + a P + z\ndz/dt = -d z + b P,    z(0) = 0</pre>",
        "<h2>Where the interaction forces a forecast error</h2>",
        "<p>A weighted difference of fitting temperatures must reproduce both the "
        "rise and fall seen in the observations. If the new term can change only "
        "one of those trajectories, the inequality sets a temperature limit on "
        "that trajectory for every gain and decay. The values below allow for "
        "numerical tolerance in the fixed scalar forecasts.</p>",
        _table(
            [
                "Family",
                "Event",
                "Time",
                "Scalar (K)",
                "Observed (K)",
                "Required forecast (K)",
                "Minimum absolute error (K)",
            ],
            [
                [
                    arm,
                    b["event"],
                    number(data[b["event"]]["time"][b["index"]]),
                    number(b["baseline"]),
                    number(b["observed"]),
                    b["direction"].replace("_", " ") + " " + number(b["threshold"]),
                    number(b["error_lower_bound"]),
                ]
                for arm, reports in bounds.items()
                for b in reports
                if b["status"] == "single_active_bound"
            ],
        ),
        "<h2>Why was the previous fitting mean lower?</h2>",
        "<p>The last column shows the scalar error minus the previous memory "
        "edit's error, divided by the number of fitting events. Summing it gives "
        "the reduction in the reported fitting mean.</p>",
        previous_table,
        "<h2>The jacket intervention and the combined intervention</h2>",
    ]
    ids = sorted(
        set(support.get("mixed", {}).get("fit_active", []))
        | {max(scores, key=lambda k: scores[k]["contribution"])}
    )
    sections += [
        _figure(
            root,
            "jacket-and-combined",
            forecasts(models, data, ids, target),
            target,
            units[target],
        ),
        "<h2>Feed-temperature interventions outside fitting</h2>",
        held_feed_plot(
            root, models, data, target, roster["focus"], scores, units[target]
        ),
        "<p>Each selection panel has four separate training events. The panels "
        "exchange roles for confirmation. Both were used in earlier development. "
        "Only the public training partition was opened here.</p>",
        "<footer>"
        + " · ".join(
            link(k + ".json", label)
            for k, label in (
                (
                    "intervention-audit",
                    "Paired event errors and infeasibility evidence",
                ),
                ("roster", "Fitting-only nominations"),
                ("summary", "Run results"),
            )
        )
        + "</footer>",
    ]
    (root / "REPORT.html").write_text(
        "<!doctype html><meta charset='utf-8'><meta name='viewport' "
        "content='width=device-width,initial-scale=1'><title>Preserving the scalar "
        f"feed response</title><style>{STYLE}</style><main>"
        + "\n".join(sections)
        + "</main>",
        encoding="utf-8",
    )
    return audit


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "previous"):
        cli.add_argument("--" + name, type=Path, required=True)
    render(**vars(cli.parse_args()))
