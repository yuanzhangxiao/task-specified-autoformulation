"""Audit whether the revised insulin model reproduces a dip in held-out events."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import t2_insulin_undershoot_fits as engine
from scripts import validate_t2_insulin_undershoot as validation
from scripts.report_t2_meal_revision_policy import _number, _table
from scripts.validate_t2_meal_revision_candidate import EVENTS

ARMS = ("parent", "revised")
WITNESSES = ("train_009", "train_011")
METRICS = (
    ("nmse", "Three-target trajectory NMSE", 5),
    ("fasting_mae", "Fasting insulin MAE (pmol/L)", 2),
    ("peak_time_mae_min", "Peak timing MAE (min)", 2),
    ("rise_mae", "Peak rise MAE (pmol/L)", 2),
    ("late_change_mae", "Final-hour insulin change MAE (pmol/L)", 2),
    ("observed_nadir_mae", "Insulin MAE at observed minimum (pmol/L)", 2),
    ("undershoot_depth_mae", "Dip depth MAE (pmol/L)", 2),
)


def paired_dips(rows: dict, arm: str) -> dict:
    """Summarize threshold crossings and absolute errors on matched events."""
    values = [r[arm] for r in rows.values()]
    if not values:
        return {"events": 0}
    return {
        "events": len(values),
        "observed_dips": sum(
            d["observed_depth"] > validation.THRESHOLD for d in values
        ),
        "captured": sum(d["captured"] for d in values),
        "false_positives": sum(d["false_positive"] for d in values),
        "observed_nadir_mae": float(
            np.mean([abs(d["error_at_observed_nadir"]) for d in values])
        ),
        "undershoot_depth_mae": float(
            np.mean([abs(d["predicted_depth"] - d["observed_depth"]) for d in values])
        ),
    }


def selection_table(choices: dict, summary: dict) -> str:
    """Display only assessment results obtained after the gain choices were frozen."""
    if summary["choices_sha256"] != choices["artifact_sha256"]:
        raise ValueError("Gain selection and assessment receipts differ")
    rows = []
    for key, name in (
        ("gain_zero", "Fixed basal"),
        ("nmse", "Select gain by whole-trajectory NMSE"),
        ("observed_nadir_mae", "Select gain by error at measured insulin minimum"),
    ):
        m = summary["policies"][key]["metrics"]
        gains = [ep["gain"][key] for ep in choices["episodes"].values()]
        rows.append(
            [
                name,
                ", ".join("—" if k is None else f"{k:g}" for k in gains),
                f"{m['captured']}/{m['observed_dips']}",
                m["false_positives"],
                _number(m["observed_nadir_mae"]),
                _number(m["nmse"], 5),
                _number(m["peak_time_mae_min"]),
                _number(m["late_change_mae"]),
            ]
        )
    return _table(
        [
            "Gain selection",
            "Gain in each rotation",
            "Dips captured",
            "False positives",
            "Error at observed minimum (pmol/L)",
            "Whole NMSE",
            "Peak timing error (min)",
            "Final-hour change error (pmol/L)",
        ],
        rows,
    )


def internal_replay(root: Path, choices: dict, gain_choices: dict) -> tuple[dict, dict]:
    """Replay held-out events at the fitted and zero suppression gains."""
    evidence, examples = {}, {}
    train = engine.load_rows()
    for episode in choices["episodes"]:
        panel = sealed_read(root / "panels" / (episode["panel"] + ".json"))
        if panel["artifact_sha256"] != choices["panels"][episode["panel"]]:
            raise ValueError("Different fitted panel from the recorded selection")
        if set(episode["fit_ids"] + episode["selection_ids"]) & set(
            episode["assessment_ids"]
        ):
            raise ValueError("Assessment event appeared in fitting or selection")
        traces, endpoints = {}, {}
        for arm in ARMS:
            fit = episode["arms"][arm]["fit"]
            if fit is None:
                break
            receipt = sealed_read(root / "fits" / episode["panel"] / (fit + ".json"))
            curves = sealed_read(root / "curves" / episode["episode"] / (arm + ".json"))
            if (
                curves["choices_sha256"] != choices["artifact_sha256"]
                or curves["fit"] != fit
                or receipt["artifact_sha256"] != panel["fit_digests"][fit]
            ):
                raise ValueError("Unpaired internal curves or selected fit")
            endpoints[arm] = receipt["endpoint"]
            traces[arm] = curves["events"]
        if set(traces) != set(ARMS):
            continue
        revised = endpoints["revised"]
        level = revised["basal_level"]
        if endpoints["parent"]["basal_level"] != level:
            raise ValueError(
                "Internal forecasts require the same calibrated fasting level"
            )
        switched_off = revised | {
            "parameters": revised["parameters"] | {"suppression_gain": 0.0}
        }
        for key in episode["assessment_ids"]:
            if any(key not in traces[a] for a in ARMS):
                continue
            p, r = (traces[a][key] for a in ARMS)
            if (
                key in evidence
                or p["observed"] != r["observed"]
                or p["time"] != r["time"]
            ):
                raise ValueError("Unpaired held-out observations")
            row = train[key]
            accessible = row | {
                "targets": {k: [row["targets"][k][0]] for k in ("Gp", "I")}
            }
            off = engine.predict(switched_off, accessible)
            entry = {}
            for arm, pred in (
                ("parent", p["predicted"]),
                ("revised", r["predicted"]),
                ("off", off),
            ):
                entry[arm] = validation.undershoot(
                    r["time"], r["observed"]["I"], pred["I"], level
                )
            evidence[key] = entry
            if key in WITNESSES:
                fine = engine.predict(
                    revised, accessible, substeps=4 * revised["substeps"]
                )
                entry["fine_grid_insulin_max_difference"] = float(
                    np.max(abs(fine["I"] - np.asarray(r["predicted"]["I"])))
                )
                examples[key] = {
                    "time": r["time"],
                    "observed": r["observed"],
                    "parent": p["predicted"],
                    "revised": r["predicted"],
                    "level": level,
                    "fasting_glucose": revised["fasting_glucose"],
                }
                gain = gain_choices["episodes"][episode["episode"]]["gain"][
                    "observed_nadir_mae"
                ]
                if gain is not None:
                    model = revised | {
                        "parameters": endpoints["parent"]["parameters"]
                        | {"suppression_gain": gain}
                    }
                    examples[key]["selected"] = engine.predict(model, accessible)
    return evidence, examples


def official_curves(dest: Path, summary: dict) -> dict:
    """Read the forecasts paired with the official score receipts."""
    result = {}
    for key in summary["common_events"]:
        row = {}
        for arm in ARMS:
            score = sealed_read(dest / arm / "scores" / (key + ".json"))
            fc = sealed_read(dest / arm / "forecasts" / (key + ".json"))
            if (
                score["artifact_sha256"] != summary["arms"][arm]["score_receipts"][key]
                or score["forecast_sha256"] != fc["artifact_sha256"]
            ):
                raise ValueError("Validation curves do not match their paired score")
            if arm == "parent":
                row = {"observed": score["observed"], "time": fc["time"]}
            elif row["observed"] != score["observed"] or row["time"] != fc["time"]:
                raise ValueError("Validation observations or grid differ between arms")
            row[arm] = fc["predicted"]
        result[key] = row
    return result


def plot_curves(examples: dict, official: dict, root: Path) -> None:
    """Plot the two internal witnesses and four validation events."""
    for name, titles, source, witness in (
        ("witnesses.png", WITNESSES, examples, True),
        ("validation.png", EVENTS, official, False),
    ):
        fig = Figure(figsize=(10.5, 6.1), constrained_layout=True)
        axes = fig.subplots(2, 2)
        for i, ax in enumerate(axes.flat):
            key = titles[i % 2 if witness else i]
            target = "Gp" if witness and i >= 2 else "I"
            if key not in source:
                ax.set_title(f"{key} · no paired forecast")
                continue
            row = source[key]
            t = np.asarray(row["time"])
            mask = t >= (190 if witness and key == "train_009" else 0)
            for arm, label, style, color in (
                ("observed", "Observed", "-", "#102630"),
                ("parent", "Fixed basal", ":", "#9b572e"),
                ("revised", "Revised, joint NMSE fit", "--", "#007988"),
                ("selected", "Gain selected for dips", "-.", "#8d49a0"),
            ):
                if arm not in row:
                    continue
                ax.plot(
                    t[mask],
                    np.asarray(row[arm][target])[mask],
                    style,
                    lw=1.9,
                    label=label,
                    color=color,
                )
            if witness:
                ref = row["level" if target == "I" else "fasting_glucose"]
                ax.axhline(ref, lw=0.9, color="#777", alpha=0.65)
            ax.set_title(key)
            ax.set_ylabel(
                "Insulin (pmol/L)" if target == "I" else "Plasma glucose (mg/kg)"
            )
            ax.grid(axis="y", alpha=0.2)
            if i >= 2:
                ax.set_xlabel("Time (min)")
        legend = next(
            (ax for ax in axes.flat if ax.get_legend_handles_labels()[1]), None
        )
        if legend is not None:
            fig.legend(
                *legend.get_legend_handles_labels(),
                loc="outside upper center",
                ncols=3,
                frameon=False,
            )
        fig.savefig(root / name, dpi=145)


def report(root: Path) -> Path:
    official = sealed_read(root / "official-validation/summary.json")
    internal = sealed_read(root / "summary.json")
    choices = sealed_read(root / "choices.json")
    manifest = sealed_read(root / "deployment/manifest.json")
    grid = sealed_read(root / "fixed-gain/summary.json")
    gain_choices = sealed_read(root / "fixed-gain/choices.json")
    profile = sealed_read(root / "gain-profile.json")
    if (
        internal["choices_sha256"] != choices["artifact_sha256"]
        or manifest["choices_sha256"] != choices["artifact_sha256"]
        or official["models"] != manifest["models"]
        or profile["model_sha256"] != manifest["models"]["revised"]
    ):
        raise ValueError("Assessment and deployment belong to different experiments")
    internal_events, examples = internal_replay(root, choices, gain_choices)
    untreated = examples.get("train_011", {})
    early_peak = ""
    if "selected" in untreated:
        j = int(np.argmax(untreated["observed"]["I"]))
        early_peak = (
            "In the untreated event the measured peak was "
            f"{untreated['observed']['I'][j]:.2f}"
            f" at minute {untreated['time'][j]:g}. The purple curve predicted "
            f"{untreated['selected']['I'][j]:.2f} pmol/L at that time."
        )
    audit = {a: paired_dips(internal_events, a) for a in (*ARMS, "off")}
    sealed_write(
        root / "internal-dips.json",
        {
            "choices_sha256": choices["artifact_sha256"],
            "events": internal_events,
            "summary": audit,
            "off": "revised endpoint, suppression_gain set to zero",
        },
    )
    descriptive_root = root / "fixed-gain/reused-validation"
    secondary = sealed_read(descriptive_root / "summary.json")
    curves = official_curves(root / "official-validation", official)
    extra = official_curves(descriptive_root / "comparison", secondary)
    for event in curves.keys() & extra.keys():
        if any(
            curves[event][k] != extra[event][k] for k in ("time", "observed", "parent")
        ):
            raise ValueError(
                "The two validation comparisons use different observations or parents"
            )
        curves[event]["selected"] = extra[event]["revised"]
    plot_curves(examples, curves, root)
    diagnostic_rows = []
    for k in profile["gains"]:
        m = profile["profile"][str(k)]
        diagnostic_rows.append(
            [
                k,
                _number(m["mean_nmse"], 8),
                _number(m["mean_target_nmse"]["I"], 7),
                _number(m["mean_target_nmse"]["U"], 7),
                *(_number(m["events"][ev]["predicted_at_nadir"]) for ev in WITNESSES),
            ]
        )
    gain_profile = _table(
        [
            "Gain",
            "Training NMSE",
            "Insulin NMSE",
            "Disposal NMSE",
            "Meal, I at 300 min",
            "Untreated, I at 41 min",
        ],
        diagnostic_rows,
    )
    measures = []
    for k, title, digits in METRICS:
        item = official["paired"].get(k, {})
        measures.append(
            [
                title,
                *(_number(item.get(a), digits) for a in ARMS),
                _number(secondary["paired"].get(k, {}).get("revised"), digits),
            ]
        )
    intro = _table(
        [
            "Mean error on paired validation events",
            "Fixed basal",
            "Joint NMSE fit",
            "Gain selected for dips (descriptive)",
        ],
        measures,
    )
    details = []
    for key, rec in internal_events.items():
        d = rec["revised"]
        details.append(
            [
                key,
                _number(d["observed_nadir_time_min"], 0),
                _number(d["observed_nadir"]),
                *(_number(rec[a]["predicted_at_observed_nadir"]) for a in ARMS),
                _number(
                    grid["policies"]["observed_nadir_mae"]["events"]
                    .get(key, {})
                    .get("undershoot", {})
                    .get("predicted_at_observed_nadir")
                ),
            ]
        )
    rows = _table(
        [
            "Training event (held out)",
            "Minute of observed minimum",
            "Observed I",
            "Fixed basal I",
            "Revised I",
            "Gain selected for dips",
        ],
        sorted(details),
    )
    counts = []
    for label, s, evaluation, arm in (
        ("Fixed basal", audit["parent"], official, "parent"),
        ("Joint NMSE fit", audit["revised"], official, "revised"),
        (
            "Gain selected for dips",
            grid["policies"]["observed_nadir_mae"]["metrics"],
            secondary,
            "revised",
        ),
    ):
        m = evaluation["paired_metrics"][arm]
        counts += [
            [
                label,
                s["events"],
                s.get("observed_dips", 0),
                s.get("captured", 0),
                s.get("false_positives", 0),
                len(evaluation["common_events"]),
                m.get("undershoot_events", 0),
                m.get("undershoots_captured", 0),
                m.get("undershoot_false_positives", 0),
            ]
        ]
    tally = _table(
        [
            "Equation",
            "Internal events",
            "Observed dips",
            "Captured",
            "False positives",
            "Validation events",
            "Observed dips",
            "Captured",
            "False positives",
        ],
        counts,
    )
    choices_table = []
    for a in ARMS:
        model = sealed_read(root / "deployment" / a / "model.json")
        if model["artifact_sha256"] != manifest["models"][a]:
            raise ValueError("Report model differs from deployed endpoint")
        e = model["endpoint"]
        choices_table.append(
            [
                e["family"],
                e["start"],
                _number(e["basal_level"]),
                _number(e.get("fasting_glucose")),
                f"{e['parameters']['suppression_gain']:.3g}"
                if "suppression_gain" in e["parameters"]
                else "—",
            ]
        )
    settings = _table(
        [
            "Fitted family",
            "Selected start",
            "Fasting I",
            "Fasting Gp",
            "Suppression gain",
        ],
        choices_table,
    )
    path = root / "REPORT.html"
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Can insulin dip below fasting equilibrium?</title>
<style>body{{font:16px/1.5 system-ui;color:#16272d;max-width:72rem;
margin:2.5rem auto;padding:0 1.2rem}}p{{max-width:80ch}}img{{width:100%}}
.scroll{{overflow:auto}}table{{border-collapse:collapse}}
td,th{{padding:.4rem .7rem;text-align:right;border-bottom:1px solid #ced8da}}
th{{background:#eef4f4}}td:first-child,th:first-child{{text-align:left}}</style>
<h1>Can insulin dip below fasting equilibrium?</h1>
<p>Codex specified both basal equation revisions. For this experiment a deterministic
test identifies fitting events where the fixed basal equation must miss an observed dip
by more than 1 pmol/L. The registered alternative lowers basal production when predicted
plasma glucose falls below its fasting reference. The runtime fits both models and
selects an optimizer start separately for each family on the same event sets.</p>
<p>The fixed basal equation is τ dI/dt = max(B, h) - I.
The revised equation is τ dI/dt = max(B exp(-k max(0, (G* - Gp)/s)), h) - I.
Here h is the original stimulation term, Gp is predicted glucose mass and s its
fitting-data standard deviation. When Gp returns to G* and stimulation is low,
the resting level returns to B.</p>
{settings}<h2>Two ways to fit the revised equation</h2>
<p>Joint fitting of all coefficients by whole-trajectory NMSE gave a nearly zero
gain at all three starts on the full training set. A second, training-only
experiment held the basal model's other coefficients fixed. On each rotation it
evaluated six gains on four selection events and forecast four separate events.
The errors in this table are from the 16 held-out forecasts.</p>
{selection_table(gain_choices, grid)}
<p><a href="fixed-gain/model.json">Exported equation with the gain chosen by
insulin minimum error</a> ·
<a href="fixed-gain/summary.json">Selection experiment</a></p>
<h2>Four previously used validation events</h2>
<p>Both models use the same starts and evaluation allowances. The four validation
schedules have appeared in earlier development studies. Each deployed model was
frozen before its forecasts were scored. The first two columns are the registered
joint-fitting comparison. The last column replays the subsequently frozen
gain choice on the same four schedules and is descriptive.</p>
{intro}<img src="validation.png" alt="Observed and predicted validation insulin">
<h2>Why whole-trajectory fitting suppresses the new term</h2>
<p>In these full-training replays, only k changes. The observed insulin minima
were 21.12 pmol/L at minute 300 after a meal and 22.57 pmol/L at minute 41 on an
untreated event. View the per-event changes in the <a href="gain-profile.json">
gain profile</a>.</p>{gain_profile}
<h2>Detection of temporary dips</h2><p>A dip is a decrease exceeding 1 pmol/L below
the lower of observed initial insulin and the training-calibrated fasting level.
Capture requires a predicted dip in that event. The subsequent per-event table
also reports predictions at the time of the observed minimum.</p>{tally}
<h2>Two training examples forecast out of fold</h2><p>The left panel shows the late
part of a meal event. The right panel shows an untreated event. Horizontal lines
mark resting concentrations. The purple curve uses the basal model's coefficients
with the gain chosen on the four selection events. {early_peak}</p>
<img src="witnesses.png" alt="Insulin and glucose in meal and untreated events">
<h2>Internal forecasts at the observed insulin minimum</h2><p>All concentrations
are in pmol/L. The models share the same held-out events and initial values.</p>
{rows}
<p><a href="deployment/parent/model.json">Fixed basal equations and coefficients</a> ·
<a href="deployment/revised/model.json">Revised equations and coefficients</a> ·
<a href="internal-dips.json">Held-out dip measurements</a> ·
<a href="official-validation/summary.json">Primary validation scores</a> ·
<a href="fixed-gain/reused-validation/summary.json">Descriptive replay</a></p>
</html>""")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=validation.DEFAULT)
    print(report(parser.parse_args().root))
