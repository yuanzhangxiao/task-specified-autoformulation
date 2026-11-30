"""Paired validation and report for the T2 training-nominated excursion families."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_sequence_revision as trial
from scripts import validate_t2_insulin_undershoot as validation
from scripts.report_t2_insulin_undershoot import official_curves
from scripts.report_t2_meal_revision_policy import _number, _table

POLICIES = {"ordered": "model.json", "nmse": "nmse-model.json"}
NAMES = {"parent": "Frozen parent", "ordered": "Ordered excursion", "nmse": "NMSE"}
DEFINITION = (
    "Insulin rises by more than 1 pmol/L above its initial value, then falls "
    "by more than 1 pmol/L below both its initial value and the training rest level."
)


def _endpoint(model: dict) -> dict:
    """Expose the matching training scales expected by the existing scorer."""
    return model | {k: model["parent"][k] for k in ("basal_level", "scales")}


def deployment(root: Path, prior: Path) -> tuple[dict, dict, dict]:
    """Verify selection, model, and inherited parent identities before validation."""
    study = sealed_read(root / "plan.json")
    lock = sealed_read(root / "choices.json")
    full = sealed_read(root / "selection/full.json")
    parent = sealed_read(prior / "fixed-gain/model.json")
    if (
        lock["plan"] != study["artifact_sha256"]
        or full["artifact_sha256"] != lock["full"]
        or parent["artifact_sha256"] != study["training_model"]
        or full["inputs"]["parent"] != content_sha256(parent["endpoint"])
        or full["inputs"]["plan"] != study["artifact_sha256"]
    ):
        raise ValueError("Different parent or training choices")
    for module in (trial, trial.base, trial.base.ode, trial.generic, trial.nomination):
        path = Path(module.__file__)
        if study["code"][path.name] != trial.metrics.prior._hash(path):
            raise ValueError("Forecast implementation changed since training")
    endpoints = {"parent": _endpoint(trial.bind(parent["endpoint"], None, {}))}
    digests = {"parent": parent["artifact_sha256"]}
    for policy, filename in POLICIES.items():
        record = sealed_read(root / filename)
        ep = record["endpoint"]
        expected = trial._model_for_policy(parent["endpoint"], full, policy)
        if (
            ep != expected
            or record["policy"] != policy
            or record["choices"] != lock["artifact_sha256"]
            or record["training_parent"] != parent["artifact_sha256"]
            or record["plan"] != study["artifact_sha256"]
            or sorted(record["fit_ids"]) != [f"train_{i:03}" for i in range(16)]
        ):
            raise ValueError(f"Different {policy} training export")
        endpoints[policy], digests[policy] = _endpoint(ep), record["artifact_sha256"]
    return lock, endpoints, digests


def validate(root: Path, prior: Path) -> dict:
    """Seal both pairs of validation forecasts before scoring either pair."""
    lock, endpoints, digests = deployment(root, prior)
    dest = root / "official-validation"
    plans = {}
    for policy in POLICIES:
        plans[policy] = sealed_write(
            dest / policy / "plan.json",
            {
                "policy": policy,
                "models": {"parent": digests["parent"], "revised": digests[policy]},
                "choices": lock["artifact_sha256"],
                "events": list(validation.original.EVENTS),
                "packet": validation.original.VALIDATION,
                "sequence": DEFINITION,
                "selection": False,
                "code": {
                    path.name: trial.metrics.prior._hash(path)
                    for path in map(
                        Path,
                        (validation.__file__, validation.original.__file__),
                    )
                },
            },
        )
    rows = validation.original.load_validation()
    pairs = {
        policy: {"parent": endpoints["parent"], "revised": endpoints[policy]}
        for policy in POLICIES
    }
    forecasts = {
        policy: validation.forecast_pair(
            dest / policy, plans[policy], pair, rows, trial.predict
        )["artifact_sha256"]
        for policy, pair in pairs.items()
    }
    joint = sealed_write(dest / "forecast-lock.json", {"pairs": forecasts})
    result = {}
    for policy, pair in pairs.items():
        score = validation.score_pair(dest / policy, plans[policy], pair, rows)
        if score["forecast_lock"] != joint["pairs"][policy]:
            raise ValueError("Foreign validation forecasts")
        curves = official_curves(dest / policy, score)
        sequences = {
            arm: {
                k: trial.generic.ordered_excursion(
                    v["time"],
                    v["observed"]["I"],
                    v[arm]["I"],
                    endpoints["parent"]["basal_level"],
                    trial.TOLERANCE,
                )
                for k, v in curves.items()
            }
            for arm in pair
        }
        result[policy] = {
            "summary": score["artifact_sha256"],
            "metrics": score["paired_metrics"],
            "sequences": sequences,
            "common_events": score["common_events"],
            "coverage": {arm: v["qualified"] for arm, v in score["arms"].items()},
        }
    return sealed_write(
        dest / "summary.json",
        {
            "validation_forecasts": joint["artifact_sha256"],
            "cases": result,
            "fit_or_selection": False,
            "test_accessed": False,
        },
    )


def witness(root: Path, prior: Path, lock: dict, key: str = "train_011") -> dict:
    """Reconstruct the held-out forecast independently of the all-training replay."""
    rows = trial.base.load_rows()
    old = sealed_read(prior / "choices.json")
    (ep,) = [e for e in old["episodes"] if key in e["assessment_ids"]]
    panel = sealed_read(prior / "panels" / (ep["panel"] + ".json"))
    selection = sealed_read(root / "selection" / (ep["episode"] + ".json"))
    parent = trial.prior.source_endpoint(prior, ep, panel, rows)
    parent = parent | {"parameters": parent["parameters"] | {"suppression_gain": 1.0}}
    if (
        key in ep["fit_ids"] + ep["selection_ids"]
        or panel["artifact_sha256"] != old["panels"][ep["panel"]]
        or selection["artifact_sha256"] != lock["episodes"][ep["episode"]]
        or selection["inputs"]["parent"] != content_sha256(parent)
    ):
        raise ValueError("Different fold or parent for the held-out illustration")
    row = rows[key]
    series = {"observed": np.asarray(row["targets"]["I"])}
    for policy in ("parent", "ordered"):
        model = trial._model_for_policy(parent, selection, policy)
        series[policy] = trial.predict(model, row)["I"]
    full = sealed_read(root / "model.json")
    original = trial.bind(full["endpoint"]["parent"], None, {})
    series["replay_parent"] = trial.predict(original, row)["I"]
    series["replay"] = trial.predict(full["endpoint"], row)["I"]
    return {"time": np.asarray(row["time"]), **series}


def plot_witness(curves: dict, path: Path) -> None:
    """Display both forecast scales and identify exactly coincident lines."""
    t = curves["time"]
    fig = Figure(figsize=(11.4, 4.6), constrained_layout=True)
    axes = fig.subplots(1, 2)
    overlap = np.array_equal(curves["parent"], curves["ordered"])
    for i, ax in enumerate(axes):
        mask = t <= t[0] + 60 if i else np.ones(len(t), dtype=bool)
        lines = [
            ("observed", "Measured", "-", "#222222"),
            (
                "parent",
                "Parent = held-out selection" if overlap else "Held-out parent",
                "--",
                "#1c6496",
            ),
            ("replay_parent", "All-training parent (replay)", ":", "#76538c"),
            ("replay", "All-training selection (replay)", "-.", "#b74337"),
        ]
        if not overlap:
            lines.append(("ordered", "Held-out selection", ":", "#23835c"))
        for key, name, style, color in lines:
            ax.plot(t[mask], curves[key][mask], style, label=name, color=color, lw=1.8)
        ax.set_title("First 60 minutes" if i else "Whole event")
        ax.set_xlabel("Time (min)")
        ax.set_ylabel("Insulin (pmol/L)")
        ax.grid(axis="y", alpha=0.25)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=2,
        frameon=False,
    )
    fig.savefig(path, dpi=150)


def evidence_tables(root: Path, lock: dict) -> tuple[str, str]:
    """Display nomination counts and test metrics separately for each episode."""
    choices = []
    for key, digest in sorted((lock["episodes"] | {"full": lock["full"]}).items()):
        rec = sealed_read(root / "selection" / (key + ".json"))
        if rec["artifact_sha256"] != digest:
            raise ValueError("Foreign selection result")
        rows = rec["candidates"]
        selected = []
        for policy in ("nmse", "ordered"):
            choice = rows[rec["choices"][policy]]["choice"]
            if choice is None:
                selected.append("Retained parent")
            else:
                rev = choice["revision"]
                selected.append(
                    f"{rev['source']} ({rev['direction']:+d}); "
                    f"gain {choice['gain']:g}, decay {choice['tau']:g} min"
                )
        choices.append([key, len(rows) - 1, *selected])
    internal = sealed_read(root / "summary.json")
    if internal["choices"] != lock["artifact_sha256"]:
        raise ValueError("Different internal choices")
    results = []
    for p in ("parent", "nmse", "ordered"):
        events = internal["policies"][p]["events"]
        m = internal["policies"][p]["metrics"]
        if len(events) != 16:
            raise ValueError("Require every internal assessment event")
        results.append(
            [
                NAMES[p],
                len(events),
                _number(m["nmse"], 6),
                f"{m['captured_sequences']}/{m['observed_sequences']}",
                m["false_sequences"],
                _number(m["fasting_mae"]),
                _number(m["rise_mae"]),
                _number(m["peak_time_mae_min"]),
            ]
        )
    return (
        _table(
            [
                "Selection rotation",
                "Active pulse settings",
                "NMSE choice",
                "Ordered choice",
            ],
            choices,
        ),
        _table(
            [
                "Policy",
                "Events",
                "Mean NMSE",
                "Sequences captured",
                "False sequences",
                "Fasting MAE (pmol/L)",
                "Peak rise MAE (pmol/L)",
                "Peak timing MAE (min)",
            ],
            results,
        ),
    )


def validation_table(result: dict) -> str:
    rows = []
    for policy, arm, label in (
        ("ordered", "parent", NAMES["parent"]),
        ("nmse", "revised", NAMES["nmse"]),
        ("ordered", "revised", NAMES["ordered"]),
    ):
        r = result["cases"][policy]
        m = r["metrics"][arm]
        ev = list(r["sequences"][arm].values())
        observed = [e for e in ev if e["observed_sequence"]]
        rows.append(
            [
                label,
                f"{r['coverage'][arm]}/4",
                _number(m.get("nmse"), 6),
                f"{sum(e['predicted_sequence'] for e in observed)}/{len(observed)}",
                sum(e["predicted_sequence"] and not e["observed_sequence"] for e in ev),
                _number(m.get("fasting_mae")),
                _number(m.get("rise_mae")),
                _number(m.get("peak_time_mae_min")),
            ]
        )
    return _table(
        [
            "All-training export",
            "Qualified",
            "Paired mean NMSE",
            "Sequences captured",
            "False sequences",
            "Fasting MAE (pmol/L)",
            "Peak rise MAE (pmol/L)",
            "Peak timing MAE (min)",
        ],
        rows,
    )


def quiet_validation(root: Path, level: float, summary: dict) -> tuple[int, int]:
    """Count measured pre-input sequences among valid pre-input windows."""
    folder = root / "official-validation/ordered"
    paired = sealed_read(folder / "summary.json")
    if paired["artifact_sha256"] != summary["cases"]["ordered"]["summary"]:
        raise ValueError("Different validation scores")
    usable = counted = 0
    for key, row in official_curves(folder, paired).items():
        fc = sealed_read(folder / "parent/forecasts" / (key + ".json"))
        stop = trial.metrics._fasting_stop(fc["meal_rate"], fc["infusion_rate"])
        if stop >= 2:
            usable += 1
            shape = trial.generic.ordered_excursion(
                row["time"][:stop],
                row["observed"]["I"][:stop],
                row["parent"]["I"][:stop],
                level,
                trial.TOLERANCE,
            )
            counted += shape["observed_sequence"]
    return usable, counted


def additional_evidence(root: Path, lock: dict) -> str:
    """Present available auxiliary training studies without changing any selection."""
    sections = []
    path = root / "profile/summary.json"
    if path.exists():
        profile = sealed_read(path)
        plan = sealed_read(root / "profile/plan.json")
        if (
            profile["plan"] != plan["artifact_sha256"]
            or plan["choices"] != lock["artifact_sha256"]
        ):
            raise ValueError("Different source profile")
        rows = []
        for k, label in (("ordered", "Ordered selection"), ("nmse", "NMSE selection")):
            row = profile["frozen_endpoints"][k]["witness_forecasts"]["train_011"]
            if not rows:
                rows.append(("Measured", row["observed"]))
            rows.append((label, row["forecast"]))
        profiled = profile["fits"]["Gp:-1"]["all_training"]["witness_forecasts"]
        rows.append(("Finer training profile", profiled["train_011"]["forecast"]))
        table = _table(
            [
                "All-training replay",
                "Peak (pmol/L)",
                "Peak minute",
                "Following trough (pmol/L)",
                "Trough minute",
            ],
            [
                [
                    label,
                    _number(row["peak_level"]),
                    _number(row["peak_time_before_observed_trough"], 0),
                    _number(row["trough_level"]),
                    _number(row["trough_time_after_peak"], 0),
                ]
                for label, row in rows
            ],
        )
        sections.append(
            "<h2>Peak amplitude, timing and source ambiguity</h2>"
            + table
            + "<p>Matching insulin at the observed peak time can still produce a peak "
            "that is too early and too high. Profiling a finer decay-time grid on "
            "training insulin error improved the peak and delayed the trough. Low "
            "initial plasma glucose, high tissue glucose and high endogenous glucose "
            "production activated nearly identical pulses across these training "
            "events. Each source had meaningful activation only on train_011. "
            "These data leave the physiological driver undetermined. "
            '<a href="profile/summary.json">Training profile</a></p>'
        )
    path = root / "lineage.json"
    if path.exists():
        lineage = sealed_read(path)
        rows = [
            [
                p,
                ", ".join(
                    sorted({r["kind"] for r in data["targets"]["I"]["revisions"]})
                ),
            ]
            for p, data in lineage["parents"].items()
        ]
        sections.append(
            "<h2>Automatic nominations on earlier parent equations</h2>"
            + _table(["Parent production floor", "Nominated insulin revisions"], rows)
            + '<p><a href="lineage.json">Training witnesses by target</a></p>'
        )
    name = "equilibrium-family-portability-20261130/portability.json"
    path = root.parent / name
    if path.exists():
        result = read_seal(path)
        reactor = result["reactor"]
        profile = reactor["profiled_time_constant"]
        scores = profile["scores"]
        before = scores[0]["internal_holdout_nmse"]
        after = scores[profile["selected_index"]]["internal_holdout_nmse"]
        sections.append(
            "<h2>Transfer to a reactor equation</h2><p>On four held-out easy-task "
            "training jacket trajectories, the training-selected source-modulated "
            f"drive reduced jacket-only NMSE from {before:.3f} to {after:.3f} when "
            "each family could select its time constant. The parent's reactor study "
            "had already seen the same input schedules. The basin balance failed "
            "the required first-order relaxation condition and received no revision. "
            f'<a href="../{name}">Cross-benchmark audit</a></p>'
        )
    return "".join(sections)


def report(root: Path, prior: Path) -> Path:
    """Generate a report and two-scale event plot after confirming all receipts."""
    validation_result = validate(root, prior)
    lock, endpoints, _ = deployment(root, prior)
    usable, counted = quiet_validation(
        root, endpoints["parent"]["basal_level"], validation_result
    )
    choices, internal = evidence_tables(root, lock)
    curves = witness(root, prior, lock)
    plot_witness(curves, root / "train-011.png")
    ri = sealed_read(root / "summary.json")
    seq = ri["policies"]["ordered"]["events"]["train_011"]["sequence"]
    table = []
    for label, k in (
        ("Measured peak", "observed_peak_index"),
        ("Following dip", "observed_dip_index"),
    ):
        i = seq[k]
        if i is not None:
            table.append(
                [
                    label,
                    _number(curves["time"][i]),
                    *[
                        _number(curves[name][i])
                        for name in (
                            "observed",
                            "parent",
                            "ordered",
                            "replay_parent",
                            "replay",
                        )
                    ],
                ]
            )
    paired = _table(
        [
            "At measured time",
            "Minute",
            "Measured",
            "Held-out parent",
            "Held-out selection",
            "All-training parent",
            "All-training selection",
        ],
        table,
    )
    policies = ri["policies"]
    unchanged = sum(
        sealed_read(root / "selection" / (ep + ".json"))["choices"]["ordered"] == 0
        for ep in lock["episodes"]
    )
    num = policies["ordered"]["metrics"]["captured_sequences"]
    den = policies["ordered"]["metrics"]["observed_sequences"]
    supplementary = additional_evidence(root, lock)
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Resting-drive revisions and the insulin rise before a dip</title>
<style>body{{margin:auto;max-width:75rem;padding:2rem 3%;font:16px/1.55 system-ui;
color:#172d36}}h1,h2{{line-height:1.15}}h2{{margin-top:2rem}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
td,th{{padding:.5rem;border-bottom:1px solid #ccd3d5;text-align:left}}
thead,th{{background:#edf4f3}}.scroll{{overflow-x:auto}}img{{max-width:100%}}
p{{max-width:76ch}}</style><main>
<h1>Can a revised equation predict a rise followed by a dip?</h1>
<p>The ordered selection retained its parent in {unchanged} of {len(lock["episodes"])}
training rotations. Its held-out forecasts captured {num} of {den} observed
sequences. {escape(DEFINITION)}</p>
<h2>Equation and nomination</h2>
<p>The candidate adds a transient q to the parent's production term before the
first-order response. Its initial value is proportional to a declared source's
positive or negative displacement from its estimated resting level, and it decays
exponentially with a shared time constant. The source, direction, gain and decay
are selected using training events. Every forecast uses shared coefficients and
the event's available initial observation.</p>
<h2>Internal assessment on 16 events</h2>{internal}
<p>Each rotation uses eight events for fitting and nomination, four for selection
and four for assessment. A sequence counts if a predicted rise precedes a dip.
Peak timing and errors at the observed peak and dip give additional tests of timing.
The original parent and the event motivating the family were examined in earlier
experiments. This is a retrospective policy comparison.</p>
<h2>Choices on the training events</h2>{choices}
<p>The all-training export uses all 16 events. Source directions describe deviations
above (+1) or below (-1) the fitting rest reference. Each active setting is one
source, direction, gain and decay time.</p>
<h2>Untreated event train_011</h2><img src="train-011.png"
alt="Measured and predicted insulin over the untreated event and its first hour">
{paired}<p>Insulin is in pmol/L. The held-out lines exclude this event from fitting and
selection in that rotation. The all-training lines include it in both and measure
the equation's capacity to reproduce this example.</p>
<h2>Four previously evaluated validation events</h2>
{validation_table(validation_result)}
<p>Each policy's exported model was frozen on the training events. All forecasts
were sealed before scoring. This validation set has been used repeatedly during
development, so the comparison is descriptive. Of {usable} validation events with
at least two pre-input time points, {counted} showed the ordered sequence before
intervention. The full-event table includes post-intervention responses as well.</p>
{supplementary}</main></html>"""
    path = root / "REPORT.html"
    path.write_text(html)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.DEFAULT)
    parser.add_argument("--parent-root", type=Path, default=trial.prior.trial.DEFAULT)
    args = parser.parse_args()
    with _lock(args.root / "official-validation"):
        print(report(args.root, args.parent_root))
