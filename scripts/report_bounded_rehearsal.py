"""Render the bounded rehearsal from its sealed training and validation receipts."""

from __future__ import annotations

import argparse
from html import escape
from pathlib import Path
from statistics import fmean
from urllib.parse import quote

from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.report_t2_meal_revision_policy import _table, meal_intervals
from scripts.run_bounded_rehearsal import DEFAULT, linked, load_choices

TASKS = {"cstr": "CSTR-easy", "t2": "T2-easy"}
TARGETS = {
    "I": "Insulin (pmol/L)",
    "Gp": "Plasma glucose (mg/kg)",
    "U": "Glucose disposal (mg/kg/min)",
    "T": "Reactor temperature (K)",
}
FEATURES = {
    "peak_pass": "Insulin peak times",
    "height_pass": "Insulin peak heights",
    "joint_timing": "Relative glucose-insulin peak timing",
    "first_profile": "First meal profile",
    "recovery_pass": "Late insulin recovery",
    "fasting": "Fasting insulin",
    "positive_temperature": "Positive temperature",
    "three_active_heat_balance_terms": "Three active heat-balance terms",
}
RELATIONS = {
    "dominates": "Dominates on paired evidence",
    "tradeoff": "Gains on both sides",
    "aggregate_tradeoff": "Event gains conflict with mean loss",
    "within_margin_on_assessed_scores": "Same feature outcomes and NMSE within margin",
    "insufficient_replication": "Gain on fewer than two events",
}
COLORS = ("#007775", "#a64616", "#785898", "#41668b")
STYLES = ("--", "-.", ":", (0, (4, 1, 1, 1)))
STYLE = """body{margin:0 auto;max-width:1160px;padding:32px 24px 64px;color:#192636;
font:16px/1.55 system-ui,sans-serif;background:#fff}h1,h2,h3{line-height:1.2}
h1{font-size:2.2rem;margin:.5em 0}h2{font-size:1.65rem;margin:1.8em 0 .5em}
h3{margin:1.5em 0 .4em}p{max-width:85ch}a{color:#075f72}
nav,footer{padding:12px 0;border-top:1px solid #bbc8ca}
nav a,footer a{margin-right:1.2rem}
.scroll{overflow-x:auto;margin:.7rem 0 1.4rem}table{border-collapse:collapse;
width:100%;font-variant-numeric:tabular-nums;font-size:.88rem}
td,th{border-bottom:1px solid
#d8e0e3;text-align:left;vertical-align:top;padding:.48rem .65rem}th{background:#e9f1f1}
details{border-left:2px solid #b7caca;padding:0 0 0 1rem;margin:1rem 0}
summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;
background:#f3f6f6;padding:14px;font:14px/1.55 ui-monospace,monospace}
@media(max-width:650px){.wide{overflow-x:auto}.wide img{min-width:810px}
body{padding:16px 12px}h1{font-size:1.65rem}}
img{width:100%;height:auto}figure{margin:1rem 0 1.5rem}figcaption{color:#445563}
.task{border-top:2px solid #254c57;margin-top:2rem}code{overflow-wrap:anywhere}
"""


def number(x: float | None) -> str:
    return "—" if x is None else f"{x:.5g}"


def link(relative: str, label: str) -> str:
    return f'<a href="{quote(relative, safe="/")}">{escape(label)}</a>'


def _load(root: Path) -> tuple:
    summary = sealed_read(root / "summary.json")
    if summary["test_data_opened"] is not False:
        raise ValueError("Expected a development rehearsal with test data closed")
    plan = sealed_read(root / "plan.json")
    choices, tasks = load_choices(root, plan["tasks"], plan)
    manifest = linked(
        root / "forecasts.json",
        choices=choices["artifact_sha256"],
        artifact_sha256=summary["forecasts"],
    )
    if summary["choices"] != choices["artifact_sha256"] or not (
        set(tasks) == set(summary["tasks"]) == set(manifest["receipts"])
    ):
        raise ValueError("Validation summary does not match the frozen decisions")
    data = {}
    for name, (train, decision) in tasks.items():
        score = summary["tasks"][name]
        if (
            score["portfolio"] != decision["selection"]["portfolio"]
            or score["representative"] != decision["selection"]["representative"]
            or score["control"] != decision["control"]
            or set(score["scores"]) != set(decision["forecast_ids"])
        ):
            raise ValueError(f"Model roster differs for {name}")
        obs = linked(
            root / name / "observations.json", forecasts=manifest["artifact_sha256"]
        )["validation"]
        hashes = manifest["receipts"][name]
        if set(hashes) != set(obs) or any(
            set(s["events"]) != set(obs) for s in score["scores"].values()
        ):
            raise ValueError(f"Event roster differs for {name}")
        forecasts = {}
        for event, models in hashes.items():
            if set(models) != set(decision["forecast_ids"]):
                raise ValueError(f"Forecast roster differs for {name}/{event}")
            forecasts[event] = {}
            for key, digest in models.items():
                row = linked(
                    root / name / "forecasts" / event / f"{key}.json",
                    artifact_sha256=digest,
                    decision=decision["artifact_sha256"],
                    model=content_hash(train["models"][key]),
                )
                measured = obs[event]
                metric = score["scores"][key]["events"][event]
                if (
                    row["time"] != measured["time"]
                    or (row["status"], metric["status"])
                    not in {
                        ("forecast", "scored"),
                        ("forecast_failed", "forecast_failed"),
                    }
                    or (
                        row["status"] == "forecast"
                        and row["curves"].keys() != measured["targets"].keys()
                    )
                ):
                    raise ValueError(
                        f"Score and forecast disagree for {name}/{event}/{key}"
                    )
                forecasts[event][key] = row
        data[name] = (train, decision, score, obs, forecasts)
    return plan, data


def _roles(key, decision):
    s = decision["selection"]
    labels = []
    if key == s["representative"]:
        labels.append("representative")
    elif key in s["portfolio"]:
        labels.append("retained")
    if key == decision["control"]:
        labels.append("control")
    if key in s["aliases"]:
        labels.append("same fitted model as " + s["aliases"][key])
    return ", ".join(labels) or s["reasons"].get(key, "unavailable")


def _features(result):
    rows = result["features"].values()
    return f"{sum(v['passed'] for v in rows)}/{sum(v['assessed'] for v in rows)}"


def _joint(event, name):
    if event["status"] != "scored":
        return None
    features = event["features"]
    if name == "t2":
        return event.get("peak_recovery_pass")
    else:
        keys = ["positive_temperature", "three_active_heat_balance_terms"]
    if any(features.get(k) is None for k in keys):
        return None
    return all(features[k] for k in keys)


def _joint_count(result, name):
    values = [_joint(v, name) for v in result["events"].values()]
    return f"{sum(v is True for v in values)}/{sum(v is not None for v in values)}"


def _scores(name, decision, score):
    rows = []
    results = score["scores"]
    targets = sorted(
        {
            k
            for model in results.values()
            for v in model["events"].values()
            for k in v.get("target_nmse", {})
        }
    )
    for key in decision["forecast_ids"]:
        s = results[key]
        complete = s["scored"] == s["expected"]
        separate = [
            number(fmean(v["target_nmse"][k] for v in s["events"].values()))
            if complete
            else "—"
            for k in targets
        ]
        rows.append(
            [
                key,
                _roles(key, decision),
                f"{s['scored']}/{s['expected']}",
                number(s["mean_event_nmse"]),
                *separate,
                _features(s),
                _joint_count(s, name),
            ]
        )
    joint_label = "Joint meal events" if name == "t2" else "Both checks"
    header = [
        "Model",
        "Role",
        "Forecasts scored",
        "Mean NMSE",
        *[f"{k} NMSE" for k in targets],
        "Feature passes",
        joint_label,
    ]
    keys = sorted({k for model in results.values() for k in model["features"]})
    features = _table(
        ["Validation criterion", *decision["forecast_ids"]],
        [
            [
                FEATURES.get(f, f),
                *[
                    f"{results[k]['features'][f]['passed']}/{results[k]['features'][f]['assessed']}"
                    if f in results[k]["features"]
                    else "—"
                    for k in decision["forecast_ids"]
                ],
            ]
            for f in keys
        ],
    )
    if name == "cstr":
        note = (
            "The checks cover positive temperature and active feed, jacket and "
            "reaction terms. "
            "Forecasts also had to pass an integration-grid check. The protocol "
            "sets no acceptance threshold for temperature prediction error."
        )
    else:
        note = (
            "The joint meal count requires insulin peak times, peak heights, "
            "relative glucose-insulin "
            "timing and late recovery to pass on the same event. The denominator "
            "includes meals "
            "where all four were assessed. The other rows report first-meal profile "
            "and fasting."
        )
    return (
        _table(header, rows) + f"<p>{note} Counts are passes/assessed.</p>" + features
    )


def _training(train, decision):
    s = decision["selection"]
    records = []
    for key, row in train["candidates"].items():
        v = s["summaries"].get(key)
        records.append(
            [
                key,
                row["hypothesis"],
                _roles(key, decision),
                number(v["mean_nmse"]) if v else "—",
                f"{v['features_passed']}/{v['features_assessed']}" if v else "—",
            ]
        )
    parts = [
        _table(
            [
                "Fitted candidate",
                "Scientific hypothesis",
                "Training outcome",
                "Mean selection NMSE",
                "Feature passes",
            ],
            records,
        )
    ]
    margin = number(s["policy"]["nmse_margin"])
    parts.append(
        f"<p>The practical margin is {margin} event NMSE. Dominance requires "
        "gains on two or more events. Every previously passed feature must "
        "still pass, and loss on each event can worsen only within the margin. "
        "If the features tie, the mean loss must improve. The reporting "
        "representative maximizes feature passes, then minimizes mean loss "
        "and complexity, with identifier breaking ties.</p>"
    )
    for pair in s["pairs"]:
        left, right = pair["left"], pair["right"]
        rows = []
        for eid, ev in pair["events"].items():
            a, b = [train["candidates"][k]["events"][eid] for k in (left, right)]
            rows.append(
                [
                    eid,
                    number(a["nmse"]),
                    number(b["nmse"]),
                    number(ev["left_minus_right_nmse"]),
                    ", ".join(
                        FEATURES.get(k, k) for k in ev["features_passed_only_by_left"]
                    )
                    or "—",
                    ", ".join(
                        FEATURES.get(k, k) for k in ev["features_passed_only_by_right"]
                    )
                    or "—",
                ]
            )
        conclusion = RELATIONS[pair["relation"]]
        if pair["winner"] is not None:
            conclusion = f"{pair['winner']} dominates on paired evidence"
        title = f"{left} versus {right} — {conclusion}"
        parts.append(
            f"<details><summary>{escape(title)}</summary>"
            + _table(
                [
                    "Selection event",
                    left,
                    right,
                    "Left minus right NMSE",
                    "Passed only by left",
                    "Passed only by right",
                ],
                rows,
            )
            + "</details>"
        )
    if not s["pairs"]:
        parts.append("<p>No candidate pair had comparable training scores.</p>")
    return "".join(parts)


def _event_scores(name, score):
    """Show the discrepancy that each validation event contributes."""
    if name not in TASKS:
        return ""
    rows = []
    for model, result in score["scores"].items():
        for event, v in result["events"].items():
            if v["status"] != "scored":
                continue
            if name == "t2":
                peaks = [
                    ", ".join(number(n) for n in v[k]) if v.get(k) else "—"
                    for k in ("observed_peaks", "forecast_peaks")
                ]
                rows.append(
                    [
                        model,
                        event,
                        v["meal_count"],
                        *peaks,
                        number(v.get("observed_lag")),
                        number(v.get("forecast_lag")),
                        number(v.get("terminal_insulin_error")),
                        number(v.get("late_change_error")),
                    ]
                )
            else:
                rows.append(
                    [model, event, number(v["rmse_K"]), number(v["peak_error_K"])]
                )
    if name == "t2":
        fields = [
            "Meals",
            "Observed peaks (min)",
            "Forecast peaks (min)",
            "Observed lag (min)",
            "Forecast lag (min)",
            "Final I error (pmol/L)",
            "Final-hour change error (pmol/L)",
        ]
    else:
        fields = ["Temperature RMSE (K)", "Peak temperature error (K)"]
    return "<h3>Where the forecasts differ from observations</h3>" + _table(
        ["Model", "Event", *fields], rows
    )


def _fitted_forms(name, train, decision, design):
    if name == "cstr":
        rows = [
            [
                key,
                number(m["power"]),
                *(number(m["best"][k]) for k in ("a", "b", "c", "beta")),
            ]
            for key, m in train["models"].items()
        ]
        return _table(["Model", "Concentration power", "a", "b", "c", "β"], rows)
    if name != "t2":
        return ""
    models = train["models"]
    base = models[train["control"]]["parameters"]
    rows = []
    for key, model in models.items():
        matches = model["parameters"] == base
        identical = matches and model["strength"] == 0
        rows.append(
            [
                key,
                number(model["strength"]),
                "Yes" if matches else "No",
                "Yes" if identical else "No",
                f"{model['nfev']} / {design['fit_budget']}",
            ]
        )
    out = (
        "<p>In this family, a zero interaction strength recovers the additive "
        "control. The comparison below uses the final coefficients fitted on all "
        "training events. A fit reaching the evaluation ceiling leaves optimizer "
        "convergence unresolved.</p>"
        + _table(
            [
                "Model",
                "Interaction strength",
                f"All {len(base)} shared coefficients equal",
                "Identical fitted equation",
                "Evaluations / ceiling",
            ],
            rows,
        )
    )
    if "all_oof_events" in train:
        folds = []
        ids = set(decision["selection"]["training_events"])
        for key, events in train["all_oof_events"].items():
            for label, group in (
                ("Selection events", ids),
                ("Other omitted training events", set(events) - ids),
            ):
                flags = [events[e].get("peak_recovery_pass") for e in group]
                folds.append(
                    [
                        key,
                        label,
                        f"{sum(v is True for v in flags)}/"
                        f"{sum(v is not None for v in flags)}",
                    ]
                )
        out += _table(
            ["Model", "Omitted training forecasts", "Joint meal passes"], folds
        )
    return out


def _figure(path, name, obs, forecasts, model_order):
    keys = [k for k in TARGETS if k in obs["targets"]]
    keys.extend(sorted(set(obs["targets"]) - set(keys)))
    fig = Figure(figsize=(max(6.2, 4 * len(keys)), 2.9), layout="constrained")
    axes = fig.subplots(1, len(keys), squeeze=False)[0]
    t = obs["time"]
    for ax, k in zip(axes, keys, strict=True):
        if name == "t2" and "meal_rate_g_per_min" in obs.get("inputs", {}):
            for start, end in meal_intervals(t, obs["inputs"]["meal_rate_g_per_min"]):
                ax.axvspan(start, end, color="#d0aa55", alpha=0.18, zorder=0)
        ax.plot(t, obs["targets"][k], color="#202a37", lw=2.5, label="Observed")
        for i, model in enumerate(model_order):
            row = forecasts[model]
            if row["status"] == "forecast":
                ax.plot(
                    t,
                    row["curves"][k],
                    color=COLORS[i % len(COLORS)],
                    ls=STYLES[i % len(STYLES)],
                    lw=1.6,
                    label=model,
                )
        ax.set_ylabel(TARGETS.get(k, k))
        ax.set_xlabel("Time (min)" if name == "t2" else "Time (public grid)")
        ax.grid(alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncols=min(5, len(labels)),
        frameon=False,
        fontsize=8,
    )
    fig.savefig(path, dpi=145, bbox_inches="tight")
    fig.clear()


def _curves(root, name, decision, score, observations, forecasts):
    figs = root / "figures"
    figs.mkdir(exist_ok=True)
    parts = ["<h3>Validation trajectories</h3>"]
    if name == "t2":
        parts.append(
            "<p>Shaded intervals mark meal input. Each panel uses "
            "the observed and forecast values on the same scale.</p>"
        )
    for i, (event, row) in enumerate(sorted(observations.items())):
        models = decision["forecast_ids"]
        path = figs / f"{name}-{i + 1:02d}.png"
        _figure(path, name, row, forecasts[event], models)
        scored = [(key, score["scores"][key]["events"][event]) for key in models]
        desc = []
        for key, v in scored:
            value = (
                f"NMSE {number(v['nmse'])}"
                if v["status"] == "scored"
                else f"forecast failed ({v['reason']})"
            )
            desc.append(f"{key} {value}")
        modal = ", ".join(
            f"{k} = {v}"
            for k, v in row.get("covariates", {}).items()
            if isinstance(v, (str, float, int))
        )
        heading = event + (f" · {modal}" if modal else "")
        links = " · ".join(
            link(f"{name}/forecasts/{event}/{key}.json", key) for key in models
        )
        src = quote(path.relative_to(root).as_posix())
        frame = "wide" if len(row["targets"]) > 1 else ""
        parts.append(
            f"<figure><h4>{escape(heading)}</h4><div class='{frame}'><a href='{src}'>"
            f"<img loading='lazy' src='{src}' "
            f"alt='Observed and forecast trajectories on {escape(event)}'></a></div>"
            f"<figcaption>{escape(' · '.join(desc))}. "
            f"Receipts for {links}</figcaption></figure>"
        )
    return "".join(parts)


def render(root: Path) -> Path:
    """Render paired comparisons and curves from complete sealed results."""
    plan, data = _load(root)
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Bounded forecast rehearsal</title><style>{STYLE}</style></head><body>"
        "<h1>Bounded forecast rehearsal</h1><p>Whole training events determined "
        "the retained "
        "equations and their reporting representative. The frozen models forecast "
        "each "
        "validation event using its initial measurements and supplied inputs.</p>",
        "<nav>"
        + "".join(f'<a href="#{escape(k)}">{escape(TASKS.get(k, k))}</a>' for k in data)
        + link("plan.json", "Frozen plan")
        + link("summary.json", "Scored results")
        + "</nav>",
    ]
    for name, (_, d, s, _, _) in data.items():
        selected = s["portfolio"]
        title = escape(TASKS.get(name, name))
        names = ", ".join(escape(k) for k in selected) or "none"
        count = len(selected)
        model_word = "equation" if count == 1 else "equations"
        msg = f"<b>{title} retained {count} fitted {model_word}.</b> {names}."
        comparisons = d["selection"]["pairs"]
        if d["selection"]["aliases"]:
            n = len(d["selection"]["aliases"])
            msg += f" {n} alternative forms produced the same fitted model."
        elif comparisons and all(p["relation"] == "tradeoff" for p in comparisons):
            msg += " Each pair gained on different training events or features."
        parts.append("<p>" + msg + "</p>")
    overview = []
    for name, (_, d, s, _, _) in data.items():
        for key in dict.fromkeys([s["representative"], s["control"]]):
            if key is None or key not in s["scores"]:
                continue
            model = s["scores"][key]
            overview.append(
                [
                    TASKS.get(name, name),
                    key,
                    _roles(key, d),
                    number(model["mean_event_nmse"]),
                    _features(model),
                    _joint_count(model, name),
                ]
            )
    parts.append(
        _table(
            [
                "Validation task",
                "Model",
                "Role from training",
                "Mean event NMSE",
                "Feature passes",
                "Joint passes",
            ],
            overview,
        )
    )
    parts.append(
        "<p>Both benchmarks and their validation events have been used during "
        "development. Validation measures how "
        "the frozen choices forecast these events. Readiness for a new test split also "
        "depends on a previously agreed acceptance criterion. "
        "Test data stayed closed.</p>"
    )
    for name, (train, decision, score, observations, forecasts) in data.items():
        parts.append(
            f'<section class="task" id="{escape(name)}">'
            f"<h2>{escape(TASKS.get(name, name))}</h2>"
        )
        parts.append("<h3>Validation forecasts</h3>" + _scores(name, decision, score))
        parts.append(
            "<h3>How training distinguished the alternatives</h3>"
            + _training(train, decision)
        )
        parts.append("<h3>Mechanistic hypotheses and equations</h3>")
        for key, eq in train["equations"].items():
            equation = eq.replace(" | ", "\n")
            hypothesis = train["candidates"][key]["hypothesis"]
            parts.append(
                f"<details><summary>{escape(key)} · {escape(hypothesis)}</summary>"
                f"<pre>{escape(equation)}</pre></details>"
            )
        parts.append(_fitted_forms(name, train, decision, plan["tasks"][name]))
        parts.append(_event_scores(name, score))
        parts.append(_curves(root, name, decision, score, observations, forecasts))
        parts.append(
            "<details><summary>Choices supplied during method development</summary><ul>"
            + "".join(
                "<li>" + escape(v) + "</li>"
                for v in plan["tasks"][name].get("manual_steps", [])
            )
            + "</ul></details>"
        )
        parts.append(
            "<footer>"
            + link(f"{name}/training.json", "Training evidence and coefficients")
            + link(f"{name}/decision.json", "Frozen training decision")
            + link(f"{name}/observations.json", "Scored observations")
            + "</footer></section>"
        )
    path = root / "REPORT.html"
    path.write_text("".join(parts) + "</body></html>", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT,
        help="Directory with sealed rehearsal receipts",
    )
    print(render(parser.parse_args().output))


if __name__ == "__main__":
    main()
