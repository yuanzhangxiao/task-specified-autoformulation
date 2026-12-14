"""Display training-only peak timing and height after the catalog challenge."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.discovery_checks import replay
from scripts import probe_feature_candidate as catalog
from scripts import recover_feature_refit as parent
from scripts import run_feature_refit as pilot

KEY = "cold-t2-easy-D-33"


def _curves(case, params):
    (contract, item, rows), prior = case
    fit = prior["fit"] | {"parameters": params}
    report = replay(item["spec"], fit, rows, "train", contract)
    if report["reasons"]:
        raise ValueError("Cannot report unresolved replay")
    return {r["trajectory_id"]: r for r in report["curves"]}


def _metrics(row, onset):
    time = np.asarray(row["time"]) - onset
    measured, pred = [np.asarray(row[key]["I"]) for key in ("observed", "predicted")]
    valid = time >= 0

    def peak(y):
        j = np.argmax(y[valid])
        return {"time": float(time[valid][j]), "height": float(y[valid][j])}

    return {
        "observed": peak(measured),
        "predicted": peak(pred),
        "rmse": float(np.sqrt(np.mean((measured[1:] - pred[1:]) ** 2))),
    }


def render(curves, events):
    """Show the retained-start branch, chosen by label, at each unshifted meal."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11.6, 6.8), facecolor="white")
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(
        left=0.085, right=0.97, top=0.80, bottom=0.14, hspace=0.51, wspace=0.21
    )
    ink = "#132f45"
    fig.text(
        0.085,
        0.922,
        "Insulin peaks across meals",
        color=ink,
        weight="bold",
        fontsize=19,
    )
    fig.text(
        0.085,
        0.87,
        "D-33   /   training events   /   original-start branch",
        color="#516475",
        fontsize=11,
    )
    lines = [
        ("Observed", ink, "-"),
        ("Original", "#99735b", ":"),
        ("Refitted", "#3479bb", "--"),
        ("With curvature", "#00806b", "-"),
    ]
    chosen = sorted(
        (v["meal_g"], k)
        for k, v in events.items()
        if v["group_id"] and v["meal_onset_min"] == 0
    )
    for axis, (dose, key) in zip(axes.flat, chosen, strict=True):
        row = curves["Original"][key]
        t = np.asarray(row["time"])
        for name, color, style in lines:
            y = np.asarray(
                row["observed"]["I"]
                if name == "Observed"
                else curves[name][key]["predicted"]["I"]
            )
            axis.plot(t, y, ls=style, c=color, lw=2.1, label=name)
            j = np.argmax(y)
            axis.scatter(
                t[j],
                y[j],
                color=color,
                edgecolors="white",
                linewidth=0.8,
                zorder=4,
                s=36,
            )
        axis.set_title(
            f"{dose:g} g meal", loc="left", color=ink, weight="bold", fontsize=12
        )
        axis.set_xlim(0, 200)
        axis.set_ylim(bottom=0)
        axis.set_xticks([0, 50, 100, 150, 200])
        axis.set_ylabel("Insulin (pmol/L)", color=ink)
        axis.grid(axis="y", color="#e0e7ed")
        axis.spines[["right", "top"]].set_visible(False)
        axis.spines[["bottom", "left"]].set_color("#acbfcd")
        axis.tick_params(colors=ink)
    fig.text(
        0.53, 0.053, "Minutes after meal onset", ha="center", color=ink, fontsize=11
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(0.97, 0.975),
        frameon=False,
    )
    fig.savefig(catalog.ROOT / "insulin.png", dpi=145)


def run():
    original = sealed_read(parent.ROOT / "summary.json")
    summary = sealed_read(catalog.ROOT / "summary.json")
    previous = sealed_read(parent.ROOT / "search.json")
    search = sealed_read(catalog.ROOT / "search.json")
    if (
        original["artifact_sha256"] != catalog.SOURCE
        or previous["artifact_sha256"] != original["search"]
        or search["artifact_sha256"] != summary["search"]
    ):
        raise ValueError("Changed search")
    cases = pilot.pilot.intake()
    results = {}
    for k, review in summary["results"].items():
        case = cases[k]
        derived = catalog.child(case, original["results"][k]["feedback"])
        timing = case[1]["branches"][0]["timing"]["events"]
        results[k] = {}
        for start, b in review["replay"]["branches"].items():
            if not b["passed"]:
                continue
            label = f"{k}-{start}"
            curves = {
                "Original": _curves(case, case[1]["fit"]["parameters"]),
                "Refitted": _curves(
                    case, pilot.receipt(parent.ROOT, previous, label)["parameters"]
                ),
                "With curvature": _curves(
                    derived, pilot.receipt(catalog.ROOT, search, label)["parameters"]
                ),
            }
            results[k][start] = {
                i: {
                    n: _metrics(data[i], v["meal_onset_min"])
                    for n, data in curves.items()
                }
                for i, v in timing.items()
                if v["group_id"]
            }
            if k == KEY and start == "retained":
                render(curves, timing)
    return sealed_write(
        catalog.ROOT / "peaks.json",
        {
            "source": summary["artifact_sha256"],
            "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "results": results,
        },
    )


if __name__ == "__main__":
    print(run()["artifact_sha256"])
