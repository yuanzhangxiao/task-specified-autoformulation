"""Plot the December training cases and perturb the T2-hard meal gain."""

import argparse
import csv
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import candidate_fitting as fit
from autoformalism.research.trajectory_function_fitting import _Rollout
from autoformalism.staged_topology import content_hash
from scripts import audit_joint_domain as h
from scripts.run_joint_rehearsal import ROOT

# This descriptive analysis refers to specific events, coefficients and starts.
COMPLETED = "c77baaf2bcea1e3c610867c69749ee88508a51e211b9b502df0968ab0ad7d8fc"


def _load(source: Path, root: Path) -> dict:
    """Only the archived procedure used these particular coordinates and times."""
    plan = sealed_read(root / "response/plan.json")
    summary = sealed_read(root / "response/response.json")
    if not (
        sealed_read(source / "completed.json")["artifact_sha256"]
        == plan["source"]
        == COMPLETED
        and plan["training_only"] is True
        and summary["promotion_allowed"] is False
        and summary["plan"] == plan["artifact_sha256"]
    ):
        raise ValueError("Expected the archived full training study and its diagnostic")
    return summary


def report(source: Path, root: Path) -> None:
    """Regenerate the plot, single-coordinate perturbation and event tables."""
    import matplotlib.pyplot as plt

    with plt.rc_context():
        _render(source, root, plt)


def _render(source: Path, root: Path, plt) -> None:
    d = _load(source, root)
    x = d["parents"]["p01"]
    ink, teal, copper, grey = "#142D43", "#007A77", "#BD5427", "#516879"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.edgecolor": "#ABBFCA",
            "xtick.color": grey,
            "ytick.color": grey,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
        }
    )
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(12.4, 4.85), gridspec_kw={"width_ratios": [1.4, 1]}
    )
    fig.subplots_adjust(left=0.069, bottom=0.185, top=0.74, right=0.978, wspace=0.26)
    for z in ax, bx:
        z.grid(color="#DFE7ED", axis="y", lw=0.8)
        z.axhline(0, color=grey, lw=0.75)
        z.set_xlabel("Time (min)")
    ax.set_title(
        "A   T2-easy   /   Matched insulin response",
        loc="left",
        weight="bold",
        pad=14,
        fontsize=12,
    )
    bx.set_title(
        "B   T2-hard   /   Between-sample dip",
        loc="left",
        weight="bold",
        pad=14,
        fontsize=12,
    )
    fig.text(
        0.035,
        0.925,
        "Two ways a training fit can miss the insulin response",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.035,
        0.855,
        "Panel A compares training events 015 and 003. "
        "Panel B zooms in on the fitted curve for event 005 after a 150 g meal.",
        color=grey,
        fontsize=10.5,
    )

    c, train, s, a, b = h.load_parent(source, "t2-easy", 1)
    e = fit._Engine(c, s, train, a["support"], 100)
    e.set_resolution(8)

    def read(replay):
        f = replay["report"]["fit"]
        curves = e.replay({"parameters": f["parameters"]})[1]["curves"]
        pred = {r["trajectory_id"]: r["predicted"] for r in curves}
        if {k: content_hash(v) for k, v in pred.items()} != replay["curve_hashes"]:
            raise ValueError("Contrast replay changed")
        return np.subtract(pred["train_015"]["I"], pred["train_003"]["I"])

    t = np.array(train[15]["time"])
    obs = np.subtract(train[15]["targets"]["I"], train[3]["targets"]["I"])
    old = read(x["baseline"][-1])
    new = read(x["arms"]["gains"]["starts"][0]["replays"][-1])
    rate = read(x["arms"]["with_rate"]["starts"][0]["replays"][-1])
    ax.axvspan(30, 44, color="#E8EDF3", lw=0)
    ax.text(37, -5.25, "Infusion", fontsize=8, color=grey, ha="center")
    ax.plot(t, obs, c=ink, lw=2.2, label="Observed difference")
    ax.plot(t, old, c=copper, ls="--", lw=2, label="Original p01")
    ax.plot(t, new, c=teal, lw=2.2, label="Refitted input gains")
    for data, col in ((obs, ink), (new, teal)):
        ax.scatter([44], [data[44]], s=28, color=col, zorder=5)
        ax.annotate(
            f"{data[44]:.2f}",
            xy=(44, data[44]),
            xytext=(8, 6),
            textcoords="offset points",
            color=col,
            weight="bold",
        )
    ax.set(xlim=(20, 155), ylim=(-6, 19), ylabel="Insulin difference (pmol/L)")
    ax.legend(loc="upper right", frameon=False, fontsize=9)

    def save(name, header, values):
        with (root / name).open("w") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(values)

    save(
        "contrast.csv",
        ["minute", "observed", "original", "gains", "gains_plus_rate"],
        zip(t, obs, old, new, rate, strict=True),
    )

    c, ts, s, a, b = h.load_parent(source, "t2-hard", 0)
    e = fit._Engine(c, s, ts, a["support"], 100)
    e.set_resolution(8)
    m = _Rollout(s["graph"], s["formula"], ["I"], 2)
    row = e.rows[5]
    if row.trajectory_id != "train_005" or any(r.time != row.time for r in e.rows):
        raise ValueError("Mismatched replay grid")
    grid = np.unique(
        np.r_[h._grid(np.array(row.time), 16), h._grid(np.array(row.time[6:9]), 4096)]
    )
    p = a["attempts"][2]["parameters"]
    original = h._replay(m, row, p, grid)[0]

    changed = p | {"auto1b1": p["auto1b1"] * 0.995}
    trial = h._replay(m, row, changed, grid)[0]
    diagnostics = []
    for phase, u in (("original", a), ("retry", b)):
        for attempt in u["attempts"]:
            if attempt["stage"] != "protected":
                continue
            orig = attempt["parameters"]
            q = orig | {"auto1b1": orig["auto1b1"] * 0.995}
            f = fit._describe(e, *e.replay({"parameters": q}))
            minimum = min(h._replay(m, r, q, grid)[0].min() for r in e.rows)
            diagnostics.append(
                {
                    "phase": phase,
                    "start": attempt["start"],
                    "I_min": float(minimum),
                    "nmse": f["nmse"],
                    "reasons": f["reasons"],
                }
            )
    sealed_write(
        root / "perturbation.json",
        {
            "response": d["artifact_sha256"],
            "gain": "auto1b1",
            "factor": 0.995,
            "checks": diagnostics,
        },
    )
    bx.plot(grid, original, c=copper, lw=2.4, label="Original protected fit")
    bx.plot(grid, trial, c=teal, lw=2, ls="--", label="Meal gain 0.5% less negative")
    bx.axhspan(-0.35, 0, color="#FFF1EC", lw=0, zorder=-1)
    bx.scatter(
        [7],
        [original[np.where(grid == 7)[0][0]]],
        s=44,
        zorder=3,
        color="white",
        edgecolor=ink,
        lw=1.5,
        label="Fitted value at 7 min",
    )
    bx.set(xlim=(6.15, 7.45), ylim=(-0.35, 1.32), ylabel="Predicted insulin (pmol/L)")
    bx.scatter([grid[original.argmin()]], [original.min()], s=24, c=copper, zorder=4)
    bx.annotate(
        f"{original.min():.3f}",
        xy=(grid[original.argmin()], original.min()),
        xytext=(8, -9),
        textcoords="offset points",
        color=copper,
        weight="bold",
    )
    bx.legend(loc="upper center", frameon=False, fontsize=8.5)
    save(
        "domain-zoom.csv",
        ["minute", "protected", "weaker_meal_gain"],
        zip(grid, original, trial, strict=True),
    )
    fig.text(
        0.035,
        0.038,
        "Training diagnostics only. The coefficient change in B tests the source "
        "of the dip. The overall fit remains poor.",
        color=grey,
        fontsize=9.5,
    )
    fig.savefig(root / "response.png", dpi=165)
    fig.savefig(root / "response.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    rows = []
    for k, parent in d["parents"].items():
        for name, entries in [
            ("original", [parent["baseline"]]),
            ("orientation", [parent["orientation_control"]]),
        ] + [
            (name, [v["replays"] for v in arm["starts"]])
            for name, arm in parent["arms"].items()
        ]:
            for i, entry in enumerate(entries):
                for event, loss in entry[-1]["report"]["events"].items():
                    rows.append(
                        [
                            k,
                            name,
                            i if len(entries) > 1 else "",
                            event,
                            *[loss[n] for n in ("Gp", "I", "U")],
                        ]
                    )
    save("event-loss.csv", ["parent", "arm", "start", "event", "Gp", "I", "U"], rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    report(args.source, args.root)
