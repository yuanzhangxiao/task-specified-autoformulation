"""Plot paired training curves and matched meal residuals from verified receipts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts import readout_transfer_screen as s

COLORS = {"anchor": "#536A89", "deterministic": "#007F72", "gpt_oss": "#BD501C"}
LABELS = {
    "anchor": "Original search",
    "deterministic": "Best new deterministic",
    "gpt_oss": "Best new GPT-OSS",
}


def _panel(root, base, name, row, key):
    if key == "anchor":
        return base["common"]["starts"]
    for arm, entry in row["arms"].items():
        if any(t.get("key") == key and not t["reused"] for t in entry["slots"]):
            return {
                start: s.f.sealed_read(
                    root / "reviews" / f"{name}-{start}-{arm}-{key}.json"
                )["result"]
                for start in s.f.STARTS
            }
    raise ValueError("No review found")


def winners(root, name, base, row):
    """Plot the best new proposal in each arm, showing the fallback separately."""
    options = {"anchor": "anchor"}
    for arm, record in row["arms"].items():
        scores = {
            r["key"]: row["candidates"][r["key"]]["worst"]
            for r in record["slots"]
            if "key" in r and row["candidates"][r["key"]]["worst"] is not None
        }
        if scores:
            options[arm] = min(scores, key=scores.get)
    result = {}
    for arm, key in options.items():
        if key is None or key in result:
            continue
        trials = _panel(root, base, name, row, key)
        for start, review in trials.items():
            if (
                not review["curves"]
                or review["per_target"]
                != row["candidates"][key]["starts"][start]["per_target"]
            ):
                raise ValueError("Review does not match recorded scores")
        result[key] = (arm, trials)
    return result


def event_changes(reference: dict, proposal: dict) -> dict:
    """Expose event regressions hidden by an improvement in panel-average U."""
    before = reference["event_targets"]
    after = proposal["event_targets"]
    if before.keys() != after.keys() or any(not k.startswith("train_") for k in before):
        raise ValueError("Unmatched training roster")
    return {k: after[k]["U"] - before[k]["U"] for k in sorted(before)}


def evidence(root, name, base, row):
    """Separate proposal availability, paired fitting, regression and admission."""
    arms = {}
    anchor = row["candidates"]["anchor"]["worst"]
    for arm, options in row["arms"].items():
        accepted = {}
        for slot in options["slots"]:
            if "key" not in slot:
                continue
            key = slot["key"]
            candidate = row["candidates"][key]
            if candidate["worst"] is None:
                continue
            trials = _panel(root, base, name, row, key)
            changes = {
                k: event_changes(base["common"]["starts"][k], trial)
                for k, trial in trials.items()
            }
            accepted[key] = {
                "terms": candidate["terms"],
                "worst": candidate["worst"],
                "delta_U_by_start": changes,
                "regressions_both_starts": [
                    k
                    for k in changes[s.f.STARTS[0]]
                    if all(change[k] > 1e-10 for change in changes.values())
                ],
            }
        missing = all(r["status"] == "no_valid_reply" for r in options["slots"])
        arms[arm] = {
            "status": "missing_response"
            if missing
            else ("paired" if accepted else "no_paired_extension"),
            "best_new_worst": min(
                (r["worst"] for r in accepted.values()), default=None
            ),
            "paired_proposals": accepted,
            "policy_fallback_or_choice": options["selected"],
            "attempts": options["attempts"],
        }
    return {
        "automatic_trigger": row["automatic_trigger"],
        "upstream_issues": row["upstream_issues"],
        "anchor_worst": anchor,
        "arms": arms,
        "promoted": False,
    }


def _meal(ax, lower, id_, panel):
    """Show the retained start and mark each curve's largest post-initial error."""
    baseline = None
    for arm, results in panel.values():
        (curve,) = (
            r for r in results["retained"]["curves"] if r["trajectory_id"] == id_
        )
        t = np.asarray(curve["time"])
        y = np.asarray(curve["observed"]["U"])
        prediction = np.asarray(curve["predicted"]["U"])
        err = prediction - y
        if baseline is None:
            baseline = t, y
            ax.plot(t, y, color="#202C39", lw=2.8, label="Observed", zorder=2)
            lower.axhline(0, lw=1, color="#8B98A5")
        elif not np.array_equal(baseline, (t, y)):
            raise ValueError("Mismatched curves")
        style = {
            "color": COLORS[arm],
            "ls": "--" if arm == "anchor" else "-",
            "lw": 1.8,
        }
        ax.plot(t, prediction, **style, label=LABELS[arm])
        lower.plot(t, err, **style)
        i = np.argmax(abs(err[1:])) + 1
        lower.scatter(t[i], err[i], color=COLORS[arm], s=25, zorder=5)
    ax.tick_params(labelbottom=False)
    ax.set_ylim(0, 12.5)
    lower.set_xlabel("Time (min)")
    for a in (ax, lower):
        a.grid(axis="y", color="#E6EBF0")
        a.set_axisbelow(True)
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=6)
        a.set_xticks(np.arange(0, 301, 60))
        a.set_xlim(0, 300)


def plot(root: Path):
    """Use the sole automatically triggered parent with the same two events."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = s.f.sealed_read(root / "summary.json")
    plan = s.f.sealed_read(root / "comparison_plan.json")
    shared = s.f.sealed_read(root / "deterministic_plan.json")
    intake = s.f.sealed_read(root / "requests.json")
    screen = s.f.sealed_read(root / "screen.json")
    if (
        summary["plan"] != plan["artifact_sha256"]
        or plan["shared"] != shared["artifact_sha256"]
        or shared["request_id"] != intake["artifact_sha256"]
        or intake["screen"] != screen["artifact_sha256"]
    ):
        raise ValueError("Unmatched report inputs")
    records = {}
    for name, row in summary["parents"].items():
        if "skip" in row:
            records[name] = row
            continue
        base = screen["parents"][name]
        records[name] = evidence(root, name, base, row)
        if not row.get("automatic_trigger"):
            continue
        panel = winners(root, name, base, row)
        fig, axes = plt.subplots(
            2, 2, figsize=(11.5, 6.6), height_ratios=(1.3, 1), sharey="row"
        )
        fig.subplots_adjust(
            top=0.77, bottom=0.16, left=0.095, right=0.965, hspace=0.2, wspace=0.12
        )
        fig.text(
            0.095,
            0.94,
            f"{name}    Glucose disposal after a 90 g or 150 g meal",
            fontsize=17,
            weight="bold",
            color="#202C39",
        )
        fig.text(
            0.095,
            0.893,
            "Training events   ·   First start   ·   Fixed insulin and glucose curves",
            fontsize=11,
            color="#425569",
        )
        for j, (event, g) in enumerate([("train_003", 90), ("train_005", 150)]):
            ax, lower = axes[:, j]
            _meal(ax, lower, event, panel)
            ax.set_title(
                f"{g} g meal    ·    {event}", loc="left", fontsize=12, weight="bold"
            )
        axes[0, 0].set_ylabel("Disposal (mg/kg/min)")
        axes[1, 0].set_ylabel("Prediction error")
        bound = max(abs(x) for x in axes[1, 0].get_ylim())
        axes[1, 0].set_ylim(-bound, bound)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(0.081, 0.881),
            frameon=False,
            ncol=4,
            fontsize=10,
        )
        fig.text(
            0.095,
            0.038,
            "Errors are predicted minus observed. Dots mark the largest absolute "
            "error after time zero. New proposals are shown even if rejected.",
            color="#425569",
            fontsize=10,
        )
        fig.savefig(root / f"{name}-meals.png", dpi=170)
        plt.close(fig)
    s.f.sealed_write(
        root / "feedback.json",
        {
            "summary": summary["artifact_sha256"],
            "scope": (
                "diagnostic training event deltas versus the common ordered anchor"
            ),
            "parents": records,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=s.ROOT)
    plot(cli.parse_args().root)
