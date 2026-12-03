"""Show why the original selection events favored different temperature laws."""

import argparse
from pathlib import Path

from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import fit_hard_public_proposals as study


def render(root: Path, destination: Path) -> Path:
    """Plot the eight-event fit forecasts and the refit on the decisive event."""
    plan = sealed_read(root / "plan.json")["result"]
    frozen = sealed_read(root / "frozen.json")["result"]
    if plan["training_files"]["train.json"] != study._file_hash(
        study.PUBLIC / "train.json"
    ):
        raise ValueError("Pulse data differ from the original fitting packet")
    rows = study.discovery.load_rows(study.PUBLIC, "train")
    target, units = study.discovery.metadata(study.PUBLIC)
    names = sorted(set(units) - {target})
    cases = [
        ("train_001", "8 fitting events", "Feed concentration pulse"),
        ("train_005", "8 fitting events", "Feed temperature pulse"),
        ("train_001", "12 fitting events", "Feed concentration pulse"),
    ]
    figure = Figure(figsize=(12, 3.9), layout="constrained")
    axes = figure.subplots(1, len(cases))
    for ax, (event, stage, title) in zip(axes, cases, strict=True):
        row = rows[event]
        is_screen = stage == "8 fitting events"
        if event not in plan["split"]["selection"]:
            raise ValueError("Expected an original selection event")
        ax.plot(
            row["time"], row["targets"][target], color="#213346", lw=2, label="Observed"
        )
        for seed, color, style in [
            ("seed-100", "#ae6128", ":"),
            ("seed-102", "#007a73", "--"),
        ]:
            model = plan["transcriptions"]["models"][seed] | {
                "target_domain": "positive"
            }
            fit = (
                frozen["all_screened"][seed]["fit"]
                if is_screen
                else frozen["refits"][seed]["refit12"]
            )
            forecast = study.predict(
                model,
                names,
                fit["parameters"],
                study._inputs({event: row}, target),
                frozen["scale"],
            )
            ax.plot(
                row["time"],
                forecast[event]["values"],
                color=color,
                ls=style,
                lw=2,
                label=seed.replace("seed-", "Seed "),
            )
        status = "excluded from fit" if is_screen else "included in refit"
        ax.set(title=f"{title}\n{event} · {status}", xlabel="Time (public grid)")
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["right", "top"]].set_visible(False)
    lower = min(axes[i].get_ylim()[0] for i in [0, 2])
    upper = max(axes[i].get_ylim()[1] for i in [0, 2])
    for i in [0, 2]:
        axes[i].set_ylim(lower, upper)
    axes[0].set_ylabel("Reactor temperature (K)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=155)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, default=study.ROOT)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("output/cstr-hard-training-selection-cv/training-pulses.png"),
    )
    args = parser.parse_args()
    print(render(args.fits, args.out))
