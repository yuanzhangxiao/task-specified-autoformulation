"""Compare competing transfer hypotheses from masked public training events."""

from __future__ import annotations

import argparse
import hashlib
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import blind_transfer as experiment
from autoformalism.research import (
    common_balance,
    discovery_checks,
    discovery_transfers,
    isolated_store,
    trajectory_function_fitting,
)
from autoformalism.staged_topology import content_hash
from scripts import run_automatic_construction as base
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/blind-transfer-20261217")
PACKETS = tuple(sorted(base.PUBLIC.glob("phase_c_detention_*_v1")))

# Single manual survey adapter for both treatments, both noise settings.
# No field encodes connectivity. A and B are potential sender and measured store.
COLUMNS = {
    "inflow_up": "u1",
    "inflow_down": "u2",
    "area_up": "a1",
    "area_down": "a2",
    "initial_up": "x0",
    "h_down": "y",
    "crest_up": "b1",
    "crest_down": "b2",
    "warning_depth": "w",
}
SURVEY = {
    "source": {
        "level": "x",
        "area": "a1",
        "threshold": "b1",
        "inflow": "u1",
        "initial": "x0",
    },
    "sink": {
        "level": "y",
        "area": "a2",
        "threshold": "b2",
        "inflow": "u2",
        "initial": "y",
    },
    "warning": "w",
}


def masked(packet: Path) -> list[dict]:
    """Remove task, condition, wording and original column names before fitting."""
    rows = []
    for raw in base.events(packet, "train"):
        fields = ("inputs", "targets", "covariates", "auxiliaries")
        if set.union(*(set(raw[k]) for k in fields)) != COLUMNS.keys():
            raise ValueError("Incompatible public survey fields")
        rows.append(
            {
                "trajectory_id": raw["trajectory_id"],
                "time": raw["time"],
                **{k: {COLUMNS[n]: v for n, v in raw[k].items()} for k in fields},
            }
        )
    return rows


def _digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _experiment(root: Path, *, diverse: bool = False) -> dict:
    """Bind each immutable fold to the procedure, role mapping and data."""
    modules = [
        experiment,
        common_balance,
        isolated_store,
        discovery_transfers,
        discovery_checks,
        trajectory_function_fitting,
        base,
    ]
    cases = {}
    for packet in PACKETS:
        rows = masked(packet)
        cases[content_hash(rows)] = rows
    if len(cases) != 4:
        raise ValueError("Expected four distinct training panels")
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "public-blind-transfer-2",
            "shortlist": (
                "Exploratory sensitivity after the ranked study. Include the "
                "best candidate per measured-store outlet law, then fill "
                "remaining places in interval-error order."
                if diverse
                else "Ranked baseline. Lowest interval errors within each family."
            ),
            "adapter": COLUMNS,
            "survey": SURVEY,
            "training": sorted(cases),
            "runtime": _runtime(),
            "source": {m.__name__: _digest(m.__file__) for m in modules},
            "script": _digest(__file__),
            "budget_per_fit": experiment.BUDGET,
            "fits_per_arm_per_fold": experiment.LIMIT,
            "adequacy_nmse": experiment.MEAN_LIMIT,
            "error_sd_fractions": list(experiment.ALLOWANCES),
            "assumptions": (
                "Exact initial levels, constant surveyed areas and piecewise-linear "
                "volumetric inputs. Local balance allows no other source and only "
                "nonnegative discharge. Errors are hypothetical pointwise allowances. "
                "Prediction uses candidate positive-excess powers from 1 to 2. "
                "No conditional bound proves a specific transfer or its absence."
            ),
            "selection": (
                "Fit up to six shortlisted candidates per family on every "
                "complement. Select by fitting NMSE, then fewer coefficients, then "
                "family name. Compare equal-event means of post-start squared errors "
                "normalized by each complement variance. Prefer an adequate simpler "
                "prediction within one percent SD of the best normalized RMSE unless "
                "the pointwise local ceiling fails. Repeat at ten percent SD."
            ),
        },
    )
    choices = {}
    for key, rows in sorted(cases.items()):
        folds = []
        for omit in [r["trajectory_id"] for r in rows] + [None]:
            result = checkpoint(
                root,
                f"{key}-{omit or 'all'}",
                content_hash([plan, key, omit]),
                partial(experiment.fold, SURVEY, rows, omit, diverse=diverse),
            )
            if omit is not None:
                folds.append(result)
        choices[key] = experiment.decide(
            experiment.local_ceiling(SURVEY, rows), folds, result
        )
        print(key[:12], choices[key]["decision"], choices[key]["nmse"], flush=True)
    return sealed_write(
        root / "decisions.json", {"plan": plan["artifact_sha256"], "cases": choices}
    )


def review(root: Path) -> dict:
    """Read the public connectivity clauses only after locking all decisions."""
    from autoformalism.research.basin_construction_assessment import (
        COUPLED_QUOTES,
        ISOLATION_QUOTE,
    )

    plan = sealed_read(root / "plan.json")
    locked = sealed_read(root / "decisions.json")
    index = {p: content_hash(masked(p)) for p in PACKETS}
    if (
        plan["artifact_sha256"] != locked["plan"]
        or sorted(index.values()) != plan["training"]
        or set(index.values()) != locked["cases"].keys()
    ):
        raise ValueError("Training schedule or decision lock changed")
    tasks = {}
    for packet, key in index.items():
        text = " ".join((packet / "proposer_prompt.txt").read_text().split())
        labels = {"isolated": ISOLATION_QUOTE, "linked": COUPLED_QUOTES[1]}
        matches = [label for label, statement in labels.items() if statement in text]
        if len(matches) != 1:
            raise ValueError("Missing or conflicting connectivity statements")
        label = matches[0]
        choice = locked["cases"][key]["decision"]
        tasks[packet.name] = {
            "case": key,
            "label": label,
            "decision": choice,
            "quote": labels[label],
            "match": None if choice == "undetermined" else choice == label,
        }
    return sealed_write(
        root / "review.json", {"lock": locked["artifact_sha256"], "tasks": tasks}
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument(
        "--diverse", action="store_true", help="Exploratory sensitivity"
    )
    parser.add_argument(
        "--review", action="store_true", help="Read public labels only after lock"
    )
    args = parser.parse_args()
    suffix = "diverse" if args.diverse else "ranked"
    root = args.root or ROOT.with_name(f"{ROOT.name}-{suffix}")
    with _lock(root):
        _experiment(root, diverse=args.diverse)
        if args.review:
            result = review(root)
            for task, item in result["tasks"].items():
                print(task, item["decision"], item["match"])


if __name__ == "__main__":
    main()
