"""Test whether one frozen insulin vector reproduces both split-meal peak lists."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_conditional_insulin_fit as trial

SPLITS = ("train_009", "train_010")
GRIDS = (1, 4)


def role_of(event: str, panel: dict) -> str:
    """Identify the unique role of the event for the fitted vector."""
    roles = [
        role
        for role, key in (
            ("fit", "fit_ids"),
            ("selection", "selection_ids"),
            ("omitted", "assessment_ids"),
        )
        if event in panel[key]
    ]
    if len(roles) != 1:
        raise ValueError("Expected one experimental role for this event")
    return roles[0]


def compare_vector(model: dict, rows: dict, panel: dict, variances: dict) -> dict:
    """Evaluate one coefficient vector at both resolutions on both *same* events."""
    cases, passed = {}, {}
    for event in SPLITS:
        row = rows[event]
        detail = {"role": role_of(event, panel)}
        for source in trial.engine.SOURCES:
            grid = {}
            for refinement in GRIDS:
                pred = trial.engine.predict(
                    model,
                    row,
                    source,
                    substeps=refinement * model["reference"]["substeps"],
                )
                metrics = trial.prior.scores.measure(row, pred, variances)
                if (
                    metrics["meal_count"] != 2
                    or len(metrics["prominent_peaks"]["observed"]) != 2
                ):
                    raise ValueError(
                        "Expected two meals and two observed insulin peaks"
                    )
                grid[str(refinement)] = {
                    **metrics["prominent_peaks"],
                    "pass": metrics["all_prominent_peaks"],
                }
            detail[source] = grid
        cases[event] = detail
    for source in trial.engine.SOURCES:
        distinct = [
            ev for ev, c in cases.items() if all(m["pass"] for m in c[source].values())
        ]
        passed[source] = {"events": distinct, "both": len(distinct) == len(SPLITS)}
    return {"events": cases, "matched_on_both_grids": passed}


def verified_fit(receipt: dict, decision: dict, start: str, plan: dict, parent: dict):
    """Validate every restart against the sealed parent, local receipt and decision."""
    model = receipt["value"]
    expected = decision["starts"]["measured"][start]
    frozen = set(parent["value"]["parameters"]) - set(model["free_parameters"])
    if (
        receipt["inputs"]
        != {
            "fold": decision["fold"],
            "parent": parent["artifact_sha256"],
            "plan": plan["artifact_sha256"],
            "source": "measured",
            "start": start,
        }
        or model["fit_ids"] != decision["fit_ids"]
        or model["fit_source"] != "measured"
        or model["fit_start"] != start
        or model["budget"] != plan["budget_per_start"]
        or any(model[k] != v for k, v in expected.items())
        or any(
            model["parameters"][k] != parent["value"]["parameters"][k] for k in frozen
        )
        or (
            decision["winners"]["measured"] == start
            and decision["chosen_sha256"]["measured"] != receipt["artifact_sha256"]
        )
    ):
        raise ValueError("Archived restart disagrees with the fitted fold")
    return model


def run(root: Path, source: Path = trial.prior.DEFAULT) -> dict:
    """Summarize every measured-glucose fit, independent of which start won."""
    plan, choices, summary = (
        sealed_read(root / f"{s}.json") for s in ("plan", "choices", "summary")
    )
    rows = trial.prior.primary.prior.base.load_rows()
    old, upstream = trial.source_plan(source, rows)
    if (
        plan["protocol"] != "t2-conditional-insulin-fit-v1"
        or old["artifact_sha256"] != plan["prior_plan"]
        or upstream["decisions"] != plan["prior_decisions"]
        or old["panels"] != plan["panels"]
        or old["training_sha256"] != plan["training_sha256"]
        or list(trial.engine.STARTS) != plan["starts"]
        or not summary["plan"] == choices["plan"] == plan["artifact_sha256"]
        or summary["choices"] != choices["artifact_sha256"]
        or set(choices["decisions"]) != set(plan["panels"])
        or any(
            sha256(Path(trial.__file__).with_name(n).read_bytes()).hexdigest() != h
            for n, h in plan["code"].items()
        )
    ):
        raise ValueError("Training inputs or experiment changed")
    vectors = {}
    for fold, panel in plan["panels"].items():
        d = sealed_read(root / "decisions" / f"{fold}.json")
        old_dec, parent = trial.parent_for(
            source, fold, upstream["decisions"][fold], panel
        )
        if (
            d["artifact_sha256"] != choices["decisions"][fold]
            or d["parent"] != parent["artifact_sha256"]
            or d["plan"] != plan["artifact_sha256"]
            or old_dec["variances"] != d["variances"]
            or d["fold"] != fold
            or any(d[k] != v for k, v in panel.items())
            or summary["decisions"][fold]
            != {k: v for k, v in d.items() if k != "events"}
        ):
            raise ValueError("Could not verify fold decision")
        for start in trial.engine.STARTS:
            receipt = sealed_read(root / "fits" / fold / f"measured-{start}.json")
            model = verified_fit(receipt, d, start, plan, parent)
            vectors[f"{fold}/{start}"] = {
                "winner": d["winners"]["measured"] == start,
                "fit": receipt["artifact_sha256"],
                **compare_vector(model, rows, panel, d["variances"]),
            }
    matches = {
        src: {
            event: [
                v
                for v, r in vectors.items()
                if event in r["matched_on_both_grids"][src]["events"]
            ]
            for event in SPLITS
        }
        | {
            "both": [
                v for v, r in vectors.items() if r["matched_on_both_grids"][src]["both"]
            ]
        }
        for src in trial.engine.SOURCES
    }
    return sealed_write(
        root / "restart-peaks.json",
        {
            "summary": summary["artifact_sha256"],
            "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "selection_changed": False,
            "refitted": False,
            "vectors": vectors,
            "matches": matches,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.DEFAULT)
    parser.add_argument("--source", type=Path, default=trial.prior.DEFAULT)
    args = parser.parse_args()
    print(run(args.root, args.source)["matches"])
