"""Audit which selection checks the additional range-constrained fits meet."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import audit_local_rate_selection as previous
from scripts import run_range_constrained_rates as run


def _fold(events, options, models, parent, data, target, scale, accepted):
    """Apply the unchanged selection gate to the original equations on both panels."""
    f, s = ([data[i] for i in events[p]] for p in ("fitting", "selection"))
    sids = set(events["selection"])
    run.check(
        not set(events["fitting"]) & sids
        and all(i.startswith("train_") for i in set(events["fitting"]) | sids),
        "Expected disjoint training panels",
    )
    rows = {}
    for k, model in ({"parent": parent} | models).items():
        is_parent = k == "parent"
        measured = {
            p: run.paths._panel(model, panel, target, scale)[0]
            for p, panel in (("fitting", f), ("selection", s))
        }
        rows[k] = measured | {
            "kind": "retain" if is_parent else "lag",
            "cost": 0 if is_parent else 5,
            "start": "incumbent",
            "turns_reproduced": True,
        }
        if not is_parent:
            run.check(
                measured["fitting"]["mean_nmse"] == options[k]["fit_nmse"],
                "Original-equation fitting replay changed",
            )
    verdict = run.paths.prior.selection_policy.select_forecasts(rows, ["incumbent"])
    run.check(
        accepted
        == (set(verdict["strict"]) | set(verdict["eligible_improvements"]))
        - {"parent"},
        "Selection eligibility differs from the frozen decision",
    )
    counts = Counter()
    lost = Counter()
    failed = Counter()
    info = {}
    for k in options:
        row = verdict["diagnostics"][k]
        missed = previous._membership(row["failed_features"], sids)
        lost.update(previous._membership(row["lost"], sids))
        failed.update(missed)
        counts.update(
            {
                "nmse_within_limit": all(
                    x is not None and x <= run.prior.LIMIT
                    for x in row["mean_nmse"].values()
                ),
                "all_selection_shapes_pass": not missed and not row["failed_forecasts"],
                "preserves_all_parent_features": not row["lost"],
                "repairs_any_parent_feature": bool(row["repaired"]),
                "promoted": k in accepted,
            }
        )
        info[k] = row | {"failed_selection_features": sorted([list(t) for t in missed])}
    ordered = [
        (i["mean_nmse"]["selection"], k)
        for k, i in info.items()
        if i["mean_nmse"]["selection"] is not None
    ]
    nmse, winner = min(ordered) if ordered else (None, None)
    strongest = min(
        options, key=lambda k: (-options[k]["realized"], options[k]["fit_nmse"], k)
    )
    return {
        "n": len(options),
        "counts": dict(counts),
        "panels": {"fitting": events["fitting"], "selection": events["selection"]},
        "most_frequent_failures": previous.frequency(failed),
        "most_frequent_lost": previous.frequency(lost),
        "best_fitting_id": strongest,
        "fitting_best": info[strongest],
        "per_candidate": info,
        "lowest_selection_nmse": {"id": winner, "nmse": nmse},
        "parent_selection_nmse": rows["parent"]["selection"]["mean_nmse"],
        "selection_witnesses": {
            "fitting_best": previous._witnesses(models[strongest], s, target, scale),
            "parent": previous._witnesses(parent, s, target, scale),
        },
    }


def audit(public: Path, root: Path):
    """Use sealed fitting and selection evidence to explain new promotions."""
    plan, choice = (sealed_read(root / n) for n in ("plan.json", "choice.json"))
    run.check(
        plan["protocol"] == "range-constrained-rates-1"
        and plan["artifact_sha256"] == choice["plan"]
        and plan["train_sha256"] == run.prior._hash(public / "train.json"),
        "Wrong training data or experiment",
    )
    (target,) = read_seal(public / "specification.json")["targets"]
    data = run.paths.prior.fixed.pilot.load_rows(public, "train")
    folds, references = {}, {}
    for name, fold in choice["folds"].items():
        path = root / name.split("_")[0]
        roster = sealed_read(path / "roster.json")
        search = sealed_read(path / "search.json")
        run.check(
            roster["plan"] == plan["artifact_sha256"]
            and search["roster"] == roster["artifact_sha256"]
            and roster["events"] == fold["events"]["fitting"],
            "Wrong fitting provenance",
        )
        references[name] = search["artifact_sha256"]
        options = {
            k: r
            for k, r in search["outcomes"].items()
            if r.get("reversed")
            and r["eligible"]
            and k not in search["overlap_verified"]
        }
        if options:
            models = {
                k: sealed_read(path / "fits" / f"{k}.json")["result"]["model"]
                for k in options
            }
            accepted = {
                k.removeprefix("range/")
                for k in fold["expanded"]["eligible_revisions"]
                if k.startswith("range/")
            }
            scale = float(
                np.std(
                    np.concatenate(
                        [data[e]["targets"][target] for e in roster["events"]]
                    )
                )
            )
            folds[name] = _fold(
                fold["events"],
                options,
                models,
                fold["scalar"]["selected_model"],
                data,
                target,
                scale,
                accepted,
            )
        else:
            folds[name] = {"n": 0}
    return sealed_write(
        root / "selection-audit.json",
        {
            "protocol": "range-fit-selection-audit-1",
            "choice": choice["artifact_sha256"],
            "plan": plan["artifact_sha256"],
            "search": references,
            "folds": folds,
            "code": run.local._code(previous)
            | {Path(__file__).name: run.prior._hash(Path(__file__))},
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("public", "root"):
        parser.add_argument("--" + key, type=Path, required=True)
    print(
        json.dumps(
            {k: r["n"] for k, r in audit(**vars(parser.parse_args()))["folds"].items()}
        )
    )


if __name__ == "__main__":
    main()
