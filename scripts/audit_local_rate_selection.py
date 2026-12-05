"""Explain promotion outcomes with the original training-only selection gate."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_local_endpoint_rates as run

paths, check, prior = run.paths, run.check, run.prior


def _witnesses(model, events, target, scale):
    examples = {}
    for event in events:
        t = np.asarray(event["time"])
        y = np.asarray(event["targets"][target])
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                p = paths.predict(model, event, target)
                row = paths.prior.fixed.shapes.measure_shape(t, y, p, scale)
        except paths.prior.fixed.FIT_ERRORS as exc:
            examples[event["id"]] = {"error": str(exc)}
            continue
        i = int(np.argmax(abs(y - p)))
        examples[event["id"]] = {
            "features": row["features"],
            "witnesses": row["witnesses"],
            "largest_error": {
                "time": float(t[i]),
                "observed": float(y[i]),
                "predicted": float(p[i]),
            },
        }
    return examples


def _membership(rows, ids):
    return {tuple(r) for r in rows if r[0] in ids}


def frequency(total):
    return [
        {"event": e, "feature": feature, "count": count}
        for (e, feature), count in sorted(
            total.items(), key=lambda item: (-item[1], item[0])
        )
    ]


def audit(public: Path, root: Path) -> dict:
    """Explain every local candidate using fitting and selection events."""
    plan, choice = (sealed_read(root / n) for n in ("plan.json", "choice.json"))
    check(
        choice["plan"] == plan["artifact_sha256"]
        and plan["train_sha256"] == prior._hash(public / "train.json"),
        "Wrong training source or experiment",
    )
    (target,) = read_seal(public / "specification.json")["targets"]
    data = paths.prior.fixed.pilot.load_rows(public, "train")
    folds, receipts = {}, {}
    for key, fold in choice["folds"].items():
        folder = root / key.split("_")[0]
        roster = sealed_read(folder / "roster.json")
        search = sealed_read(folder / "search.json")
        panels = fold["events"]
        check(
            roster["plan"] == plan["artifact_sha256"]
            and roster["events"] == panels["fitting"]
            and search["roster"] == roster["artifact_sha256"],
            "Wrong search lineage",
        )
        receipts[key] = search["artifact_sha256"]
        options = {
            k: v
            for k, v in search["outcomes"].items()
            if v.get("reversed")
            and v["eligible"]
            and k not in search["overlap_verified"]
        }
        if not options:
            folds[key] = {"n": 0}
            continue
        f, s = ([data[i] for i in panels[p]] for p in ("fitting", "selection"))
        fids, sids = set(panels["fitting"]), set(panels["selection"])
        check(
            not fids & sids and all(i.startswith("train_") for i in fids | sids),
            "Expected disjoint training panels",
        )
        scale = float(np.std(np.concatenate([r["targets"][target] for r in f])))
        rows = {}
        models = {"parent": fold["scalar"]["selected_model"]}
        models.update(
            {
                k: sealed_read(folder / "fits" / f"{k}.json")["result"]["model"]
                for k in options
            }
        )
        for k, model in models.items():
            measured = {
                p: paths._panel(model, events, target, scale)[0]
                for p, events in (("fitting", f), ("selection", s))
            }
            rows[k] = {
                **measured,
                "start": "incumbent",
                "kind": "retain" if k == "parent" else "lag",
                "cost": 0 if k == "parent" else 5,
                "turns_reproduced": True,
            }
            if k in options:
                check(
                    measured["fitting"]["mean_nmse"] == options[k]["fit_nmse"],
                    "Fitting replay changed",
                )
        verdict = paths.prior.selection_policy.select_forecasts(rows, ["incumbent"])
        accepted = (set(verdict["strict"]) | set(verdict["eligible_improvements"])) - {
            "parent"
        }
        actual = {
            k.removeprefix("local/")
            for k in fold["expanded"]["eligible_revisions"]
            if k.startswith("local/")
        }
        check(actual == accepted, "Promotion outcomes changed")
        largest = min(
            options, key=lambda k: (-options[k]["realized"], options[k]["fit_nmse"], k)
        )
        info, counts, failed, lost = {}, Counter(), Counter(), Counter()
        for k in options:
            v = verdict["diagnostics"][k]
            sf = _membership(v["failed_features"], sids)
            lack = _membership(v["lost"], sids)
            counts.update(
                {
                    "nmse_within_limit": all(
                        x is not None and x <= prior.LIMIT
                        for x in v["mean_nmse"].values()
                    ),
                    "all_selection_shapes_pass": not sf and not v["failed_forecasts"],
                    "preserves_all_parent_features": not v["lost"],
                    "repairs_any_parent_feature": bool(v["repaired"]),
                    "turns_pass": v["turns_reproduced"],
                    "promoted": k in accepted,
                }
            )
            failed.update(sf)
            lost.update(lack)
            info[k] = {**v, "failed_selection_features": [list(p) for p in sorted(sf)]}

        available = {
            k: v["mean_nmse"]["selection"]
            for k, v in info.items()
            if v["mean_nmse"]["selection"] is not None
        }
        best_id = min(available, key=lambda k: (available[k], k), default=None)
        folds[key] = {
            "n": len(options),
            "target": target,
            "panels": {"fitting": panels["fitting"], "selection": panels["selection"]},
            "best_fitting_id": largest,
            "counts": dict(counts),
            "most_frequent_failures": frequency(failed),
            "most_frequent_lost": frequency(lost),
            "lowest_selection_nmse": {
                "id": best_id,
                "nmse": available.get(best_id),
            },
            "fitting_best": info[largest],
            "parent_selection_nmse": rows["parent"]["selection"]["mean_nmse"],
            "selection_witnesses": {
                "fitting_best": _witnesses(models[largest], s, target, scale),
                "parent": _witnesses(models["parent"], s, target, scale),
            },
            "per_candidate": info,
        }
    return sealed_write(
        root / "selection-audit.json",
        {
            "protocol": "local-rate-postselection-1",
            "choice": choice["artifact_sha256"],
            "plan": plan["artifact_sha256"],
            "search": receipts,
            "code": prior._hash(Path(__file__)),
            "folds": folds,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("public", "root"):
        parser.add_argument("--" + key, type=Path, required=True)
    r = audit(**vars(parser.parse_args()))
    print(json.dumps({k: v["n"] for k, v in r["folds"].items()}))


if __name__ == "__main__":
    main()
