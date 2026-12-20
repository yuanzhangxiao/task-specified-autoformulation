"""Read held measurements only after all forecasts have been sealed."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.graph_release import release

from . import panel


def summarize(records):
    output = defaultdict(list)
    for e in records:
        for k, v in e["scores"].items():
            output[k].append(v)
    result = {}
    for k, all_scores in sorted(output.items()):
        a = [x for x in all_scores if x is not None]
        control = "box" + ("-" + k.split("-")[1] if "-" in k else "")
        paired = [(row["scores"].get(k), row["scores"].get(control)) for row in records]
        diffs = [x - y for x, y in paired if x is not None and y is not None]
        result[k] = {
            "completed": len(a),
            "requested": len(records),
            "mean": float(np.mean(a)) if a else None,
            "median": float(np.median(a)) if a else None,
            "max": max(a, default=None),
            "control": control,
            "paired": len(diffs),
            "better": sum(x < 0 for x in diffs),
            "delta": float(np.mean(diffs)) if diffs else None,
        }
    return result


def evaluate(root, paths):
    with _lock(root):
        lock = sealed_read(root / "decisions.json")
        plan = sealed_read(root / "plan.json")
        saved = sealed_read(root / "issued.json")
        manifest = parents.manifest(paths)
        labels = {p + "/" + k for p, folds in manifest.items() for k in folds}
        if (
            plan["artifact_sha256"] != lock["plan"]
            or saved["lock"] != lock["artifact_sha256"]
            or plan["config"]["public"] != manifest
            or plan["code"] != panel.identity()
            or set(saved["records"]) != labels
            or set(lock["records"]) != labels
        ):
            raise ValueError("Incompatible forecast manifest")
        forecast = {}
        for label, stamp in saved["records"].items():
            values = sealed_read(root / label / "forecasts.json")["value"]
            if content_hash(values) != stamp:
                raise ValueError("Forecast changed")
            forecast[label] = values
        folds = {}
        records = []
        for p in sorted(paths):
            data = {r["trajectory_id"]: r["targets"] for r in release.packet(p)[1]}
            for key, fold in sorted(manifest[p.name].items()):
                label = p.name + "/" + key
                trial = panel.read_decision(root, lock, label)
                first = trial["records"]["initial-cubic"]["model"]
                target = first["target"]
                sd = first["scales"]["output"]
                if sd <= 0:
                    raise ValueError("Zero fitting variance")
                folds[label] = {"chosen": trial["chosen"], "fit": {}}
                for arm, item in trial["records"].items():
                    if "model" not in item:
                        folds[label]["fit"][arm] = item
                        continue
                    m = item["model"]
                    if m["target"] != target or m["scales"]["output"] != sd:
                        raise ValueError("Different scoring targets or scales")
                    folds[label]["fit"][arm] = {
                        "fit": m["training_nmse"],
                        "converged": m["converged"],
                        "risk": m["optimizer"]["selection"]["risk"],
                        "extra_evals": m["work"].get("additional_evaluations", 0),
                        "radius": item["evidence"]["max_error_bound"],
                        "outside": item["evidence"]["outside_fraction"],
                    }
                if set(forecast[label]) != set(fold["omit"] or data):
                    raise ValueError("Missing event")
                for event, record in forecast[label].items():
                    if (
                        record["chosen"] != trial["chosen"]
                        or record["attempts"].keys() != trial["records"].keys()
                    ):
                        raise ValueError("Missing arm or different selection")
                    expected = np.array(data[event][target])
                    scores = {}
                    for k, detail in record["attempts"].items():
                        scores[k] = None
                        if "values" in detail:
                            y = np.asarray(detail["values"])
                            if (
                                y.shape != expected.shape
                                or y[0] != expected[0]
                                or not np.isfinite(y).all()
                            ):
                                raise ValueError("Invalid rollout")
                            scores[k] = float(
                                np.mean(((y[1:] - expected[1:]) / sd) ** 2)
                            )
                    scores.update({k: scores[m] for k, m in trial["chosen"].items()})
                    records.append(
                        {
                            "packet": p.name,
                            "fold": key,
                            "event": event,
                            "scores": scores,
                        }
                    )
        return sealed_write(
            root / "scores.json",
            {
                "forecasts": saved["artifact_sha256"],
                "folds": folds,
                "events": records,
                "summary": {
                    p.name: summarize(
                        [
                            r
                            for r in records
                            if r["packet"] == p.name and r["fold"] != "full"
                        ]
                    )
                    for p in paths
                },
            },
        )
