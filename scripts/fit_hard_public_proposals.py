"""Fit archived explicit public proposals, freeze training selection, then forecast."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from autoformalism.expressions.diagnostics import ModelValidationError
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import explicit_proposal_forecast as engine
from autoformalism.staged_topology import content_hash
from scripts import cstr_public_proposals as replies
from scripts import run_public_cstr_discovery as discovery

PUBLIC = discovery.PUBLIC.with_name(discovery.PUBLIC.name.replace("_easy_", "_hard_"))
SOURCE = Path("output/cstr-hard-public-proposals-20b-v1")
ROOT = Path("output/cstr-hard-20b-forecast-fits-v1")
MAX_NFEV = 45


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(source: Path, public: Path) -> dict:
    """Verify each transcription against the corresponding exact generation receipt."""
    packet = json.loads((source / "transcriptions.json").read_text())
    plan = replies.worker.load_manifest(source)
    if plan["benchmark"] != public.name:
        raise ValueError("Proposal packet differs from requested public task")
    models, omitted = packet["models"], packet["excluded"]
    if (models.keys() & omitted.keys()) or models.keys() | omitted.keys() != plan[
        "requests"
    ].keys():
        raise ValueError(
            "Every seed must have one transcription or one explicit exclusion"
        )
    alternatives = packet.get("alternatives", {})
    if alternatives.keys() & (models.keys() | omitted.keys()) or any(
        spec.get("source_seed") not in models for spec in alternatives.values()
    ):
        raise ValueError("Diagnostic interpretation must cite its original model seed")
    for label, spec in (models | omitted | alternatives).items():
        name = spec["source_seed"] if label in alternatives else label
        receipt = json.loads(
            (source / "generate-responses" / f"{name}.json").read_text()
        )
        if receipt["manifest_sha256"] != plan["sha256"] or receipt[
            "request_sha256"
        ] != replies.digest(plan["requests"][name]):
            raise ValueError("Receipt belongs to a different request")
        if receipt["status"] != "responded":
            if name in models or spec.get("reply_sha256") is not None:
                raise ValueError("Unanswered request cannot supply a model")
            continue
        response = receipt["response"]
        if replies.digest(response) != receipt["response_sha256"]:
            raise ValueError("Generation receipt was changed")
        content = response["choices"][0]["message"]["content"]
        try:
            received = json.loads(content)
        except json.JSONDecodeError:
            received = content
        if replies.digest(received) != spec["reply_sha256"]:
            raise ValueError(
                f"Transcription is not bound to the archived reply: {name}"
            )
    return packet


def _inputs(rows, target):
    return {k: discovery.inputs(v, target) for k, v in rows.items()}


def _target_scale(rows, ids, target):
    return max(
        float(np.std(np.concatenate([rows[i]["targets"][target] for i in ids]))), 1e-6
    )


def predict(model, names, params, allowed, scale):
    """Forecast without future target values; verify step refinement independently."""
    coarse, fine = [], []
    for substeps, arrays in [(4, coarse), (8, fine)]:
        solver = engine.ExplicitForecast(model, names, substeps)
        function, _, lengths = solver.panel(allowed)
        y = np.asarray(function(params)).ravel()
        arrays.extend(np.split(y, np.cumsum(lengths)[:-1]))
    result = {}
    for key, y, z in zip(allowed, coarse, fine, strict=True):
        if not np.isfinite(y).all() or not np.isfinite(z).all():
            result[key] = {"error": "Nonfinite or out-of-domain trajectory"}
        elif np.max(np.abs(y - z)) > 0.01 * scale:
            result[key] = {
                "error": "Solver refinement exceeds 1% of fitting temperature SD"
            }
        else:
            result[key] = {
                "values": z.tolist(),
                "solver_max_change": float(np.max(np.abs(y - z))),
            }
    return result


def _score(curves, rows, target, scale):
    out = {}
    for key, p in curves.items():
        r = rows[key]
        data = {
            "time": r["time"],
            "predictions": {"model": p["values"]} if "values" in p else {},
            "errors": {"model": p["error"]} if "error" in p else {},
        }
        out[key] = discovery.score(data, r["targets"][target], scale)["scores"]["model"]
    scores = list(out.values())
    mse = (
        float(np.mean([s["nmse"] for s in scores]))
        if all("nmse" in s for s in scores)
        else None
    )
    return {
        "events": out,
        "mean_nmse": mse,
        "joint_passes": sum(s.get("joint_pass", False) for s in scores),
        "count": len(scores),
    }


def run(root: Path, source: Path, public: Path, training_only: bool = False):
    """Freeze fitted equations before reading validation observations."""
    with _lock(root):
        packet = provenance(source, public)
        rows = discovery.load_rows(public, "train")
        target, units = discovery.metadata(public)
        names = sorted(set(units) - {target})
        ids = sorted(rows)
        fitting, selection, confirmation = ids[::2], ids[1::4], ids[3::4]
        if len(ids) != 16:
            raise ValueError("Expected 16 registered training events")
        selection_scale = _target_scale(rows, fitting, target)
        final_scale = _target_scale(rows, ids, target)
        plan = {
            "generation": replies.worker.load_manifest(source)["sha256"],
            "transcriptions": packet,
            "dataset": public.name,
            "versions": {name: version(name) for name in ("numpy", "scipy", "casadi")},
            "sources": {
                p.name: _file_hash(p)
                for p in [
                    Path(__file__),
                    Path(engine.__file__),
                    Path(discovery.__file__),
                ]
            },
            "training_files": {
                p: _file_hash(public / p)
                for p in ["proposer_prompt.txt", "train.json", "specification.json"]
            },
            "split": {
                "fitting": fitting,
                "selection": selection,
                "confirmation": confirmation,
                "all_training": ids,
            },
            "selection": (
                "Lowest selection NMSE across unambiguous qualified fits, then seed"
            ),
            "budget": {
                "max_nfev": MAX_NFEV,
                "starts": 3,
                "additional_warm_start_for_refits": 1,
                "substeps": 4,
                "state_domains": "Kelvin and declared domains checked at sample times",
                "verification_substeps": 8,
                "refinement_absolute_limit": 0.01,
                "refinement_unit": "fitting-target SD",
            },
        }
        plan_id = content_hash(plan)
        discovery.checkpoint(root, "plan", plan_id, lambda: plan)
        models = {
            k: v | ({"target_domain": "positive"} if units[target] == "K" else {})
            for k, v in (packet["models"] | packet.get("alternatives", {})).items()
        }

        def one_fit(label, train_ids, warm=None):
            try:
                return engine.fit(
                    engine.ExplicitForecast(models[label], names),
                    _inputs({i: rows[i] for i in train_ids}, target),
                    {i: rows[i]["targets"][target] for i in train_ids},
                    warm,
                    MAX_NFEV,
                )
            except (
                ModelValidationError,
                ArithmeticError,
                ValueError,
                RuntimeError,
            ) as exc:
                return {"failure": f"{type(exc).__name__}: {exc}"}

        def evaluate(label, params, ev, scale):
            return _score(
                predict(
                    models[label],
                    names,
                    params,
                    _inputs({i: rows[i] for i in ev}, target),
                    scale,
                ),
                rows,
                target,
                scale,
            )

        def freeze():
            trials = {}
            for label in sorted(models):

                def assess(label=label):
                    fitted = one_fit(label, fitting)
                    if "parameters" not in fitted:
                        return {"fit": fitted}
                    metric = evaluate(
                        label, fitted["parameters"], selection, selection_scale
                    )
                    return {"fit": fitted, "selection": metric}

                trials[label] = discovery.checkpoint(
                    root, f"screen-{label}", plan_id, assess
                )
            qualified = [
                k
                for k, r in trials.items()
                if r.get("selection", {}).get("mean_nmse") is not None
            ]
            selected = min(
                (
                    k
                    for k in qualified
                    if k in packet["models"] and not models[k].get("ambiguous", False)
                ),
                key=lambda k: (trials[k]["selection"]["mean_nmse"], k),
                default=None,
            )
            refits = {}
            for label in qualified:
                warm = trials[label]["fit"]["parameters"]
                fit12 = discovery.checkpoint(
                    root,
                    f"refit12-{label}",
                    content_hash([plan_id, label, warm]),
                    lambda label=label, warm=warm: one_fit(
                        label, sorted(fitting + selection), warm
                    ),
                )
                refits[label] = {"refit12": fit12}
                if "parameters" in fit12:
                    conf = evaluate(
                        label,
                        fit12["parameters"],
                        confirmation,
                        _target_scale(rows, sorted(fitting + selection), target),
                    )
                    final = discovery.checkpoint(
                        root,
                        f"refit16-{label}",
                        content_hash([plan_id, label, fit12]),
                        lambda label=label, fit12=fit12: one_fit(
                            label, ids, fit12["parameters"]
                        ),
                    )
                    refits[label].update(confirmation=conf, refit16=final)
            return {
                "selected": selected,
                "all_screened": trials,
                "refits": refits,
                "scale": final_scale,
            }

        frozen = discovery.checkpoint(root, "frozen", plan_id, freeze)
        numerical = {
            label: info["refit16"]["parameters"]
            for label, info in frozen["refits"].items()
            if "parameters" in info.get("refit16", {})
        }
        if training_only or not numerical:
            return {
                "selected": frozen["selected"],
                "frozen": content_hash(frozen),
                "qualified": list(numerical),
            }
        validation = discovery.load_rows(public, "val")
        allowed = _inputs(validation, target)
        curves = discovery.checkpoint(
            root,
            "forecasts",
            content_hash([frozen, allowed]),
            lambda: {
                label: predict(models[label], names, vec, allowed, final_scale)
                for label, vec in numerical.items()
            },
        )
        scores = {
            label: _score(pred, validation, target, final_scale)
            for label, pred in curves.items()
        }
        result = {
            "selected": frozen["selected"],
            "frozen": content_hash(frozen),
            "validation": scores,
            "curves": {
                k: {
                    "time": v["time"],
                    "observed": v["targets"][target],
                    "predictions": {label: pred[k] for label, pred in curves.items()},
                }
                for k, v in validation.items()
            },
        }
        sealed_write(root / "evaluation.json", result)
        return {k: v for k, v in result.items() if k != "curves"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, default=PUBLIC)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.root, args.source, args.public, args.training_only), indent=2
        )
    )


if __name__ == "__main__":
    main()
