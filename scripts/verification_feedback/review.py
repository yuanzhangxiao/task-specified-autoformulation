"""Rebuild equations and curves after independent scoring."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_construction.training import Sources
from scripts.process_evidence import review as replay

from . import evidence, experiment, forecast, ledger, panels, parity, sensitivity


def close(a: float, b: float) -> None:
    if not math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-11):
        raise ValueError(f"Recomputed NMSE differs ({a} vs {b})")


def event_error(targets: dict, forecast: dict, sd: dict) -> dict:
    """Use the pooled training scale and exclude the measured start."""
    if not sd or targets.keys() != sd.keys() or targets.keys() != forecast.keys():
        raise ValueError("Different output sets")
    values = {}
    for name, scale in sd.items():
        y, z = np.asarray(targets[name]), np.asarray(forecast[name])
        if (
            y.shape != z.shape
            or y.ndim != 1
            or len(y) < 2
            or not math.isfinite(scale)
            or scale <= 0
            or y[0] != z[0]
        ):
            raise ValueError(
                "Different initial conditions, invalid scale or incomplete rollout"
            )
        values[name] = float(np.mean(((y[1:] - z[1:]) / scale) ** 2))
        if not math.isfinite(values[name]):
            raise ValueError("Nonfinite output")
    return values


def describe(t, ctx, src: Sources, key: str, item: dict) -> dict:
    """Re-derive the equations, scientific verdicts and training curves."""
    ids_by_fit, docs, curves = replay.equation_set(src, key, t.brief, item)
    evidence_by_fit = {}
    changes = {}
    for k, code in sorted(ids_by_fit.items()):
        rec = item["records"][k]
        if code not in changes:
            changes[code] = sensitivity.probe(t, rec)
        evidence_by_fit[k] = evidence.evaluate(t, ctx, rec)
    obs = t.rows
    train = {}
    for code, values in curves.items():
        train[code] = [
            event_error(r["targets"], v, item["settings"]["sd"])
            for r, v in zip(obs, values, strict=True)
        ]
    variants = {}
    for label, v in sorted(item["choices"].items()):
        uid = v["key"]
        code = ids_by_fit[uid]
        close(fmean(fmean(x.values()) for x in train[code]), v["loss"])
        checks = evidence_by_fit[uid]
        initial = label.startswith("current/original/")
        if v["grade"] != checks["original_grade" if initial else "grade"]:
            raise ValueError("Different binding finding")
        variants[label] = v | {"fit": code, "use_original": initial}
    return {
        "system_key": key,
        "channels": t.brief.keys,
        "requirements": item["reading"],
        "policies": variants,
        "fits": docs["equations"],
        "sensitivity": changes,
        "reports": evidence_by_fit,
        "train": {"observed": obs, "curves": curves, "nmse": train},
    }


def valuation(
    schedules: dict,
    truth: dict,
    predictions: dict,
    scores: dict,
    sd: dict,
    policies: dict,
) -> dict:
    """Independently score curves and preserve the method identities."""

    def indexed(batch):
        out = {v["slot"]: v for v in batch}
        if len(out) != len(batch) or out.keys() != predictions.keys() or not out:
            raise ValueError("Different event roster")
        return out

    answers = indexed(truth["answers"])
    questions = indexed(schedules["batch"])
    if scores.keys() != policies.keys() or any(
        r["forecasts"].keys() != policies.keys() for r in predictions.values()
    ):
        raise ValueError("Different set of forecast methods")
    indices = {k: indexed(v) for k, v in scores.items()}
    observed, curves, errors, audit = [], {}, {}, {}
    for slot, r in answers.items():
        q = questions[slot]["schedule"]
        row = {
            "trajectory_id": r["event"],
            "targets": r["targets"],
            "inputs": q["inputs"],
            "time": q["time"],
        }
        if any(len(y) != len(row["time"]) for y in r["targets"].values()):
            raise ValueError("Missing validation samples")
        observed.append(row)
        for label in policies:
            result = predictions[slot]["forecasts"][label]
            v = result["curve"]
            u = indices[label][slot]
            if (
                u["event"] != r["event"]
                or u["fallback"] != v["fallback"]
                or v["time"] != q["time"]
                or u["nmse"] is None
            ):
                raise ValueError("Mismatched validation event or invalid forecast")
            diff = event_error(r["targets"], v["targets"], sd)
            if u["per_output"].keys() != diff.keys():
                raise ValueError("Unscored output")
            for y, error in diff.items():
                close(error, u["per_output"][y])
            close(fmean(diff.values()), u["nmse"])
            close(u["nmse"], u["raw_nmse"])
            errors.setdefault(label, []).append(diff)
            curves.setdefault(label, []).append(v["targets"])
            audit.setdefault(label, []).append(
                u | {"selected": result["selected"], "served": result["served"]}
            )
    return {"observed": observed, "curves": curves, "nmse": errors, "audit": audit}


def development(root, lock, score, pin, book, items):
    """Require replay by both retained versions of the development scorer."""
    f = root / "development"
    released = ids.read(f / "parity.json", pin)
    scored = ids.read(f / "scores/manifest.json", score)
    sent = ids.read(f / "predictions/manifest.json", scored["predictions"])
    questions = ids.read(f / "requests/manifest.json", scored["requests"])
    if (
        released["lock"] != lock
        or released["scores"] != score
        or released["source"] != ids.sha(Path(parity.__file__))
        or released["release"] != parity.RELEASE
        or released["checks"].keys() != items.keys()
        or sent["request"] != scored["requests"]
        or any(
            v["lock"] != lock or v["tasks"].keys() != items.keys()
            for v in (scored, sent, questions)
        )
    ):
        raise ValueError("Missing independent scores")
    batch = {}
    for k, v in items.items():
        trial = ids.read(f / "scores" / k / "results.json", scored["tasks"][k])
        req = ids.read(f / "requests" / k / "questions.json", questions["tasks"][k])
        pred = ids.read(f / "predictions" / k / "curves.json", sent["tasks"][k])
        check = released["checks"][k]
        if (
            check["truth"] != ids.content_hash(trial["truth"])
            or check["scored"] != len(v["choices"]) * book["events"]
            or len(pred["responses"]) != book["events"]
            or pred["request"] != req[ids.DIGEST]
        ):
            raise ValueError("Different task or roles")
        batch[k] = valuation(
            req["request"],
            trial["truth"],
            pred["responses"],
            trial["scores"],
            v["settings"]["sd"],
            v["choices"],
        )
    return batch


def review(root: Path, lock: str, account: str, score: str, check: str, reverse=False):
    book, items = forecast.assigned(root, lock)
    tables = ledger.load(root, lock, account)
    _, parents, _ = experiment.read(root, book["selection"])
    validation = development(root, lock, score, check, book, items)
    src = Sources.at(root.parent, root)
    config = {
        "lock": lock,
        "account": account,
        "score": score,
        "parity": check,
        "code": [
            ids.sha(Path(u)) for u in (__file__, sensitivity.__file__, replay.__file__)
        ],
    }
    base = root / "review"
    stamp = ids.write(base / "config.json", config)[ids.DIGEST]
    index = {}
    for k in sorted(items, reverse=reverse):
        item = items[k]
        code = "joint/" + item["packet"]
        p = panels.read(root / "enroll", code, parents[code])
        t, ctx = panels.intake(root.parent, p)
        data = describe(t, ctx, src, k, item)
        system = book["tasks"][k]["system"]
        for dec in tables["decisions"]:
            if dec["system"] == system:
                choice = data["policies"][
                    "/".join((dec["panel"], dec["method"], "forecast"))
                ]
                if (
                    choice["name"] != dec["chosen"]
                    or choice["loss"] != dec["train"]
                    or choice["grade"] != dec["grade"]
                ):
                    raise ValueError("Disagreement between training and issuance")
        path = base / k / "results.json"
        index[k] = ids.write(
            path,
            locks.plain(
                {"system": system, "config": stamp, "validation": validation[k], **data}
            ),
        )[ids.DIGEST]
        print(system, len(data["policies"]), len(data["fits"]), flush=True)
    return ids.write(base / "index.json", {"config": stamp, "items": index})[ids.DIGEST]


def read(root: Path, pin: str):
    base = root / "review"
    book = ids.read(base / "index.json", pin)
    config = ids.read(base / "config.json", book["config"])
    tables = ledger.load(root, config["lock"], config["account"])
    result = {}
    for key, h in book["items"].items():
        row = ids.read(base / key / "results.json", h)
        if (
            row["system"] in result
            or row["config"] != book["config"]
            or row["system_key"] != key
        ):
            raise ValueError("Inconsistent review")
        result[row["system"]] = row
    return config, tables, result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    for field in ("lock", "account", "score", "parity"):
        cli.add_argument(field)
    cli.add_argument("--reverse", action="store_true")
    a = cli.parse_args()
    with _lock(a.root / "review"):
        print(review(a.root, a.lock, a.account, a.score, a.parity, a.reverse))
