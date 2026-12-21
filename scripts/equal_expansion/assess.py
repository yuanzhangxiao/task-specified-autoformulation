"""Only after a complete training seal, join frozen choices with hidden effects."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.curve_families import search, subsets
from scripts.graph_release import locks
from scripts.interaction_evidence import geometry, metrics

from . import fit, menus, panel, select, study, timing

EVENTS = 24
PROBE = 6122195


def identity() -> dict:
    return {
        "fit": timing.identity(),
        "assessment": content_hash(Path(__file__).read_text()),
    }


def _field(law: panel.Law, names: tuple[str, ...], terms: list[dict]) -> tuple:
    """Probe continuous input pairs independent of all simulated schedules."""
    u, v = np.random.default_rng(PROBE).uniform(-1, 1, (2, 1024))
    truth = law.value(np.tanh(u), np.tanh(v))
    texts = tuple(t["expression"] for t in terms)
    phi = np.asarray(subsets._rates(names, texts)(np.stack((u, v)))).T
    return truth, phi


def _matches(law: panel.Law, names: tuple[str, ...], terms: list[dict]) -> bool:
    """Does a single offered term reproduce the extra effect up to a shared gain?"""
    if not terms:
        return False
    z, phi = _field(law, names, terms)
    for a in phi[:, 1 + len(names) :].T:
        if a @ a > 1e-24 and np.linalg.norm(
            z - a * ((z @ a) / (a @ a))
        ) <= 1e-10 * np.linalg.norm(z):
            return True
    return False


def _recovery(law: panel.Law, box: dict, trial: dict) -> dict:
    """Check the *whole fitted rate*, including changes to the affine coefficients."""
    case = box["case"]
    names = tuple(case["contract"]["external_inputs"])
    z, phi = _field(law, names, trial["terms"])
    parameters = trial["model"]["formula"]["parameters"]
    beta = np.array(
        [parameters[k] for k in case["spec"]["formula"]["parameters"]]
        + [parameters[f"extraGain{i}"] for i in range(len(trial["terms"]))]
    )
    residual = phi @ beta - phi[:, :3] @ np.array([0.12, 0.35, -0.31]) - z
    return {
        "effect_relative_error": float(np.linalg.norm(residual) / np.linalg.norm(z)),
        "selected_match": _matches(law, names, trial["terms"]),
    }


def _score(
    law: panel.Law, box: dict, trial: dict, fresh: list, observed: np.ndarray
) -> tuple:
    scale = box["scale"]
    training, _ = fit.rollout(trial["model"], box["case"]["rows"], scale)
    if abs(training - trial["training"]) > 1e-10:
        raise ArithmeticError("Original training fit was not reproduced")
    loss, predicted = fit.rollout(trial["model"], fresh, scale)
    per_event = np.mean(((predicted[:, 1:] - observed[:, 1:]) / scale) ** 2, axis=1)
    if abs(loss - np.mean(per_event)) > 1e-12:
        raise ArithmeticError("Unexpected scoring denominator")
    return {
        "training": training,
        "fresh": loss,
        "event_nmse": per_event.tolist(),
        "terms": trial["terms"],
        "formula": trial["model"]["formula"],
        **_recovery(law, box, trial),
    }, predicted


def _proposed(law, box, forms):
    choices = search.menu(box["slots"], tuple(forms))
    return _matches(
        law,
        tuple(box["case"]["contract"]["external_inputs"]),
        [v | {"expression": text} for text, v in choices.items()],
    )


def _evaluate(i: int, row: dict, records: dict) -> dict:
    law = panel.draw()[i]
    box = row["box"]
    case = box["case"]
    if content_hash(case["rows"]) != content_hash(
        panel.simulate(law, panel.TRAIN + i, 10)
    ):
        raise ValueError("Measurement generation does not match the sealed panel")
    fresh = panel.simulate(law, panel.FRESH + i, EVENTS)
    names = tuple(case["contract"]["external_inputs"])
    y = np.array([r["targets"][case["target"]] for r in fresh])
    cache, curves, draws = {}, {}, {}
    for tag, arms in records.items():
        answer = row["draws"][tag]
        choices = fit.compare(arms)
        if "timed" in row:
            choices["deterministic_time"] = row["timed"][tag]
        # Post-selection diagnostics only. Neither can change a recommendation.
        for arm in menus.METHODS:
            other = 1 - arms[arm]["selection"]["2"]
            choices[arm + "_unchosen"] = arms[arm]["blocks"][other]
        scores = {}
        for arm, trial in choices.items():
            key = content_hash(trial)
            if key not in cache:
                cache[key] = _score(law, box, trial, fresh, y)
            score, wave = cache[key]
            scores[arm] = score
            if arm in (*menus.METHODS, "wide", "deterministic_time"):
                curves[key] = wave.tolist()
                scores[arm] = score | {"curve": key}
        allocation = {}
        for arm, record in arms.items():
            extra = record["offered"][: 2 * menus.WIDTH]
            allocation[arm] = {
                "supports": record["primary_supports"],
                "pooled_supports": record["pooled_supports"],
                "offers": extra,
                "offered_match": _matches(law, names, extra),
                "chosen_block": record["selection"]["2"],
                "training_by_block": [q["training"] for q in record["blocks"][:2]],
            }
        draws[tag] = {
            "allowance": row.get("allowance", {}).get(tag),
            "response": answer,
            "scores": scores,
            "allocation": allocation,
            "20b_proposed_match": _proposed(law, box, answer["forms"]),
        }
    fixed = geometry.fixed(row["clue"])
    return {
        "law": asdict(law),
        "shape": law.label(),
        "clue": row["clue"],
        "scale": box["scale"],
        "draws": draws,
        "fixed": fixed,
        "deterministic_proposed_match": _proposed(law, box, fixed),
        "schedules": content_hash(fresh),
        "series": {"time": fresh[0]["time"], "observed": y.tolist(), "curves": curves},
    }


def _one(args):
    path, pin, i, row, records = args
    key = study.case(i)
    with _lock(path / key):
        locks.stage(
            path / key,
            "score",
            content_hash([pin, key]),
            partial(_evaluate, i, row, records),
        )
        digest = sealed_read(path / key / "score.json")["artifact_sha256"]
    print(key, digest[:12], flush=True)
    return key, digest


def _inputs(root: Path, blocks: int) -> tuple:
    """The full study also requires a separate seal for time-priced choices."""
    sealed, cases = select.load(root, True, blocks)
    _, sources = study.read(root / "prompts")
    settings = {
        "training": sealed["artifact_sha256"],
        "events": EVENTS,
        "seed": panel.FRESH,
    }
    if blocks == max(menus.BUDGETS):
        receipt, models = timing.allocate(root)
        settings["timing"] = receipt["artifact_sha256"]
        for key in sources:
            sources[key]["timed"] = models[key]
            sources[key]["allowance"] = receipt["cases"][key]
    return settings, cases, sources


def assess(root: Path, workers: int = 3, blocks: int = max(menus.BUDGETS)) -> dict:
    """No simulator calls until all arms and all repetitions have verified choices."""
    settings, cases, sources = _inputs(root, blocks)
    path = root / "assess"
    code = identity()
    # This artifact includes new synthetic observations. It is never a training input.
    with _lock(path):
        plan = sealed_write(
            path / "plan.json",
            {
                "config": settings,
                "code": code,
                "training_only": False,
                "synthetic_only": True,
            },
        )
        pin = plan["artifact_sha256"]
        jobs = [
            (path, pin, i, sources[study.case(i)], cases[study.case(i)])
            for i in range(panel.N)
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            values = dict(pool.map(_one, jobs))
        if (
            set(values) != set(cases)
            or code != identity()
            or settings != _inputs(root, blocks)[0]
        ):
            raise ValueError("Study changed during evaluation")
        calls = metrics.call_summary(
            [v for r in sources.values() for v in r["draws"].values()]
        )
        return sealed_write(
            path / "summary.json", {"plan": pin, "calls": calls, "cases": values}
        )


def load(root: Path, blocks: int = max(menus.BUDGETS)) -> tuple[dict, dict]:
    """Require matching training and evaluation digests before reporting."""
    settings, cases, _ = _inputs(root, blocks)
    path = root / "assess"
    saved = sealed_read(path / "summary.json")
    plan = sealed_read(path / "plan.json")
    if (
        plan["code"] != identity()
        or saved["plan"] != plan["artifact_sha256"]
        or plan["config"] != settings
        or set(saved["cases"]) != set(cases)
    ):
        raise ValueError("Changed scoring inputs")
    records = {}
    for key, digest in saved["cases"].items():
        value = sealed_read(path / key / "score.json")
        if value["artifact_sha256"] != digest or value["plan"] != content_hash(
            [saved["plan"], key]
        ):
            raise ValueError("Mismatched scored equation")
        records[key] = value["value"]
    return saved, records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    print(assess(args.root, workers=args.workers)["artifact_sha256"])
