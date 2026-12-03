"""Construct a scalar public forecasting equation from scratch, then revise it once."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from statistics import fmean

import numpy as np
import scipy

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import public_signal_equations as equations
from autoformalism.research import trajectory_shape_revision as shapes
from autoformalism.staged_topology import content_hash

PUBLIC = Path("artifacts/phase-c-development-final-v2/public") / (
    "phase_c_cstr_controlled_reactor_mechanism_canonical_named_easy_reset_v1"
)
OUTPUT = Path("output/cstr-public-discovery-final")
BUDGET = {"max_terms": 4, "finalists": 6, "max_nfev": 30}
ARMS = {"levels": False, "levels_and_changes": True}
PASS_NMSE = 0.10


def load_rows(packet: Path, split: str) -> dict:
    """Expose only released covariates and targets from one named public partition."""
    if split not in ("train", "val"):
        raise ValueError("Only public training or development validation is available")
    data = read_seal(packet / f"{split}.json")
    if data["name"] != split:
        raise ValueError("Unexpected partition")
    rows = {}
    for row in data["rows"]:
        key = row["trajectory_id"]
        if not key.startswith(split + "_") or key in rows:
            raise ValueError("Invalid event identifier")
        if row["external_inputs"].keys() & row["auxiliaries"].keys():
            raise ValueError("Ambiguous supplied channel")
        rows[key] = {
            "id": key,
            "time": row["time"],
            "targets": row["targets"],
            "supplied": row["external_inputs"] | row["auxiliaries"],
        }
    return rows


def metadata(packet: Path) -> tuple[str, dict]:
    """Extract only the public roles and declared units."""
    spec = read_seal(packet / "specification.json")
    (target,) = spec["targets"]
    prompt = (packet / "proposer_prompt.txt").read_text()
    if prompt.strip() != spec["public_prompt"].strip():
        raise ValueError("Public prompt copies disagree")
    units = dict(
        re.findall(r"^- ([A-Za-z_]\w*)\(t\):[^\n]*?\[unit: ([^\]]+)\]", prompt, re.M)
    )
    names = {target, *spec["external_inputs"], *spec["auxiliaries"]}
    if set(units) != names:
        raise ValueError("Missing or extra public units")
    return target, units


def plan_run(root: Path, packet: Path, rows: dict) -> dict:
    """Register the training split, generator budget and admission rule."""
    target, units = metadata(packet)
    ids = sorted(rows)
    if len(ids) != 16:
        raise ValueError("This comparison requires the registered 16 training events")
    return sealed_write(
        root / "plan.json",
        {
            "protocol": "from-scratch-scalar-public-equations-1",
            "target": target,
            "units": units,
            "sources": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [
                    Path(__file__),
                    Path(equations.__file__),
                    Path(shapes.__file__),
                ]
            },
            "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
            "public_files": {
                k: hashlib.sha256((packet / k).read_bytes()).hexdigest()
                for k in ["proposer_prompt.txt", "specification.json", "train.json"]
            },
            "split": {
                "fit": ids[::2],
                "discovery": ids[1::4],
                "confirmation": ids[3::4],
                "refit": sorted(ids[::2] + ids[1::4]),
                "all": ids,
            },
            "budget": BUDGET,
            "allowed_increments": ARMS,
            "max_revisions_per_arm": 2,
            "shape_policy": shapes.SHAPE_POLICY,
            "nmse_limit": PASS_NMSE,
            "parent_rule": (
                "Lowest eight-event training rollout NMSE among ordinary "
                "finalists, then term count and id"
            ),
            "full_grammar_start_rule": (
                "Apply the same initial construction rule to all "
                "primitives from the start as an independent arm."
            ),
        },
    )


def checkpoint(root: Path, name: str, key: str, compute: Callable[[], dict]) -> dict:
    """Resume an immutable stage only if its upstream identity matches."""
    path = root / f"{name}.json"
    if path.exists():
        saved = sealed_read(path)
        if saved["upstream"] != key:
            raise ValueError(f"Upstream identity changed for {name}")
        return saved["result"]
    result = compute()
    sealed_write(path, {"upstream": key, "result": result})
    return result


def inputs(row: dict, target: str) -> dict:
    """Strip all target observations after the initial value before a forecast."""
    return {
        "time": row["time"],
        "initial": row["targets"][target][0],
        "supplied": row["supplied"],
    }


def predict(models: dict, event: dict) -> dict:
    """Record a complete forecast or a numerical failure for each model."""
    pred, errors = {}, {}
    for name, model in models.items():
        try:
            curve = np.asarray(equations.forecast(model, **event), dtype=float)
            if curve.shape != (len(event["time"]),) or not np.isfinite(curve).all():
                raise ValueError("Incomplete or nonfinite forecast")
            pred[name] = curve.tolist()
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            errors[name] = str(exc)
    return {"time": event["time"], "predictions": pred, "errors": errors}


def score(prediction: dict, observed: list, scale: float) -> dict:
    scores = {
        k: shapes.measure_shape(prediction["time"], observed, v, scale)
        for k, v in prediction["predictions"].items()
    }
    scores.update({k: {"error": e} for k, e in prediction["errors"].items()})
    return prediction | {"observed": observed, "scores": scores}


def forecast_panel(
    rows: dict, ids: list, models: dict, target: str, scale: float
) -> dict:
    return {
        i: score(
            predict(models, inputs(rows[i], target)), rows[i]["targets"][target], scale
        )
        for i in ids
    }


def evidence(panel: dict, name: str, target: str) -> dict:
    return {
        target: {
            i: r["scores"][name]
            for i, r in panel.items()
            if "error" not in r["scores"][name]
        }
    }


def nominate(
    panel: dict, parent_id: str, roster: list, diagnosis: dict, target: str
) -> list:
    """Use disjoint discovery forecasts to nominate up to two different equations."""
    feature = diagnosis["feature"]
    if feature is None:
        return []
    base = evidence(panel, parent_id, target)
    ranks = []
    for model in roster:
        name = model["id"]
        if name == parent_id or any(
            "error" in r["scores"][name] for r in panel.values()
        ):
            continue
        child = evidence(panel, name, target)
        check = shapes.compare_features(base, child, target, feature)
        values = list(child[target].values())
        rank = (
            not check["eligible"],
            -len(check["fixed_events"]),
            len(check["lost"]),
            -sum(r["joint_pass"] for r in values),
            fmean(r["nmse"] for r in values),
            len(model["terms"]),
            name,
        )
        ranks.append((rank, name))
    return [name for _, name in sorted(ranks)[:2]]


def freeze(root: Path, plan: dict, rows: dict) -> dict:
    """Construct and revise equations using public training events only."""
    split, target = plan["split"], plan["target"]
    sig = plan["artifact_sha256"]

    def fit_rows(stage: str) -> list:
        return [rows[k] for k in split[stage]]

    def scale(stage: str) -> float:
        return float(
            np.std(np.concatenate([r["targets"][target] for r in fit_rows(stage)]))
        )

    searches = {}
    for arm, changes in ARMS.items():
        searches[arm] = checkpoint(
            root,
            f"search-{arm}",
            sig,
            lambda changes=changes: equations.search(
                fit_rows("fit"),
                target,
                plan["units"],
                allow_increments=changes,
                **plan["budget"],
            ),
        )
    pool = {m["id"]: m for s in searches.values() for m in s["models"]}

    def initial(arm: str) -> dict:
        return min(
            searches[arm]["models"],
            key=lambda m: (m["train_nmse"], len(m["terms"]), m["id"]),
        )

    parent = initial("levels")
    full_start = initial("levels_and_changes")["id"]
    p = parent["id"]
    discovery = forecast_panel(rows, split["discovery"], pool, target, scale("fit"))
    if any("error" in r["scores"][p] for r in discovery.values()):
        raise ValueError("Parent failed to forecast a discovery event")
    diagnosis = shapes.diagnose(evidence(discovery, p, target))
    rosters = {
        arm: nominate(discovery, p, s["models"], diagnosis, target)
        for arm, s in searches.items()
    }

    def refits(stage: str, ids: set) -> dict:
        return {
            i: checkpoint(
                root,
                f"fit-{stage}-{content_hash(i)[:20]}",
                sig,
                lambda i=i: equations.refit(
                    pool[i], fit_rows(stage), max_nfev=plan["budget"]["max_nfev"]
                ),
            )
            for i in sorted(ids)
        }

    models12 = refits(
        "refit", {p, full_start} | {i for ids in rosters.values() for i in ids}
    )
    conf = forecast_panel(rows, split["confirmation"], models12, target, scale("refit"))
    if any("error" in r["scores"][p] for r in conf.values()):
        raise ValueError("Parent failed to forecast a confirmation event")
    decisions = {
        arm: shapes.select_revision(
            p, {i: evidence(conf, i, target) for i in [p, *ids]}, diagnosis
        )
        for arm, ids in rosters.items()
    }
    chosen = {"parent": p, "full_grammar_start": full_start} | {
        arm: d["selected"] for arm, d in decisions.items()
    }
    models16 = refits("all", set(chosen.values()))
    audited = forecast_panel(rows, split["all"], models16, target, scale("all"))
    if any("error" in r["scores"][p] for r in audited.values()):
        raise ValueError("Refitted parent failed to forecast a training event")
    guards = {}
    for arm, i in list(chosen.items()):
        if arm in decisions and i != p:
            if len(evidence(audited, i, target)[target]) != len(split["all"]):
                guard = {
                    "eligible": False,
                    "reason": "incomplete deployment refit forecasts",
                }
            else:
                guard = shapes.compare_features(
                    evidence(audited, p, target),
                    evidence(audited, i, target),
                    target,
                    diagnosis["feature"],
                )
            guards[arm] = guard
            if not guard["eligible"]:
                chosen[arm] = p
    # Keep confirmation curves from the 12-event fit, before seeing these observations.
    confirmed_panel = forecast_panel(
        rows,
        split["confirmation"],
        {arm: models12[i] for arm, i in chosen.items()},
        target,
        scale("refit"),
    )
    return {
        "target": target,
        "scale": scale("all"),
        "diagnosis": diagnosis,
        "advanced": rosters,
        "decisions": decisions,
        "deployment_guards": guards,
        "models": {arm: models16[i] for arm, i in chosen.items()},
        "confirmation": confirmed_panel,
        "search": {k: s["diagnostics"] for k, s in searches.items()},
    }


def summary(panel: dict, arm: str) -> dict:
    scores = [v["scores"][arm] for v in panel.values()]
    passed = sum(s.get("joint_pass", False) for s in scores)
    nmse = (
        fmean(s["nmse"] for s in scores) if all("nmse" in s for s in scores) else None
    )
    return {
        "n": len(scores),
        "joint_passes": passed,
        "mean_nmse": nmse,
        "passed": passed == len(scores) and nmse is not None and nmse <= PASS_NMSE,
    }


def run(root: Path, packet: Path, *, training_only: bool = False) -> dict:
    """Freeze the models, seal all forecasts, then score development outcomes."""
    with _lock(root):
        rows = load_rows(packet, "train")
        plan = plan_run(root, packet, rows)
        frozen = checkpoint(
            root, "frozen", plan["artifact_sha256"], lambda: freeze(root, plan, rows)
        )
        if training_only:
            return {"models": {k: m["id"] for k, m in frozen["models"].items()}}
        validation = load_rows(packet, "val")
        if not validation:
            raise ValueError("Empty validation partition")
        target, models = frozen["target"], frozen["models"]
        allowed = {i: inputs(r, target) for i, r in validation.items()}
        key = content_hash([content_hash(frozen), content_hash(allowed)])
        forecasts = checkpoint(
            root,
            "forecasts",
            key,
            lambda: {i: predict(models, x) for i, x in allowed.items()},
        )
        panels = {
            "confirmation": frozen["confirmation"],
            "validation": {
                i: score(v, validation[i]["targets"][target], frozen["scale"])
                for i, v in forecasts.items()
            },
        }
        sealed_write(
            root / "evaluation.json",
            {"forecasts": content_hash(forecasts), "panels": panels},
        )
        result = {
            arm: {s: summary(v, arm) for s, v in panels.items()} for arm in models
        }
        sealed_write(
            root / "summary.json", {"frozen": content_hash(frozen), "arms": result}
        )
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--public", type=Path, default=PUBLIC)
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.root, args.public, training_only=args.training_only), indent=2
        )
    )


if __name__ == "__main__":
    main()
