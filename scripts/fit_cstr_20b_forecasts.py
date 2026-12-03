"""Fit the five archived CSTR proposals and score complete development forecasts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import scipy

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import cstr_proposal_fitting as fitting
from autoformalism.staged_topology import content_hash
from scripts import cstr_public_proposals as proposals
from scripts import run_public_cstr_discovery as discovery

OUTPUT = Path("output/cstr-20b-forecast-fits-v1")
MAX_NFEV = 30
# Each hash binds the complete scientific reply to its reviewed numeric transcription.
REPLY_HASHES = {
    "seed-100": "88603677b3a4decc137968fc994dcbbc1dae6dbcb6345928ff2d614370592bf0",
    "seed-101": "ccad3568b87baf77b1ae9dd2ed7f68814ecede0d1010ff262d3571c131514acf",
    "seed-102": "68e23076d45c4d8b38b7f8272fb7d10cbb4d3e0b7aac69a13b52557bcd42e7e0",
    "seed-103": "bfb1e8a3ff04965e820edff8f024ede864eced9827206b77cfce1836aa541efa",
    "seed-104": "7821e62b99b5e3693cdf034117ae12b632b9c7bb4f502b2bf353d8595332557a",
}
THERMAL = "dT/dt = a(Tf - T) + b(Tj - T) + "
KINETIC = "h C exp[θ(1/Tref - 1/T)]"


def variant(label: str, seeds: list[str], equation: str, interpretation: str) -> dict:
    return {
        "label": label,
        "seeds": seeds,
        "equation": equation,
        "interpretation": interpretation,
        "kind": "proposal",
    }


ARMS = {
    "linear_positive": variant(
        "Concentration, positive heat",
        ["101", "103"],
        THERMAL + "h C",
        "Both seeds specify exactly this model with positive gains.",
    ),
    "linear_signed": variant(
        "Concentration, signed heat",
        ["104"],
        THERMAL + "h C",
        "The heat coefficient can have either sign.",
    ),
    "arrhenius_negative": variant(
        "Arrhenius, negative exothermic sign",
        ["100"],
        THERMAL + KINETIC,
        "Use seed 100's declared exothermic sign, h < 0. "
        "Omit its empty state record. Fit the deterministic mean temperature.",
    ),
    "arrhenius_positive": variant(
        "Arrhenius, positive heat",
        ["102", "100"],
        THERMAL + KINETIC,
        "Seed 102's time-varying equation and seed 100's "
        "positive-sign alternative share this kinetic family. "
        "Seed 100 calls that sign endothermic.",
    ),
    "initial_arrhenius_positive": variant(
        "Arrhenius evaluated at initial time",
        ["102"],
        "dT/dt = a(Tf₀ - T₀) + b(Tj₀ - T₀) + h C₀ exp[θ(1/Tref - 1/T₀)]",
        "Use seed 102's differential record literally. "
        "The slope is constant within each event.",
    ),
}
# These comparator labels refer to already frozen public-development forecasts.
CONTROLS = {
    "algorithm_levels": ("parent", "Algorithm, levels and differences"),
    "algorithm_balance": ("full_grammar_start", "Algorithm, reactant balance"),
}


def reply_identity(root: Path) -> dict:
    """Verify original response bytes before using their audited equation mapping."""
    plan = proposals.worker.load_manifest(root)
    receipts = {}
    if set(plan["requests"]) != set(REPLY_HASHES):
        raise ValueError("Unexpected proposer seed roster")
    for seed, expected in REPLY_HASHES.items():
        r = json.loads((root / "generate-responses" / f"{seed}.json").read_text())
        answer = r["response"]
        if (
            r["status"] != "responded"
            or r["manifest_sha256"] != plan["sha256"]
            or r["request_sha256"] != proposals.digest(plan["requests"][seed])
            or r["response_sha256"] != proposals.digest(answer)
            or proposals.digest(json.loads(answer["choices"][0]["message"]["content"]))
            != expected
        ):
            raise ValueError(f"Unrecognized source for scientific transcription {seed}")
        receipts[seed] = r["response_sha256"]
    return {"manifest": plan["sha256"], "response_digests": receipts}


def prepare(root: Path, packet: Path, source: Path, comparator: Path) -> dict:
    """Bind all numerical models and the previous event split before fitting."""
    previous = sealed_read(comparator / "plan.json")
    for name, saved in previous["public_files"].items():
        if hashlib.sha256((packet / name).read_bytes()).hexdigest() != saved:
            raise ValueError(f"Public training release differs for {name}")
    plan = {
        "protocol": "cstr-20b-whole-event-forecast-1",
        "arms": ARMS,
        "public_files": previous["public_files"],
        "split": previous["split"],
        "previous_plan": previous["artifact_sha256"],
        "sources": reply_identity(source),
        "max_nfev_per_start": MAX_NFEV,
        "objective": (
            "Equal event weight, squared rollout residual normalized by "
            "pooled training SD."
        ),
        "decision": (
            "Fit and report every defined interpretation. Selection uses "
            "training data only."
        ),
        "code": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                [
                    __file__,
                    fitting.__file__,
                    discovery.__file__,
                    discovery.equations.__file__,
                    discovery.shapes.__file__,
                ],
            )
        },
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
    }
    return sealed_write(root / "plan.json", plan)


def predict(models: dict, allowed: dict) -> dict:
    """Preserve every scheduled event, including forecast failures."""
    curves, errors = {}, {}
    for name, model in models.items():
        try:
            y = np.asarray(fitting.forecast(model, **allowed), dtype=float)
            if y.shape != (len(allowed["time"]),) or not np.isfinite(y).all():
                raise ValueError("Incomplete or nonfinite forecast")
            curves[name] = y.tolist()
        except (ValueError, RuntimeError, ArithmeticError) as error:
            errors[name] = str(error)
    return {"time": allowed["time"], "predictions": curves, "errors": errors}


def score(event: dict, observed: list, scale: float) -> dict:
    panel = discovery.score(event, observed, scale)
    for name, y in event["predictions"].items():
        panel["scores"][name]["rmse_K"] = float(
            np.sqrt(np.mean((np.asarray(y) - observed) ** 2))
        )
    return panel


def train(root: Path, plan: dict, rows: dict) -> dict:
    """Refit every fixed variant on 12 and 16 events before validation is available."""
    splits = plan["split"]
    if sorted(rows) != splits["all"] or set(splits["refit"]) & set(
        splits["confirmation"]
    ):
        raise ValueError("Training split or roster differs")
    models = {}
    scale = {}
    for stage in ["refit", "all"]:
        subset = [rows[e] for e in splits[stage]]
        scale[stage] = float(
            np.std(np.concatenate([e["targets"]["T"] for e in subset]))
        )
        models[stage] = {
            v: discovery.checkpoint(
                root,
                f"fit-{stage}-{v}",
                plan["artifact_sha256"],
                lambda v=v, subset=subset: fitting.fit(
                    v, subset, max_nfev=plan["max_nfev_per_start"]
                ),
            )
            for v in plan["arms"]
        }
    confirmation = {
        e: score(
            predict(models["refit"], discovery.inputs(rows[e], "T")),
            rows[e]["targets"]["T"],
            scale["refit"],
        )
        for e in splits["confirmation"]
    }
    return sealed_write(
        root / "frozen.json",
        {
            "models": models["all"],
            "confirmation_models": models["refit"],
            "scale_K": scale["all"],
            "confirmation_scale_K": scale["refit"],
            "plan": plan["artifact_sha256"],
            "confirmation": confirmation,
        },
    )


def add_controls(panels: dict, previous: dict, scales: dict) -> dict:
    """Join archived controls after the proposals and their forecasts are frozen."""
    if set(panels) != set(previous["panels"]):
        raise ValueError("Comparison splits differ")
    merged = {}
    for split, events in panels.items():
        saved = previous["panels"][split]
        if set(saved) != set(events):
            raise ValueError("Control event roster differs")
        merged[split] = {}
        for key, row in events.items():
            archive = saved[key]
            if row["time"] != archive["time"] or row["observed"] != archive["observed"]:
                raise ValueError(f"Control grid or observations differ for {key}")
            predictions = {
                alias: archive["predictions"][name]
                for alias, (name, _) in CONTROLS.items()
            }
            v = score(
                {"time": row["time"], "predictions": predictions, "errors": {}},
                row["observed"],
                scales[split],
            )
            if any(
                abs(v["scores"][a]["nmse"] - archive["scores"][n]["nmse"]) > 1e-12
                for a, (n, _) in CONTROLS.items()
            ):
                raise ValueError("Comparison normalization differs")
            merged[split][key] = row | {
                "scores": row["scores"] | v["scores"],
                "predictions": row["predictions"] | predictions,
            }
    return merged


def run(
    root: Path,
    *,
    packet: Path = discovery.PUBLIC,
    source: Path = proposals.DEFAULT,
    comparator: Path = discovery.OUTPUT,
    training_only: bool = False,
) -> dict:
    with _lock(root):
        plan = prepare(root, packet, source, comparator)
        frozen_path = root / "frozen.json"
        frozen = (
            sealed_read(frozen_path)
            if frozen_path.exists()
            else train(root, plan, discovery.load_rows(packet, "train"))
        )
        if frozen["plan"] != plan["artifact_sha256"]:
            raise ValueError("Frozen models belong to a different experiment")
        if training_only:
            return {
                "frozen": frozen["artifact_sha256"],
                "variants": list(frozen["models"]),
            }
        rows = discovery.load_rows(packet, "val")
        allowed = {i: discovery.inputs(row, "T") for i, row in rows.items()}
        path = root / "forecasts.json"
        key = content_hash(allowed)
        if path.exists():
            forecasts = sealed_read(path)
            if (
                forecasts["frozen"] != frozen["artifact_sha256"]
                or forecasts["inputs"] != key
            ):
                raise ValueError("Forecast identity differs")
        else:
            forecasts = sealed_write(
                path,
                {
                    "frozen": frozen["artifact_sha256"],
                    "inputs": key,
                    "forecasts": {
                        i: predict(frozen["models"], x) for i, x in allowed.items()
                    },
                },
            )
        panels = {
            "confirmation": frozen["confirmation"],
            "validation": {
                i: score(event, rows[i]["targets"]["T"], frozen["scale_K"])
                for i, event in forecasts["forecasts"].items()
            },
        }
        archive = sealed_read(comparator / "evaluation.json")
        panels = add_controls(
            panels,
            archive,
            {
                "confirmation": frozen["confirmation_scale_K"],
                "validation": frozen["scale_K"],
            },
        )
        eval_receipt = sealed_write(
            root / "evaluation.json",
            {
                "panels": panels,
                "forecasts": forecasts["artifact_sha256"],
                "control_evaluation": archive["artifact_sha256"],
            },
        )
        arms = {
            name: v | {"parameters": frozen["models"][name]["coefficients"]}
            for name, v in ARMS.items()
        }
        old_models = sealed_read(comparator / "frozen.json")["result"]["models"]
        for alias, (name, label) in CONTROLS.items():
            arms[alias] = {
                "label": label,
                "equation": old_models[name]["id"],
                "parameters": {
                    f"{t['kind']}({','.join(t['channels'])})": t["coefficient"]
                    for t in old_models[name]["terms"]
                },
                "seeds": [],
                "kind": "algorithm",
                "interpretation": "Archived comparison.",
            }
        for name, arm in arms.items():
            for split, events in panels.items():
                metrics = discovery.summary(events, name)
                vals = [e["scores"][name].get("rmse_K") for e in events.values()]
                metrics["mean_event_rmse_K"] = fmean(vals) if None not in vals else None
                arm[split] = metrics
        metadata = {
            "validation_scale_K": frozen["scale_K"],
            "confirmation_scale_K": frozen["confirmation_scale_K"],
            "fit_events": len(plan["split"]["all"]),
            "max_nfev_per_start": plan["max_nfev_per_start"],
            "all_interpretations_reported": True,
        }
        result = sealed_write(
            root / "summary.json",
            {
                "arms": arms,
                "metadata": metadata,
                "evaluation": eval_receipt["artifact_sha256"],
            },
        )
        return {k: v["validation"] for k, v in result["arms"].items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.root, training_only=args.training_only), indent=2))


if __name__ == "__main__":
    main()
