"""Training-only sensitivity to seven coefficient mixtures on fixed scalar supports."""

import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import run_finite_shape_revision as fixed
from scripts import run_minimum_cost_repairs as primary

DEFAULT_ROOT = Path("output/simplest-adequate-repair-parameters-v1")


def mixes(start: dict, end: dict, support: list[dict], target: str):
    """Interpolate only aligned coefficients in the exact same ordered basis."""

    def coefficients(model):
        basis = [{"kind": t["kind"], "channels": t["channels"]} for t in model["terms"]]
        if target != model["target"] or basis != support:
            raise ValueError("incompatible ordered scalar support in fitted vectors")
        a = np.asarray([t["coefficient"] for t in model["terms"]], dtype=float)
        if not np.isfinite(a).all():
            raise ValueError("nonfinite coefficient in a saved parameter vector")
        return a

    a, b = coefficients(start), coefficients(end)
    for j in range(1, 8):
        v = a * ((8 - j) / 8) + b * (j / 8)
        yield (
            j,
            {
                "target": target,
                "terms": [
                    t | {"coefficient": float(c)}
                    for t, c in zip(support, v, strict=True)
                ],
            },
        )


def _panel(model, events, target, scale, limit):
    scores = [fixed.score_event("scalar", model, row, target, scale) for row in events]
    if any("error" in s for s in scores):
        return {"status": "forecast_error", "nmse_pass": False, "shape_pass": False}
    total = sum((Fraction(s["nmse"]) for s in scores), Fraction())
    failures = [
        [e["id"], key]
        for e, s in zip(events, scores, strict=True)
        for key, v in s["features"].items()
        if v is False
    ]
    return {
        "mean_nmse": float(total / len(events)),
        "nmse_pass": total <= len(events) * Fraction(limit),
        "shape_pass": not failures,
        "failed_features": failures,
    }


def analyze(root: Path, base: Path, public: Path, *, verify: bool = False) -> dict:
    """Replay fixed finite segments using only fitting and selection evidence."""
    bp = sealed_read(base / "plan.json")
    if bp["protocol"] != "simplest-adequate-scalar-repair-4":
        raise ValueError("incompatible primary experiment protocol")
    digest = bp["artifact_sha256"]
    cat = sealed_read(base / "catalogue.json")
    if cat["plan"] != digest:
        raise ValueError("catalogue and primary plan differ")
    for p in [
        public / "train.json",
        Path(fixed.__file__),
        Path(fixed.pilot.__file__),
        Path(fixed.scalar.__file__),
        Path(fixed.shapes.__file__),
    ]:
        if hashlib.sha256(p.read_bytes()).hexdigest() != bp["files"][p.name]:
            raise ValueError(
                f"primary training data or evaluation code differs: {p.name}"
            )
    versions = [
        fixed.platform.python_version(),
        fixed.np.__version__,
        fixed.scipy.__version__,
    ]
    if versions != bp["versions"]:
        raise ValueError("primary numerical environment differs")

    def receipt(folder, key):
        path = base / folder / (key + ".json")
        saved = sealed_read(path)
        if saved["upstream"] != digest:
            raise ValueError(f"upstream differs for {path}")
        return saved

    pr = receipt("", "parent")
    parent = pr["result"]
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "scalar-parameter-segment-sensitivity-1",
            "base_plan": digest,
            "catalogue": cat["artifact_sha256"],
            "parent": pr["artifact_sha256"],
            "segment_script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "fit": bp["fit"],
            "selection": bp["selection"],
            "right_weight_numerators": list(range(1, 8)),
            "denominator": 8,
            "fit_and_selection_nmse_limit": bp["fit_and_selection_nmse_limit"],
            "objective": "F and S mean NMSE each <= limit; all S checks pass",
            "strict_objective": "also every applicable F check passes",
        },
    )
    target, limit = bp["target"], bp["fit_and_selection_nmse_limit"]
    rows = fixed.pilot.load_rows(public, "train")
    f, s = ([rows[e] for e in plan[k]] for k in ("fit", "selection"))
    scale = float(np.std(np.concatenate([r["targets"][target] for r in f])))
    if not np.isfinite(scale) or scale <= 0 or set(bp["fit"]) & set(bp["selection"]):
        raise ValueError("expected valid fitting scale and separate F/S panels")
    counts = Counter()
    adequate, strict = [], []
    for key, carrier in sorted(cat["carriers"].items()):
        item = cat["entries"][key]
        if bp["use_equal_history_bound"]:
            proof = receipt("bounds", content_hash(tuple(item["sources"])))
            if proof["result"]["mean_event_nmse_lower_bound"] > limit:
                counts["proof_excluded_supports"] += 1
                continue
        if key == parent["id"]:
            left, lhs = parent, pr["artifact_sha256"]
        elif not carrier["terms"]:
            left, lhs = {"target": target, "terms": []}, "zero_drift"
        else:
            warm = receipt("starts", content_hash(key))
            left, lhs = warm["result"].get("model"), warm["artifact_sha256"]
        refit_key = key + "|refit" if key == parent["id"] else key
        refit = receipt("fits", content_hash(refit_key))
        right = refit["result"].get("model")
        if left is None or right is None:
            counts["unavailable_fitted_pair"] += 1
            continue

        def compute(left=left, right=right, carrier=carrier):
            points = []
            for j, model in mixes(left, right, carrier["terms"], target):
                fs, ss = (_panel(model, p, target, scale, limit) for p in (f, s))
                hit = fs["nmse_pass"] and ss["nmse_pass"] and ss["shape_pass"]
                points.append(
                    {
                        "j": j,
                        "fit": fs,
                        "selection": ss,
                        "adequate": hit,
                        "strict": hit and fs["shape_pass"],
                    }
                )
            return {"points": points}

        stamp = content_hash([plan["artifact_sha256"], lhs, refit["artifact_sha256"]])
        result = fixed.pilot.checkpoint(
            root / "supports", content_hash(key), stamp, compute
        )
        if verify and result != compute():
            raise ValueError(f"recomputed segment scores differ: {key}")
        counts["scored_supports"] += 1
        counts["scored_points"] += len(result["points"])
        for p in result["points"]:
            if p["adequate"]:
                witness = {
                    "carrier": key,
                    "cost": item["cost"],
                    "j": p["j"],
                    "fit_nmse": p["fit"]["mean_nmse"],
                    "selection_nmse": p["selection"]["mean_nmse"],
                    "fitting_failures": len(p["fit"]["failed_features"]),
                }
                adequate.append(witness)
                if p["strict"]:
                    strict.append(witness)

    def winners(hits):
        minimum = min((w["cost"] for w in hits), default=None)
        return {
            "minimum_cost": minimum,
            "points": len(hits),
            "supports": len({w["carrier"] for w in hits}),
            "minimum_witnesses": [w for w in hits if w["cost"] == minimum],
        }

    return sealed_write(
        root / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "counts": dict(counts),
            "adequacy": winners(adequate),
            "strict": winners(strict),
            "optimizer_calls": 0,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=primary.DEFAULT_ROOT)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--public", type=Path, default=fixed.DEFAULT_PUBLIC)
    parser.add_argument(
        "--verify", action="store_true", help="recompute every saved segment score"
    )
    args = parser.parse_args()
    with _lock(args.root):
        result = analyze(args.root, args.base, args.public, verify=args.verify)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
