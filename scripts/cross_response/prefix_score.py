"""Score strictly later samples after all training-prefix decisions are sealed."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release, research

from . import api, prefix


def _predict(fit: Path, row: dict, result: dict) -> dict:
    """An invalid experimental rollout never borrows the reference prediction."""
    event = [inputs(row)]
    if result["registered_route"] == "abstain":
        return {"registered": "abstained", "experimental": "abstained"}
    try:
        issued = api.predict(fit, event)
    except (ArithmeticError, ValueError, RuntimeError) as err:
        if not result["choice"]:
            return {
                "registered": "failed",
                "experimental": "not_selected",
                "reason": str(err),
            }
        base = fit / "basis" / result["config"]["packet"]
        try:
            ref = research.predict(base, event)
        except (ArithmeticError, ValueError, RuntimeError) as ref_err:
            return {
                "registered": "failed",
                "experimental": "joint_call_failed",
                "reason": str(err),
                "reference_error": str(ref_err),
            }
        if ref["report"] != result["disclosure"]:
            raise ValueError("Parent identity changed") from err
        return {
            "registered": ref["predictions"][0],
            "experimental": "failed",
            "reason": str(err),
        }
    if issued["result"] != result["artifact_sha256"]:
        raise ValueError("Prediction from another fit")
    challenge = issued["experimental"]
    return {
        "registered": issued["registered"]["predictions"][0],
        "experimental": challenge[0] if challenge is not None else "not_selected",
    }


def rmse(error) -> float:
    """Compute an unnormalized, equally sampled error in the original units."""
    if not len(error) or not np.isfinite(error).all():
        raise ValueError("No valid continuation samples")
    return float(np.sqrt(np.mean(np.square(error))))


def _pair(rows, predictions, starts, pair) -> dict:
    left, right = pair["on"], pair["off"]
    if left not in predictions or right not in predictions:
        return {"available": False}
    if rows[left]["time"] != rows[right]["time"] or starts[left] != starts[right]:
        raise ValueError("Unaligned reference contrast")
    t = rows[left]["time"]
    j = starts[left]
    result = {"available": True, "from": t[j], "targets": {}}
    for y in rows[left]["targets"]:
        obs = np.subtract(rows[left]["targets"][y], rows[right]["targets"][y])
        est = np.subtract(predictions[left][y], predictions[right][y])
        i = int(np.argmax(np.abs(obs)))
        result["targets"][y] = {
            "time": t[i],
            "peak_withheld": i >= j,
            "observed_at_peak": float(obs[i]) if i >= j else None,
            "forecast_at_peak": float(est[i]) if i >= j else None,
            "difference_rmse": rmse(est[j:] - obs[j:]),
            "observed": obs[j:].tolist(),
            "predicted": est[j:].tolist(),
            "time_grid": t[j:],
        }
    return result


def metrics(rows: dict, issued: dict, starts: dict, pair: dict) -> dict:
    """Keep the requested denominator, both single-arm scores and a common subset."""
    if issued.keys() != rows.keys() or starts.keys() != rows.keys():
        raise ValueError("Incomplete forecast register")
    names = ("registered", "experimental")
    ok = {
        a: {i: r[a] for i, r in issued.items() if isinstance(r[a], dict)} for a in names
    }
    common = sorted(ok["registered"].keys() & ok["experimental"].keys())
    targets = sorted(next(iter(rows.values()))["targets"])
    summary = {"requested": len(rows), "common": len(common)}
    for a in names:
        errors = {}
        for i, pred in ok[a].items():
            j = starts[i]
            if set(pred) != set(targets) or any(
                len(v) != len(rows[i]["time"]) for v in pred.values()
            ):
                raise ValueError("Partial rollout")
            errors[i] = {
                y: np.subtract(pred[y][j:], rows[i]["targets"][y][j:]) for y in targets
            }

        def summarize(ids, data=errors):
            if not ids:
                return None
            return {q: rmse(np.concatenate([data[i][q] for i in ids])) for q in targets}

        summary[a] = {
            "status": dict(
                Counter("issued" if i in ok[a] else r[a] for i, r in issued.items())
            ),
            "errors": {
                i: {y: rmse(e) for y, e in values.items()}
                for i, values in errors.items()
            },
            "pooled_rmse": summarize(sorted(errors)),
            "common_rmse": summarize(common),
            "pair": _pair(rows, ok[a], starts, pair),
        }
    summary["same_samples"] = {
        y: sum(
            int(
                np.equal(
                    ok["registered"][i][y][starts[i] :],
                    ok["experimental"][i][y][starts[i] :],
                ).sum()
            )
            for i in common
        )
        for y in targets
    }
    summary["common_samples"] = sum(len(rows[i]["time"]) - starts[i] for i in common)
    summary["issues"] = {k: v["reason"] for k, v in issued.items() if "reason" in v}
    return summary


def evaluate(root: Path, public: Path, reference: Path, out: Path) -> dict:
    """Use the full-run witness only in this separate scoring process."""
    locked = sealed_read(root / "locked.json")
    plan = sealed_read(root / "plan.json")
    text, rows = release.packet(public)
    full = sealed_read(reference / "result.json")
    pair = full["witness"]
    if (
        locked["plan"] != plan["artifact_sha256"]
        or plan["code"] != prefix.method()
        or full["method"] != content_hash(api.identity())
        or full["config"]
        != {
            "public": content_hash([text, rows]),
            "packet": public.name,
            "mode": "exact",
        }
        or not pair
        or set(locked["choices"]) != {str(k) for k in prefix.DIVISORS}
    ):
        raise ValueError("Incompatible choices or missing reference contrast")
    truth = {r["trajectory_id"]: r for r in rows}
    with _lock(out):
        cfg = {"prefix": locked["artifact_sha256"], "full": full["artifact_sha256"]}
        stamp = locks.pin(
            out,
            cfg,
            {"score": content_hash(Path(__file__).read_text()), "fit": plan["code"]},
        )
        summary = {}
        for tag, item in sorted(locked["choices"].items()):
            fit = root / tag / "fit"
            result = sealed_read(fit / "result.json")
            subset = [prefix.crop(r, int(tag)) for r in rows]
            digest = content_hash([text, subset])
            if (
                digest != plan["config"]["prefixes"][tag]
                or result["config"]
                != {"mode": "exact", "public": digest, "packet": public.name}
                or result["method"] != full["method"]
                or {k: result[k] for k in item} != item
            ):
                raise ValueError("Wrong prefix for scoring packet")
            ends = {r["trajectory_id"]: len(r["time"]) for r in subset}
            refusal = None
            base = fit / "basis" / public.name / "fit"
            export = sealed_read(base / "export.json")
            if (
                export["artifact_sha256"] != result["parent"]
                or export["route"] != result["registered_route"]
            ):
                raise ValueError("Unmatched parent")
            if export["route"] == "abstain":
                nested = sealed_read(base / "base/export.json")
                if nested["artifact_sha256"] != export["base"]["digest"]:
                    raise ValueError("Mismatched upstream decision")
                refusal = {
                    "underlying_reason": nested["choice"]["reason"],
                    "stage": nested["choice"]["stage"],
                    "release_reason": export["reason"],
                }
            ledger = {}
            for idx, (event, row) in enumerate(truth.items()):
                ledger[event] = locks.stage(
                    out,
                    f"{tag}-{idx:03}",
                    stamp,
                    lambda r=row, f=fit, x=result: _predict(f, r, x),
                )
            summary[tag] = {
                "fit": item,
                "refusal": refusal,
                "witness": result["witness"],
                "last_times": {r["trajectory_id"]: r["time"][-1] for r in subset},
                **metrics(truth, ledger, ends, pair),
            }
        return sealed_write(
            out / "summary.json",
            locks.plain({"plan": stamp, "reference": pair, "results": summary}),
        )


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "reference", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    result = evaluate(**vars(parser.parse_args(args)))
    print(
        json.dumps(
            {
                k: [
                    v["fit"]["action"],
                    v["registered"]["pooled_rmse"],
                    v["experimental"]["pooled_rmse"],
                ]
                for k, v in result["results"].items()
            }
        )
    )


if __name__ == "__main__":
    main()
