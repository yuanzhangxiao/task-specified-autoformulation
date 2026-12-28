"""Ask if a richer *observed* proxy can also approximate the linked sensor."""

from __future__ import annotations

import argparse
import math
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.verification_feedback.revise import record

from . import archive, decision, grid_study, report
from .geometry import Space, norm


def expand(signals: np.ndarray, lengths: list[int]) -> dict[str, np.ndarray]:
    """Input columns are elapsed clock and contemporaneous public channels."""
    x = np.asarray(signals, float)
    if (
        x.ndim != 2
        or x.shape[1] < 2
        or not lengths
        or len(x) != sum(lengths)
        or any(type(n) is not int or n < 1 for n in lengths)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Need an aligned matrix starting with the elapsed clock")
    with np.errstate(over="raise", invalid="raise"):
        cross = np.column_stack(
            [
                x[:, i] * x[:, j]
                for i, j in combinations_with_replacement(range(x.shape[1]), 2)
            ]
        )
        change = np.zeros_like(x[:, 1:])
        offset = 0
        for n in lengths:
            t = x[offset : offset + n, 0]
            if t[0] != 0 or (np.diff(t) <= 0).any():
                raise ValueError("Each elapsed clock must start at zero and increase")
            change[offset + 1 : offset + n] = np.diff(
                x[offset : offset + n, 1:], axis=0
            )
            offset += n
    return {
        "quadratic": np.column_stack((x, cross)),
        "history": np.column_stack((x, change)),
    }


def compare(
    x: np.ndarray, y: np.ndarray, pilot: list[int], positions: list[int], unit: float
) -> dict:
    """Report best common fit and the distinct estimate from the pilot."""
    if set(pilot).intersection(positions) or not 0 < unit < math.inf:
        raise ValueError("Use a separate pilot and a valid unit")
    new = x[positions]
    values = y[positions]
    try:
        space = Space.affine("proxy", new)
        if not space.df:
            return {"status": "saturated", "rank": space.rank}
        d = float(space.distance(values) / unit)
        check = decision.calibrate(new, values, new)
        if not math.isclose(check.rms_pilot / unit, d, abs_tol=1e-8):
            return {"status": "unstable", "rank": space.rank}
    except (ArithmeticError, ValueError, np.linalg.LinAlgError):
        return {"status": "unstable"}
    try:
        old = decision.calibrate(x[pilot], y[pilot], new)
        transfer = float(norm(old.prediction - values) / np.sqrt(len(new)) / unit)
    except (ArithmeticError, ValueError, np.linalg.LinAlgError):
        transfer = None
    return {
        "status": "evaluated",
        "rank": space.rank,
        "df": space.df,
        "rms": d,
        "transfer": transfer,
    }


def assess(
    design: dict, clean: dict, readings: np.ndarray, menu: dict[str, np.ndarray]
) -> dict:
    """One extra rival can defeat specificity without defeating fidelity."""
    sampling = design["sampling"]
    unit = clean["unit"]
    tau = clean["policy"]["tolerance"] / unit
    results = {}
    for k, ix in (
        ("panel", sampling["assessment"]["2"]["indices"]),
        ("grid", sampling["complete"]),
    ):
        main = clean["panels"]["2" if k == "panel" else "grid"]["refined"]
        other = main["normalized_rms"][main["nearest_rival"]]
        target = main["normalized_rms"]["proposed"]
        proxy = main["normalized_rms"]["proxy"]
        rivals = {
            name: compare(x, readings, sampling["pilot"], ix, unit)
            for name, x in menu.items()
        }
        known = [x["rms"] for x in rivals.values() if x["status"] == "evaluated"]
        if any(e > proxy + 1e-8 for e in known):
            raise ArithmeticError("Nesting check failed for expanded proxy")
        closest = min([other, *known])
        if target >= tau:
            verdict = "misses_tolerance"
        elif closest <= tau:
            verdict = "another_explanation_fits"
        elif len(known) < len(rivals):
            verdict = "withheld"
        else:
            verdict = "within_and_separated"
        results[k] = {
            "position_count": len(ix),
            "status": verdict,
            "original": main["status"],
            "target": target,
            "old_rival": other,
            "linear": proxy,
            "rivals": rivals,
            "tolerance": tau,
        }
    return results


def run(source: Path, root: Path, verify: bool = False) -> str:
    archive.disjoint(source, root)
    dest = root / "rivals"
    replay = root / "replay"
    pins = report.release()
    plan = ids.read(replay / "design.json", pins["DESIGN"])
    header = {
        "reference": pins["RESULTS"],
        "design": pins["DESIGN"],
        "program": ids.sha(Path(__file__)),
        "reader": ids.sha(Path(grid_study.__file__)),
    }
    # Commit the extended inputs and their numerical hashes first.
    with _lock(dest):
        roster = {}
        menus = {}
        for key, stamp in sorted(plan["cases"].items(), reverse=verify):
            d = ids.read(replay / "cases" / key / "design.json", stamp)
            if d["status"] == "nominated":
                menu = expand(np.array(d["proxy"]), d["lengths"])
                menus[key] = menu
                roster[key] = {
                    k: ids.content_hash(m.tolist()) for k, m in sorted(menu.items())
                }
        committed = record(dest, "plan", header | {"inputs": roster}, verify)
        results = {}
        for key, _, r, d, details in grid_study.records(
            source, replay, pins["RESULTS"], reverse=verify
        ):
            item = {"plan": committed, "link": r["status"], "key": key}
            if details:
                _, clean, audits, _ = details
                observations = next(iter(audits.values()))["observations"][
                    clean["sensor"]
                ]
                item["checks"] = assess(d, clean, np.array(observations), menus[key])
                item["sensor"] = clean["sensor"]
                for k, result in item["checks"].items():
                    print(
                        clean["sensor"],
                        k,
                        result["status"],
                        [m.get("rms") for m in result["rivals"].values()],
                        flush=True,
                    )
            results[key] = record(dest / "cases" / key, "sensitivity", item, verify)
        return record(dest, "manifest", {"plan": committed, "cases": results}, verify)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
