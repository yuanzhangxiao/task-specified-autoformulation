"""Freeze annual forecasts, then evaluate geographically separate registry panels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import simpson

from scripts import deg_bridges as bridge
from scripts import deg_cutoffs as cutoff
from scripts import deg_downturn as old
from scripts import deg_external as data
from scripts import deg_shapes as cell
from scripts.deg_blood import save, sha

PRIMARY = "d2-band13-mixture"
MATCHED = "13808d89c8c2fe738decf83202d95c3f92402eebcdd71e49639e32a48a7279b7"
SCOTTISH = "39a0f7c48d7dbdcab5b76cf7d2110edd40f3906e93aa491b64f3fd774baba639"


def inventory(root: Path) -> dict:
    """Include sensitivity cases and old retrospective fits as distinct benchmarks."""
    stored = {}
    sources = {}

    def checked(path: Path) -> list:
        sources[str(path)] = sha(path)
        return json.loads(path.read_text())["fits"]

    for source in ("d2", "weekly"):
        for key, result in checked(root / source / "locked.json").items():
            if not result["infeasible"]:
                stored[f"{source}-{key}"] = result["annual"]
    tails = []
    for t in cell.events.CENTERS:
        path = cutoff.ROOT / f"t{t}.npz"
        if sha(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
            raise ValueError("Unknown extended recording")
        with np.load(path, allow_pickle=False) as values:
            tails.append(values["tails"])
    mass = -np.diff(cell.midpoint(np.stack(tails)), axis=-1)
    for f in checked(cutoff.ROOT / "locked.json"):
        w = cutoff.weights(f["link"], mass.shape[-1], f["decay"])
        annual = f["scale"] * (cell.mix(f["center"], f["width"]) @ (mass @ w))
        np.testing.assert_allclose(cell.group(annual), f["predicted"], atol=1e-8)
        suffix = "spread" if f["fixed"] else "mixture"
        stored[f"extended-{f['link']}-{suffix}"] = annual.tolist()
    for f in checked(old.OUT / "frozen.json"):
        if f["tail"] == 95 and f["selected"]:
            rates = old.trajectory(f["model"], f["power"], f["params"])["rate"]
            annual = simpson(
                np.lib.stride_tricks.sliding_window_view(rates, old.STEPS + 1)[
                    :: old.STEPS
                ],
                dx=1 / old.STEPS,
                axis=1,
            )
            np.testing.assert_allclose(cell.group(annual), f["predicted"], atol=1e-7)
            stored["prior-" + f["model"]] = annual.tolist()
    return {
        "sources": sources,
        "script": sha(Path(__file__)),
        "primary": PRIMARY,
        "annual": stored,
        "matched_sha": MATCHED,
        "scotland_sha": SCOTTISH,
        "metrics": [
            "equal-country MAPE",
            "final age change",
            "MAPE 65+ after 25-64 scale",
        ],
        "age_assumptions": [
            "primary 85-94 or split 85-89 and 90-99",
            "sensitivity 85-89, 85-99 and 90-94",
        ],
    }


def read(root: Path, split: bool) -> pd.DataFrame:
    name, tag, expected = (
        ("scotland", "scotland-", SCOTTISH) if split else ("panel", "", MATCHED)
    )
    table = root / f"{name}.tsv"
    manifest = json.loads((root / f"{tag}manifest.json").read_text())
    if sha(table) != expected or manifest["sha256"][table.name] != expected:
        raise ValueError("Unverified geographic panel")
    return pd.read_csv(table, sep="\t")


def score(annual: np.ndarray, obs: pd.DataFrame, split: bool) -> dict:
    """Secondary regional level uses no old-age cases. No local scaling in Scotland."""
    ages = list(range(6, 20 if split else 19))
    if (
        obs.age.tolist() != ages
        or annual.shape != (100,)
        or not np.isfinite(annual).all()
    ):
        raise ValueError("Check age alignment")
    rates = obs.rate1e5.to_numpy()
    pred = cell.group(annual)
    if split:
        pred = np.r_[cell.group(annual, 90), annual[90:100].mean()]
    result = bridge.measures(pred, rates)
    result["predicted"] = pred.tolist()
    result["last_sensitivity"] = (
        [float(annual[90:95].mean()), float(annual[90:100].mean())]
        if split
        else [float(cell.group(annual, n)[-1]) for n in (90, 95, 100)]
    )
    if not split:
        scale = 1e5 * obs.cases.iloc[:8].sum() / (obs.py.to_numpy()[:8] @ pred[:8])
        result["scale"] = float(scale)
        result["rescaled_65plus"] = bridge.measures(scale * pred[8:], rates[8:])["mape"]
    return result


def run(root: Path, external: Path, evaluate: bool) -> None:
    path = root / "forecasts.json"
    if evaluate and not path.exists():
        raise ValueError("Lock annual forecasts first")
    locked = inventory(root)
    save(path, locked)
    if not evaluate:
        return
    outcomes = root / "geographic.json"
    if outcomes.exists():
        if json.loads(outcomes.read_text())["lock"] != sha(path):
            raise ValueError("Forecast mismatch")
        return
    countries = {}
    observed = {}
    for split in (False, True):
        for country, frame in read(external, split).groupby("country"):
            rows = frame.sort_values("age")
            observed[country] = rows.rate1e5.tolist()
            countries[country] = {
                k: score(np.asarray(f), rows, split)
                for k, f in locked["annual"].items()
            }
    if set(countries) != set(data.COUNTRIES) | {"Scotland"}:
        raise ValueError("Unexpected regions")
    summary = {
        key: {
            metric: float(np.mean([countries[c][key][metric] for c in data.COUNTRIES]))
            for metric in ("mape", "rescaled_65plus")
        }
        for key in locked["annual"]
    }
    save(
        outcomes,
        {
            "lock": sha(path),
            "matched": summary,
            "observed": observed,
            "scores": countries,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["lock", "evaluate"])
    cli.add_argument("--root", type=Path, default=bridge.ROOT)
    cli.add_argument("--external", type=Path, default=data.ROOT)
    args = cli.parse_args()
    run(args.root, args.external, args.phase == "evaluate")
