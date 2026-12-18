"""Retrospective check of frozen late-age ratios on the existing 34 registries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts import deg_hybrid_check as check
from scripts import deg_ode_transfer as prior
from scripts.deg_blood import save, sha


def summarize(
    ratios: dict[str, float], observed: np.ndarray, countries: np.ndarray
) -> dict:
    """Compare each relative forecast against a flat rate, paired within country."""
    if (
        observed.ndim != 1
        or not len(observed)
        or observed.shape != countries.shape
        or not np.isfinite(observed).all()
        or observed.min() <= 0
        or not all(np.isfinite(v) and v > 0 for v in ratios.values())
        or "carry" in ratios
    ):
        raise ValueError("Require positive ratios and paired country labels")
    units = np.unique(countries)
    ix = np.random.default_rng(7346).integers(len(units), size=(20000, len(units)))
    base = 100 * np.abs(1 / observed - 1)
    out = {}
    for tag, r in ({"carry": 1.0} | ratios).items():
        err = 100 * np.abs(r / observed - 1)
        differences = np.array([(err - base)[countries == c].mean() for c in units])
        out[tag] = {
            "ratio": r,
            "error": float(err.mean()),
            "wins": int(np.sum(err < base)),
            "difference": float(differences.mean()),
            "interval": np.quantile(differences[ix].mean(1), [0.025, 0.975]).tolist(),
        }
    return out


def run() -> dict:
    """Reuse previously scored population summaries without tuning any parameters."""
    preds = check.forecasts()
    source = prior.ROOT / "scores.json"
    old = json.loads(source.read_text())
    if (
        old["locked"] != sha(prior.ROOT / "locked.json")
        or old["rows"].keys() != prior.panel.COUNTRIES.keys()
    ):
        raise ValueError("Changed registry panel")
    observed = np.array(
        [r["observed"] / r["predictions"]["carry"] for r in old["rows"].values()]
    )
    countries = np.array([prior.panel.COUNTRIES[c] for c in old["rows"]])
    result = {
        "forecasts": sha(check.LOCK),
        "source": sha(source),
        "script": sha(Path(__file__)),
        "registry_count": len(observed),
        "countries": len(np.unique(countries)),
        "decreases": int(sum(observed < 1)),
        "median_ratio": float(np.median(observed)),
    }
    for j, end in enumerate((90, 95, 100)):
        ratios = {k: v["tails"][j] / v["europe"][-2] for k, v in preds.items()}
        result[str(end)] = summarize(ratios, observed, countries)
    save(check.af.ROOT / "registries.json", result)
    return result


if __name__ == "__main__":
    study = run()
    for key, row in study["95"].items():
        print(key, round(row["error"], 2), row["wins"])
