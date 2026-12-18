"""Calibrate each pre-existing rule through 84 and lock before reading 85+ outcomes."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_simpson
from scipy.optimize import least_squares

from scripts import deg_bridges as models
from scripts import deg_external as data
from scripts import deg_shapes as cell
from scripts.deg_blood import save, sha
from scripts.deg_downturn import residual

ROOT = models.ROOT / "forecast"
# Original European countries and prior national or regional comparisons.
EXCLUDE = (
    36,
    40,
    112,
    124,
    191,
    196,
    203,
    208,
    233,
    352,
    372,
    376,
    410,
    428,
    440,
    470,
    528,
    554,
    578,
    630,
    705,
    826,
    840,
)
TESTS = (
    ("band13", "mixture"),
    ("hit4", "mixture"),
    ("band13", "spread"),
    ("stock1", "mixture"),
    ("stock1", "first"),
    ("band13-lag5", "mixture"),
    ("stock1", "attenuate"),
    ("logistic", "bell"),
    ("emergence", "power"),
)


def table(source: Path, evaluate: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate outcome access from eligibility, which uses coverage and person-time."""
    with zipfile.ZipFile(source) as file:
        ids = pd.read_csv(file.open("id_dict.csv"))
        eligible = ids[(ids.ethnic_code == 99) & (~ids.country_code.isin(EXCLUDE))]
        columns = [*data.KEYS, "py", "cancer_code"]
        all_rows = pd.read_csv(file.open("data.csv"), usecols=columns)
        mask = (
            all_rows.id_code.isin(eligible.id_code)
            & all_rows.sex.isin([1, 2])
            & all_rows.year.isin(data.YEARS)
            & all_rows.age.isin(data.AGES)
            & (all_rows.cancer_code == 1)
        )
        metadata = all_rows[mask]
        pick = regions(metadata, eligible)
        indices = metadata.index[
            metadata.id_code.isin(pick.id_code)
            & (metadata.age.eq(18) if evaluate else metadata.age.lt(18))
        ]
        # Select the permitted lines by row number. No other case counts enter memory.
        accepted = set(indices + 1) | {0}
        subset = pd.read_csv(
            file.open("data.csv"),
            skiprows=lambda i: i not in accepted,
            usecols=[*columns, "cases"],
        )
        expected = metadata.loc[indices].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            subset[columns], expected[columns], check_dtype=False
        )
        return pick, subset.groupby(["id_code", "age"])[["cases", "py"]].sum()


def regions(df: pd.DataFrame, ids: pd.DataFrame) -> pd.DataFrame:
    """Retain one complete all-population registry per previously unused country."""
    if df.duplicated(data.KEYS).any():
        raise ValueError("Repeated registry cells")
    n = len(data.YEARS) * 2 * len(data.AGES)
    stats = df.groupby("id_code").py.agg(["min", "size"])
    ok = stats.index[(stats["min"] > 0) & (stats["size"] == n)]
    size = df[df.age <= 13].groupby("id_code").py.sum()
    pick = ids[ids.id_code.isin(ok)].copy()
    pick["exposure"] = pick.id_code.map(size)
    return pick.sort_values(
        ["country_code", "exposure", "id_code"], ascending=[True, False, True]
    ).drop_duplicates("country_code")


def emergence(x: np.ndarray, steps: int = 12) -> np.ndarray:
    """Linear precursor supply and power conversion as in the earlier collaboration."""
    b, c, p = x
    t = np.arange(steps * 100 + 1) / steps
    integral = np.exp(b) * t + np.exp(c) * t * (t / 100) ** p / (p + 1)
    pool = cumulative_simpson(t * np.exp(integral), dx=1 / steps, initial=0) * np.exp(
        -integral
    )
    return np.diff((0.5 * t**2 - pool)[::steps])


def calibrate(name: str, mode: str, series: dict, df: pd.DataFrame) -> dict:
    """All source parameters, including scale, use closed adult groups only."""
    if (
        df.index.tolist() != list(range(6, 18))
        or (df[["cases", "py"]] <= 0).any().any()
    ):
        raise ValueError("Need positive 25-84 groups only")
    y, py = df.cases.to_numpy(), df.py.to_numpy()
    if mode == "power":
        curve = emergence
        bounds = [(-10, -1), (-8, 1.6), (1, 12)]
        starts = [(-4.75, -0.45, 5.4), (-6, -2, 3), (-8, 1, 9), (-3, -5, 2)]
    else:
        curve = models.design(name, mode, series)
        bounds, starts = models.specs()[mode]

    def profile(x):
        shape = cell.group(curve(x))
        return shape * y.sum() * 1e5 / (py @ shape[:12])

    def loss(x):
        return residual(y, np.maximum(profile(x)[:12] * py / 1e5, 1e-10))

    fits = [
        least_squares(loss, x, bounds=np.array(bounds).T, x_scale="jac", max_nfev=300)
        for x in starts
    ]
    best = min((z for z in fits if z.success), key=lambda z: z.cost)
    pred = profile(best.x)
    return {
        "parameters": best.x.tolist(),
        "deviance": 2 * best.cost,
        "predicted": pred.tolist(),
    }


def lock(root: Path, source: Path) -> dict:
    """One persistent forecast per registry. No held rates are passed to any fitter."""
    pick, dev = table(source, False)
    shapes = models.kernels(models.opportunities(*cell.load_panel(models.ROOT, "d2")))
    meta = {k: sha(Path(k)) for k in [__file__, cell.__file__, models.__file__]}
    config = {
        "source": sha(source),
        "scripts": meta,
        "exclusions": EXCLUDE,
        "rules": TESTS,
        "registries": pick.id_code.tolist(),
        "ages": [25, 84],
        "tail": [85, 95],
        "primary": "band13-mixture",
        "target": "85+ MAPE and direction vs observed 80-84",
        "baseline": "carry observed 80-84 unchanged",
        "panels": {
            file.name: sha(file) for file in (models.ROOT / "d2").glob("t*.npz")
        },
    }
    save(root / "design.json", config)
    output = {}
    for reg in pick.itertuples():
        path = root / f"{reg.id_code}.json"
        if not path.exists():
            df = dev.loc[reg.id_code]
            predictions = {
                f"{key}-{mode}": calibrate(key, mode, shapes, df) for key, mode in TESTS
            }
            save(
                path,
                {
                    "label": reg.id_label,
                    "age80": float(1e5 * df.cases.iloc[-1] / df.py.iloc[-1]),
                    "models": predictions,
                },
            )
        output[str(reg.id_code)] = json.loads(path.read_text())
    result = {"design": sha(root / "design.json"), "predictions": output}
    save(root / "locked.json", result)
    return result


def report(predictions: dict, held: pd.DataFrame) -> dict:
    """Equal weight per catchment. No reselection using these results."""
    entries = {}
    for key, record in predictions.items():
        actual = held.loc[(int(key), 18)]
        y = float(actual.cases * 1e5 / actual.py)
        base = record["age80"]
        rates = {k: v["predicted"][-1] for k, v in record["models"].items()}
        entries[key] = {
            "label": record["label"],
            "observed": y,
            "base": base,
            "forecast": {"carry": base, **rates},
        }
    y = np.array([r["observed"] for r in entries.values()])
    base = np.array([r["base"] for r in entries.values()])
    if not np.all(y > 0):
        raise ValueError("Undefined relative error")
    summary = {}
    for k in next(iter(entries.values()))["forecast"]:
        p = np.array([r["forecast"][k] for r in entries.values()])
        err = 100 * abs(p / y - 1)
        summary[k] = {
            "mape": float(err.mean()),
            "median": float(np.median(err)),
            "declines": int(np.sum(p < base)),
            "direction": int(np.sum(np.sign(p - base) == np.sign(y - base))),
            "better_than_carry": int(np.sum(abs(p - y) < abs(base - y))),
        }
    return {
        "n": len(entries),
        "declines": int(np.sum(y < base)),
        "summary": summary,
        "rows": entries,
    }


def run(root: Path, evaluate: bool) -> None:
    if evaluate and not (root / "locked.json").is_file():
        raise ValueError("Freeze forecasts first")
    archive = data.source(data.ROOT, False)
    fixed = lock(root, archive)
    print(len(fixed["predictions"]), "forecasts locked")
    if evaluate:
        ids, test = table(archive, True)
        if ids.id_code.astype(str).tolist() != list(fixed["predictions"]):
            raise ValueError("Eligibility changed")
        result = report(fixed["predictions"], test)
        save(root / "scores.json", result)
        print(result["declines"], "observed declines")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["lock", "evaluate"])
    cli.add_argument("--root", type=Path, default=ROOT)
    args = cli.parse_args()
    run(args.root, args.action == "evaluate")
