"""Lock cross-sectional age extrapolations before reading new 85+ case counts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import deg_bridges as earlier
from scripts import deg_forecast as prior
from scripts import deg_ode_bridges as links
from scripts import deg_ode_panel as panel
from scripts import deg_ode_search as search
from scripts.deg_blood import save, sha

ROOT = search.data.ROOT / "forecast"
RULES = (
    links.PRIMARY,
    "first-width",
    "second-mixture",
    "all-mixture",
    "fourth-mixture",
    "pending-mixture",
    "window-mixture",
    "residual-width",
    "residual-mixture",
    "graded-width",
    "graded-mixture",
    "competition-mixture",
)
CONTROLS = ("carry", "precursor", "D2-window", "D2-first")


def eu() -> dict:
    """Read only the predeclared retrospective fits."""
    save(links.ROOT / "plan.json", links.plan())
    record = json.loads((links.ROOT / "locked.json").read_text())
    if record["plan"] != sha(links.ROOT / "plan.json"):
        raise ValueError("Unexpected European results")
    return {k: record["fits"][k]["closed"] for k in RULES}


def lock(root: Path = ROOT) -> dict:
    """Local age groups through 84 only. Save all models for each registry."""
    chosen = search.locked()
    lib = links.library(chosen)
    european = eu()
    local = panel.load()
    d2 = earlier.ROOT / "d2"
    files = [Path(p.__file__) for p in (panel, prior, earlier, links)]
    files += [
        Path(__file__),
        panel.MANIFEST,
        links.ROOT / "locked.json",
        *sorted(d2.glob("t*.npz")),
    ]
    save(
        root / "plan.json",
        {
            "files": {p.name: sha(p) for p in files},
            "rules": RULES,
            "controls": CONTROLS,
            "primary": links.PRIMARY,
            "baseline": "carry",
            "score": "85+ absolute percent error by registry",
            "resample": "20000 country blocks, equal country means, seed 7346",
            "europe": european,
        },
    )
    old = earlier.kernels(
        earlier.opportunities(*earlier.cells.load_panel(earlier.ROOT, "d2"))
    )
    predictions = {}
    for code, (label, table) in local.items():
        if list(table.index) != list(range(6, 18)):
            raise ValueError("Only 25-84 may enter calibration")
        path = root / f"{code}.json"
        if not path.exists():
            y, py = table.cases.to_numpy(), table.py.to_numpy()
            obs = 1e5 * y / py
            runs = {k: links.fit(lib, *k.split("-"), y, py) for k in RULES}
            for key, kind, mode in (
                ("precursor", "emergence", "power"),
                ("D2-window", "band13", "mixture"),
                ("D2-first", "stock1", "first"),
            ):
                runs[key] = prior.calibrate(kind, mode, old, table)
            save(path, {"label": label, "through84": obs.tolist(), "fits": runs})
        saved = json.loads(path.read_text())
        predictions[code] = {
            "label": label,
            "predictions": {k: f["predicted"][-1] for k, f in saved["fits"].items()}
            | {"carry": saved["through84"][-1]},
            "sha": sha(path),
        }
    result = {"plan": sha(root / "plan.json"), "predictions": predictions}
    save(root / "locked.json", result)
    return result


def summarize(rows: dict) -> dict:
    """Compare the same catchments and resample complete country blocks."""
    obs = np.array([r["observed"] for r in rows.values()])
    base = np.array([r["predictions"]["carry"] for r in rows.values()])
    countries = np.array([panel.COUNTRIES[k] for k in rows])
    units = np.unique(countries)
    if len(obs) == 0 or not np.isfinite(obs).all() or obs.min() <= 0:
        raise ValueError("Require nonzero rates for MAPE")
    pred = {
        k: np.array([r["predictions"][k] for r in rows.values()])
        for k in (*RULES, *CONTROLS)
    }
    errors = {k: 100 * np.abs(v / obs - 1) for k, v in pred.items()}
    blocks = {
        k: np.array([v[countries == c].mean() for c in units])
        for k, v in errors.items()
    }
    rng = np.random.default_rng(7346)
    boot = rng.integers(len(units), size=(20000, len(units)))
    result = {}
    for key in errors:
        err = errors[key]
        diff = blocks[links.PRIMARY] - blocks[key]
        result[key] = {
            "error": float(err.mean()),
            "median": float(np.median(err)),
            "wins": int(np.sum(err < errors["carry"])),
            "direction": int(np.sum(np.sign(pred[key] - base) == np.sign(obs - base))),
            "declines": int(np.sum(pred[key] < base)),
            "country_error": float(blocks[key].mean()),
            "country_difference": float(diff.mean()),
            "interval": np.quantile(diff[boot].mean(1), [0.025, 0.975]).tolist(),
        }
    return {
        "registries": len(rows),
        "countries": len(units),
        "declines": int(np.sum(obs < base)),
        "scores": result,
    }


def evaluate(root: Path = ROOT) -> dict:
    """Open the older outcomes only after matching the exact forecast lock."""
    if not (root / "locked.json").is_file():
        raise ValueError("Freeze all forecasts before evaluation")
    frozen = lock(root)
    full = panel.load(evaluate=True)
    european = eu()
    rows = frozen["predictions"]
    if set(rows) != set(full):
        raise ValueError("Unexpected registry inventory")
    transfer = {k: [] for k in european}
    for code, (label, df) in full.items():
        rr = 1e5 * df.cases.to_numpy() / df.py.to_numpy()
        if (
            label != rows[code]["label"]
            or len(rr) != 13
            or rr[-2] != rows[code]["predictions"]["carry"]
        ):
            raise ValueError("Changed calibration data")
        rows[code]["observed"] = float(rr[-1])
        for k, v in european.items():
            transfer[k].append(np.abs(np.array(v["predicted"]) / rr - 1).mean() * 100)
    result = summarize(rows) | {
        "fixed_europe": {k: float(np.mean(a)) for k, a in transfer.items()},
        "rows": rows,
        "locked": sha(root / "locked.json"),
    }
    save(root / "scores.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "evaluate"))
    if parser.parse_args().action == "lock":
        print(len(lock()["predictions"]), "complete forecasts")
    else:
        print(evaluate()["scores"][links.PRIMARY])
