"""Evaluate an age-rate grammar on grouped incidence, with one checkpoint per fit."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from autoformalism.llm.staged_topology import atomic_json
from autoformalism.research import grouped_incidence as inc
from autoformalism.research import trajectory_function_fitting as engine
from autoformalism.staged_topology import content_hash

POOL = "outputs/modeling_incidence_life_span/data/ci5_pooled_all_cancers.tsv"
PANEL = "outputs/wpg/wpg_apc_table.tsv"
CANADA = "Canada (Excl Nova Scotia, Northwest Territories, Nunavut, Quebec and Yukon)"


def panel_groups(
    frame: pd.DataFrame,
    year: int = 2008,
    registries: tuple[tuple[str, str], ...] = (
        (CANADA, "Canada"),
        ("Israel", "Israel"),
    ),
) -> dict[str, inc.Bands]:
    """Avoid overlapping registries, subpopulations and duplicate site exposures."""
    out = {}
    keep = frame[(frame.site == "allcancer") & frame.year.between(year, year + 9)]
    for name, label in registries:
        sample = keep[keep.registry == name]
        keys = ["age", "year", "sex"]
        idx = pd.MultiIndex.from_product(
            [range(6, 15), range(year, year + 10), [1, 2]], names=keys
        )
        if not sample.set_index(keys).index.sort_values().equals(idx):
            raise ValueError(f"Incomplete or duplicate cells for {name}")
        inc.Bands(sample.cases.to_numpy(), sample.py.to_numpy())
        for code in (None, 1, 2):
            rows = sample if code is None else sample[sample.sex == code]
            g = rows.groupby("age")[["cases", "py"]].sum()
            out[f"{label}-{code or 'pooled'}"] = inc.Bands(
                g.cases.to_numpy(), g.py.to_numpy()
            )
    return out


def read_data(path: Path):
    """Read two named text members only, never extracting the supplied program."""
    with zipfile.ZipFile(path) as z:
        tables, hashes = [], {}
        for name in (POOL, PANEL):
            if z.getinfo(name).file_size > 20_000_000 or z.namelist().count(name) != 1:
                raise ValueError("Unexpected table size or duplicate member")
            data = z.read(name)
            hashes[name] = hashlib.sha256(data).hexdigest()
            tables.append(pd.read_csv(io.BytesIO(data), sep="\t"))
    table, panel = tables
    if table.age.tolist() != list(range(1, 19)):
        raise ValueError("Expected ordered age bands 1 to 18")
    all_ages = inc.Bands(table.cases.to_numpy(), table.py.to_numpy(), 0)
    return (
        all_ages.subset(5, 17),
        float(all_ages.observed[-1]),
        panel,
        hashes,
    )


def score(data: inc.Bands, rates: np.ndarray) -> dict:
    """Report errors for each age interval, with equal weighting for MAPE."""
    pred = data.expected(rates) / data.exposure * 1e5
    if (data.cases == 0).any():
        raise ValueError("Percentage error requires positive counts")
    pct = 100 * (pred / data.observed - 1)
    return {
        "rates": pred.tolist(),
        "observed": data.observed.tolist(),
        "deviance": float(np.sum(data.residuals(rates) ** 2)),
        "pct": pct.tolist(),
        "mape": float(np.mean(np.abs(pct))),
    }


def transfer(data: inc.Bands, rates: np.ndarray) -> dict:
    """Calibrate one level on 25-54 and score three older groups without refitting."""
    factor = data.subset(0, 6).scale(rates)
    test = data.subset(6, 9)
    return {
        "factor": factor,
        "fixed": score(test, rates),
        "calibrated": score(test, rates * factor),
    }


def remove_sites(frame: pd.DataFrame, sites: list[str]) -> pd.DataFrame:
    """Subtract disjoint site counts while retaining the single population exposure."""
    index = ["registry", "sex", "year", "age"]
    selected = frame[frame.site.isin(["allcancer", *sites])]
    counts = selected.pivot(index=index, columns="site", values="cases")
    exposure = selected.pivot(index=index, columns="site", values="py")
    if (
        counts.isna().any().any()
        or not exposure.eq(exposure.allcancer, axis=0).all().all()
    ):
        raise ValueError("Missing cells or inconsistent site exposure")
    total = counts.allcancer - counts[sites].sum(axis=1)
    if (total < 0).any():
        raise ValueError("Site counts exceed total")
    return (
        total.to_frame("cases")
        .assign(py=exposure.allcancer, site="allcancer")
        .reset_index()
    )


def sex_ratio(men: inc.Bands, women: inc.Bands) -> float:
    """Ratio of older/younger mean age-specific rates, giving bands equal weights."""

    def growth(data):
        return data.observed[6:].mean() / data.observed[:6].mean()

    return float(growth(men) / growth(women))


def revised(model, base, field, x):
    """A descriptive tilt at bin midpoints acts as a one-parameter control."""
    if field == "tilt":
        return inc.predict(model, base, 14) * ((np.arange(14) + 0.5) / 10) ** x
    return inc.predict(model, base | {field: x}, 14)


def edit(model, base, field, bounds, history):
    """Fit one shape coefficient to prior decades, profiling a scale per decade."""

    def loss(x):
        rates = revised(model, base, field, x)
        return sum(
            float(np.sum(d.residuals(rates * d.scale(rates)) ** 2)) for d in history
        )

    grid = np.linspace(*bounds, 41)
    j = int(np.argmin([loss(x) for x in grid]))
    bracket = grid[max(0, j - 1)], grid[min(j + 1, len(grid) - 1)]
    res = minimize_scalar(loss, method="bounded", bounds=bracket)
    if not res.success:
        raise RuntimeError("Scalar search did not converge")
    value = min([res.x, grid[j], base.get(field, 0.0)], key=loss)
    return {"value": float(value), "deviance": loss(value)}


def challenge(panel, params, root, identity, sites=()):
    """Post-hoc transfer diagnostic conditional on the linear-power model."""
    if sites:
        panel = remove_sites(panel, list(sites))
    history = [panel_groups(panel, y) for y in (1978, 1988, 1998)]
    current = panel_groups(panel)
    c = next(c for c in inc.candidates() if c.name == "free-power")
    model, base = c.compile(), params | {"m": 1.0}
    output = {}
    for src, dest in [("Canada", "Israel"), ("Israel", "Canada")]:
        result = {"ratio": sex_ratio(current[dest + "-1"], current[dest + "-2"])}
        for sex in ["1", "2"]:
            past = [d[src + "-" + sex] for d in history]
            changes = {}
            for field, bounds in (c.bounds | {"tilt": (-3, 3)}).items():
                key = content_hash([identity, src, sex, field, base, sites])
                path = root / "edits" / f"{key}.json"
                if path.exists():
                    saved = json.loads(path.read_text())
                    if saved["digest"] != content_hash([key, saved["fit"]]):
                        raise ValueError("Corrupt edit checkpoint")
                    changes[field] = saved["fit"]
                else:
                    changes[field] = edit(model, base, field, bounds, past)
                    atomic_json(
                        path,
                        {
                            "fit": changes[field],
                            "digest": content_hash([key, changes[field]]),
                        },
                    )
            chosen = min(c.bounds, key=lambda k: changes[k]["deviance"])
            for field, row in changes.items():
                rates = revised(model, base, field, row["value"])
                row["test"] = transfer(current[dest + "-" + sex], rates)["calibrated"]
            shared = transfer(current[dest + "-" + sex], inc.predict(model, base, 14))
            result[sex] = {
                "history_selection": chosen,
                "edits": changes,
                "shared": shared["calibrated"],
            }
        output[dest] = result
    return output


def frozen_shapes(challenge_rows: dict, params: dict) -> dict:
    """Average the two independent historical estimates only given agreement."""
    c = next(c for c in inc.candidates() if c.name == "free-power")
    model, base = c.compile(), params | {"m": 1.0}
    result = {}
    for sex in ("1", "2"):
        records = [row[sex] for row in challenge_rows.values()]
        choices = {row["history_selection"] for row in records}
        if len(records) != 2 or len(choices) != 1:
            raise ValueError("No unique replicated revision")
        chosen = choices.pop()
        entry = {"shared": inc.predict(model, base, 14).tolist()}
        for field in [chosen, "tilt"]:
            value = float(np.mean([r["edits"][field]["value"] for r in records]))
            entry[field] = revised(model, base, field, value).tolist()
        result[sex] = entry
    return result


def check_period(panel: pd.DataFrame, shapes: dict, root: Path, identity: dict) -> dict:
    """Freeze a second comparison before scoring any of its older age bands."""
    registries = (("Denmark", "Denmark"), ("Norway", "Norway"))
    groups = panel_groups(panel, 1998, registries)
    predictions = {}
    for name, _ in registries:
        for sex, models in shapes.items():
            key = name + "-" + sex
            young = groups[key].subset(0, 6)
            predictions[key] = {
                k: (np.array(r) * young.scale(np.array(r))).tolist()
                for k, r in models.items()
            }
    path = root / "period-forecasts.json"
    payload = {"identity": identity, "predictions": predictions}
    if path.exists():
        if content_hash(json.loads(path.read_text())) != content_hash(payload):
            raise ValueError("The forecasts disagree with the saved comparison")
    else:
        atomic_json(path, payload)
    return {
        key: {
            k: score(groups[key].subset(6, 9), np.array(r)) for k, r in models.items()
        }
        for key, models in predictions.items()
    }


def checkpoint(root, identity, candidate, model, data):
    """Invalidate the fit cache on input, code, plan, or dependency changes."""
    path = root / "fits" / f"{candidate.name}-{len(data.cases)}.json"
    key = content_hash([identity, candidate.name, len(data.cases)])
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["key"] == key and saved["digest"] == content_hash(saved["result"]):
            return saved["result"]
        raise ValueError("Incompatible or corrupt checkpoint. Use a fresh output path.")
    result = inc.fit(candidate, model, data)
    atomic_json(path, {"key": key, "result": result, "digest": content_hash(result)})
    return result


def experiment(archive: Path, root: Path) -> dict:
    """Choose on 65-74, report 75-84 for every family, then do separate diagnostics."""
    d, open_rate, panel, hashes = read_data(archive)
    groups = panel_groups(panel)
    identity = {
        "inputs": hashes,
        "versions": {p: version(p) for p in ["numpy", "scipy", "pandas", "casadi"]},
        "code": {
            Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in [__file__, inc.__file__, engine.__file__]
        },
    }
    families = inc.candidates()
    compiled = {c.name: c.compile() for c in families}
    fits = {c.name: {} for c in families}
    for n in (8, 10, 12):
        for c in families:
            model = compiled[c.name]
            result = checkpoint(root, identity, c, model, d.subset(0, n))
            r = inc.predict(model, result["params"])
            finer = inc.predict(c.compile(80), result["params"])
            out = result | {
                "rates": r.tolist(),
                "max_step_change": float(max(abs(r - finer))),
            }
            if n < 12:
                out["next"] = score(d.subset(n, n + 2), r)
            else:
                out["train"] = score(d, r)
                out["transfer"] = {k: transfer(v, r) for k, v in groups.items()}
                out["open_scenarios"] = {
                    f"85-{5 * i - 1}": float(np.mean(r[17:i])) for i in [18, 19, 20]
                }
            fits[c.name][str(5 * (n + 5) - 1)] = out
        if n == 8:
            chosen = min(fits, key=lambda name: fits[name]["64"]["next"]["deviance"])
            atomic_json(
                root / "selection.json", {"identity": identity, "family": chosen}
            )
    secondary = {}
    if chosen == "linear-power":
        for sites, name in [
            ((), "all"),
            (("breast", "prostate"), "excluding_breast_prostate"),
        ]:
            secondary[name] = challenge(
                panel, fits[chosen]["84"]["params"], root, identity, sites
            )
    period = {}
    if secondary:
        shapes = frozen_shapes(secondary["all"], fits[chosen]["84"]["params"])
        period = check_period(panel, shapes, root, identity)
    summary = {
        "period_check": period,
        "exploratory": secondary,
        "identity": identity,
        "selected": chosen,
        "families": fits,
        "observed_open": open_rate,
        "cases": int(d.cases.sum()),
        "person_years": int(d.exposure.sum()),
    }
    atomic_json(root / "results.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = experiment(args.archive, args.out)
    print(json.dumps({"selection": report["selected"], "directory": str(args.out)}))


if __name__ == "__main__":
    main()
