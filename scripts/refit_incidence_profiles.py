"""Descriptive fits of the fixed age-model inventory. No forecast selection."""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import qmc

from autoformalism.research import grouped_incidence as inc
from autoformalism.research import grouped_rate_revision as gr
from autoformalism.research import public_age_ode as ode
from autoformalism.research import trajectory_function_fitting as engine
from autoformalism.staged_topology import content_hash
from scripts import fit_public_age_proposals as trial
from scripts import prompt_20b_transport as api
from scripts import public_age_proposals as study
from scripts import replay_age_notation as notation
from scripts import revise_grouped_rate as revision


@dataclass(frozen=True)
class Window:
    """The last supplied row has one exposure and no known upper age."""

    first: int
    tail_bins: int = 0

    @property
    def stop(self) -> int:
        return 17 + self.tail_bins

    @property
    def title(self) -> str:
        return f"from{self.first * 5}-to{self.stop * 5}"

    def data(self, raw: inc.Bands) -> inc.Bands:
        if raw.start or len(raw.cases) != 18 or self.tail_bins not in range(4):
            raise ValueError("Need 17 closed bands and one open band")
        return raw.subset(self.first, 17 + int(bool(self.tail_bins)))

    def pool(self, grid: np.ndarray) -> np.ndarray:
        """Integrate the open band once, assuming uniform exposure to the endpoint."""
        if grid.shape[0] != self.stop:
            raise ValueError("Unexpected integration horizon")
        if self.tail_bins <= 1:
            return grid
        return np.concatenate([grid[:17], grid[17:].mean(axis=0, keepdims=True)])


def read_table(path: Path) -> inc.Bands:
    rows = pd.read_csv(path, sep="\t").sort_values("age")
    if rows.age.tolist() != list(range(1, 19)):
        raise ValueError("Missing or repeated age group")
    return inc.Bands(rows.cases.to_numpy(), rows.py.to_numpy(), start=0)


def record(data: inc.Bands, rate: np.ndarray, estimate: dict) -> dict:
    """Summarize in-sample errors, separately for young and adult groups."""
    score = ode.score(data, {"curve": rate})
    err = np.abs(score["signed_pct"])
    if not np.isfinite(err).all():
        raise ArithmeticError("Nonfinite score")
    i = 5 - data.start
    return {
        "status": "fitted",
        "estimate": estimate,
        **score,
        "adult_mape": float(err[i : i + 12].mean()),
        "young_mape": float(err[:i].mean()) if i else None,
    }


def _fit(data, names, starts, bounds, columns, *, logged):
    """Profile nonnegative rate gains at each step of the existing local search."""

    def one(x):
        params = np.exp(x) if logged else x
        design = columns(params)
        if design.shape[1] == 1:
            unit = design[:, 0]
            gain = data.scale(unit)
            return data.residuals(unit * gain), np.array([gain]), 0.0
        return gr.profile(data, design)

    def fun(x):
        try:
            return one(x)[0]
        except gr.REJECT:
            return np.full(len(data.cases), 1e7)

    results = []
    for x in starts:
        if len(x):
            res = least_squares(fun, x, bounds=bounds, max_nfev=study.PLAN["max_nfev"])
            if not res.success:
                continue
            x = res.x
        try:
            error, gains, gap = one(x)
        except gr.REJECT:
            continue
        if gains[0] <= 0 or not np.isfinite(error).all():
            continue
        values = np.exp(x) if logged else x
        results.append(
            {
                "params": dict(zip(names, values.tolist(), strict=True)),
                "gains": gains.tolist(),
                "deviance": float(error @ error),
                "gap": gap,
            }
        )
    if not results:
        raise ArithmeticError("No converged fit retaining the primary term")
    return min(results, key=lambda r: r["deviance"]) | {"converged": len(results)}


def generated(data: inc.Bands, w: Window, direction: dict, pair: list[str]) -> dict:
    """Refit an archived hypothesis or a member of the frozen joint grammar."""
    spec, term = direction["spec"], direction["term"]
    basis = [spec["formula"]["equations"]["rate"]]
    if term == "none":
        model = ode.Curve(spec, w.stop, 10)

        def columns(p):
            return w.pool(model.rates(p))[:, None]
    else:
        basis.append(gr.expressions(pair)[term])
        model = gr.Columns(spec, basis, w.stop)

        def columns(p):
            return w.pool(model.run(p))

    plan = study.PLAN
    fit = _fit(
        data,
        model.names,
        ode.starts(len(model.names), plan["starts"], plan["bounds"]),
        np.log(plan["bounds"]),
        columns,
        logged=True,
    )
    scale = max(fit["gains"])
    expr = " + ".join(
        f"({gain / scale!r}) * ({atom})"
        for gain, atom in zip(fit["gains"], basis, strict=True)
        if gain > 0
    )
    child = gr._put_rate(spec, expr) if len(basis) > 1 else spec
    pred = ode.forecast(child, {"params": fit["params"], "scale": scale}, w.stop)
    rates = w.pool(np.array(pred["curve"]))
    out = record(data, rates, fit | {"basis": basis, "scale": scale})
    if not np.isclose(out["deviance"], fit["deviance"], rtol=1e-4, atol=1e-4):
        raise ArithmeticError("Integrated columns differ from replay")
    return out | {
        "formula": child["formula"],
        "edit": direction.get("edit"),
        "term": term,
    }


def reference(data: inc.Bands, w: Window, c: inc.Candidate) -> dict:
    """Double the integration density when fractional powers are steep at birth."""
    model = c.compile()
    names = model.parameters
    bounds = np.array([c.bounds[n] for n in names]).T
    q = qmc.Halton(len(names), scramble=False)
    q.fast_forward(1)
    starts = qmc.scale(q.random(study.PLAN["starts"]), *bounds)

    def grid(density):
        row = SimpleNamespace(
            time=np.arange(w.stop * density + 1) * (5 / density),
            targets={},
            covariates={},
            auxiliaries={},
            inputs={},
        )
        rec = model.record(row)

        def rates(p):
            # Each increment already has the five-year denominator.
            return inc._rates(model, rec, p).reshape(-1, density).sum(axis=1)

        return rates

    low = grid(1)
    for density in (1, 2, 4, 8):
        high = grid(2 * density)
        fit = _fit(
            data,
            names,
            starts,
            bounds,
            lambda p, low=low: w.pool(low(p))[:, None],
            logged=False,
        )
        values = np.array([fit["params"][n] for n in names])
        factor = fit["gains"][0]
        fine = high(values) * factor
        if np.allclose(low(values) * factor, fine, rtol=1e-4, atol=1e-4):
            return record(data, w.pool(fine), fit | {"density": density})
        low = high
    raise ArithmeticError("Unresolved reference integration")


def inventory(answers: dict) -> tuple[dict, dict]:
    """Retain parse failures as outcomes. No scientific corrections or new calls."""
    proposals = {}
    rejected = {}
    for key, reply in sorted(answers.items()):
        name = key[0].upper() + str(int(key[1:]) + 100)
        try:
            spec = ode.specification(notation.clean(reply))
            proposals[name] = {"spec": spec, "term": "none"}
        except trial.FAILURES as exc:
            rejected[name] = {"status": "invalid", "reason": str(exc)[:170]}
    edits = revision._directions(proposals["P108"]["spec"])
    edits.pop("parent")
    return proposals | edits, rejected


def fit_window(
    table: inc.Bands, w: Window, proposals, invalid, folder: Path, identity: str
):
    data = w.data(table)
    pair = gr.factors(proposals["P108"]["spec"])
    fits = invalid.copy()
    refs = {c.name: c for c in inc.candidates()}

    def run(key):
        try:
            if key in refs:
                return reference(data, w, refs[key])
            return generated(data, w, proposals[key], pair)
        except trial.FAILURES as exc:
            return {"status": "unresolved", "reason": str(exc)[:170]}

    for key in [*proposals, *refs]:
        h = content_hash([identity, w.title, key])
        fits[key] = trial._checkpoint(
            folder / w.title / f"{key}.json", h, lambda key=key: run(key)
        )
    output = {
        "models": fits,
        "start": data.start,
        "observed": data.observed.tolist(),
        "tail_bins": w.tail_bins,
    }
    trial._save_once(folder / w.title / "summary.json", output)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--first",
        type=int,
        choices=(0, 5),
        required=True,
        help="First 5-year band, indexed from zero",
    )
    p.add_argument(
        "--tail",
        type=int,
        choices=range(4),
        default=0,
        help="Assumed width of the open band in 5-year bins, 0 to omit",
    )
    args = p.parse_args()
    w = Window(args.first, args.tail)
    table = read_table(args.source / "counts.tsv")
    answers = api.responses(args.source / "batch")
    proposals, invalid = inventory(answers)
    files = [
        __file__,
        inc.__file__,
        ode.__file__,
        gr.__file__,
        engine.__file__,
        study.__file__,
        revision.__file__,
        trial.__file__,
        notation.__file__,
    ]
    policy = {
        "purpose": "descriptive_only",
        "table": content_hash([table.cases.tolist(), table.exposure.tolist()]),
        "answers": content_hash(answers),
        "inventory": content_hash([proposals, invalid]),
        "source": {
            Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()
            for f in files
        },
        "versions": {k: version(k) for k in ["numpy", "scipy", "casadi"]},
    }
    trial._save_once(args.folder / w.title / "protocol.json", policy)
    out = fit_window(table, w, proposals, invalid, args.folder, content_hash(policy))
    print(
        w.title,
        sorted(
            (round(v["deviance"], 3), k)
            for k, v in out["models"].items()
            if v["status"] == "fitted"
        )[:10],
    )


if __name__ == "__main__":
    main()
