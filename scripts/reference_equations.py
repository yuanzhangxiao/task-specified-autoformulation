"""Coefficient-free positive controls, kept separate from discovery and scoring."""

from __future__ import annotations

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research.preproposal_cases import BASIN, T2
from autoformalism.research.trajectory_basin_balance import check_transfer_balance
from autoformalism.research.trajectory_function_fitting import _rows, validate_formula
from scripts import revision_round_basin as detention
from scripts import t2_insulin_undershoot_fits as insulin
from scripts import t2_meal_revision_fits as meal

REACTOR = "phase_c_cstr_controlled_reactor_mechanism_canonical_named_"
TASKS = {
    "t2-fixed": T2,
    "t2-modulated": T2,
    "cstr-easy": REACTOR + "easy_reset_v1",
    "cstr-scalar": REACTOR + "hard_reset_v1",
    "cstr-memory": REACTOR + "hard_reset_v1",
    "basin": BASIN,
}


def observed(name: str) -> dict:
    return {"mode": "observed_initial", "channel": name}


def _formula(
    rows: list[dict],
    equations: dict,
    rules: dict,
    initials: dict,
    parameters: str,
    **calibration,
) -> dict:
    """Bind the restricted equations to typed states and declared public inputs."""
    p = dict.fromkeys(parameters.split(), 0.5)
    parser = RestrictedParser()
    sources = {
        k: sorted(parser.parse(v, location=k).symbols - p.keys())
        for k, v in equations.items()
    }
    public = set().union(
        *(rows[0][key] for key in ("inputs", "auxiliaries", "covariates"))
    )
    if set().union(*sources.values()) - public - equations.keys():
        raise ValueError("Unknown forcing in reference specification")
    graph = {
        "sources": sources,
        "initializers": rules,
        "variable_types": {
            k: "differential" if k in rules else "algebraic" for k in equations
        },
    }
    formula = validate_formula(
        graph, {"equations": equations, "initializers": initials, "parameters": p}
    )
    return {"graph": graph, "formula": formula, "calibration": calibration}


def _t2(rows: list[dict], modulated: bool, scale: float) -> dict:
    """Two nested four-state models with training-calibrated resting levels."""
    b, g = insulin.fasting_references(rows)
    stats = meal._normalizers(rows)
    gm, gs = stats["Gp"]
    im, ins = stats["I"]
    um, us = stats["U"]

    def z(name):
        mu, sd = stats[name]
        return f"(({name}-{mu})/{sd})"

    m = f"({meal.MEAL}/{stats[meal.MEAL][1]})"
    v = f"({meal.INFUSION}/{stats[meal.INFUSION][1]})"
    gd = f"{gm}+{gs}*(g0+gt*{z('Gt')}+ge*{z('EGP')}+gm**2*M)"
    h = f"{im}+{ins}*(i0+ie*{z('EGP')}+im**2*{m}+iv**2*{v}+ig**2*{z('Gp')})"
    basal = str(b["basal_level"])
    if modulated:
        basal += f"*exp(-k**2*max(({g['fasting_glucose']}-Gp)/{gs},0))"
    d = f"({um - stats['Uii'][0]})+{us}*(d0+dg*{z('Gp')}+dt*{z('Gt')}+da**2*A)"
    equations = {
        "M": f"exp(rm-0.5)*({m}-M)/{scale}",
        "Gp": f"exp(rg-0.5)*(max({gd},0)-Gp)/{scale}",
        "I": f"exp(ri-0.5)*(max({basal},{h})-I)/{scale}",
        "A": f"exp(ra-0.5)*({z('I')}-A)/{scale}",
        "U": f"Uii+max({d},0)",
    }
    return _formula(
        rows,
        equations,
        {
            "M": {"mode": "map", "public_initials": []},
            "Gp": observed("Gp"),
            "I": observed("I"),
            "A": {"mode": "map", "public_initials": ["I"]},
        },
        {"M": "0", "A": z("I")},
        "rm rg ri ra g0 gt ge gm i0 ie im iv ig d0 dg dt da"
        + (" k" if modulated else ""),
        stats=stats,
        resting_insulin=b,
        resting_glucose=g,
        time_scale=scale,
    )


def _reactor(model: str, rows: list[dict], scale: float) -> dict:
    """Change units for conditioning without adding terms to the frozen supports."""
    channels = [r["targets"] | r["inputs"] | r["auxiliaries"] for r in rows]
    centers = {k: float(np.mean([r[k][0] for r in channels])) for k in channels[0]}
    sd = {k: float(np.std(np.concatenate([r[k] for r in channels]))) for k in centers}
    if min(sd.values()) <= 0:
        raise ValueError("Degenerate reactor training variation")
    y = sd["T"]

    def z(name):
        return f"(({name}-{centers[name]})/{sd[name]})"

    if model == "cstr-easy":
        # T = Z - k*C. C is supplied, so Z has a causal public initializer.
        k = f"(k*{y / sd['C']})"
        return _formula(
            rows,
            {
                "Z": f"(a*(Tf-T)+b*(Tj-T)+c*{y / sd['C']}*(Cf-C))/{scale}",
                "T": f"Z-{k}*C",
            },
            {"Z": {"mode": "map", "public_initials": ["T", "C"]}},
            {"Z": f"T+{k}*C"},
            "a b c k",
            time_scale=scale,
        )
    rules = {"T": observed("T")}
    if model == "cstr-scalar":
        return _formula(
            rows,
            {"T": f"{y / scale}*(b+a*{z('Cf')}+f*{z('Tf')}+j*(Tjf-T)/{y})"},
            rules,
            {},
            "b a f j",
            time_scale=scale,
        )
    equations = {
        "T": f"{y / scale}*(b-exp(r-0.5)*{z('T')}+a*{z('Cf')}"
        f"+f*{z('Tf')}+j*{z('Tjf')}+x+w)"
    }
    for name, driver in (("x", "Cf"), ("w", "Tjf")):
        equations[name] = f"(g{name}*{z(driver)}-exp(r{name}-0.5)*{name})/{scale}"
        rules[name] = {"mode": "shared_parameter"}
    return _formula(
        rows,
        equations,
        rules,
        {"x": "x0", "w": "w0"},
        "b r a f j gx rx x0 gw rw w0",
        time_scale=scale,
        centers=centers,
        sd=sd,
    )


def build(model: str, rows: list[dict]) -> dict:
    """Construct the supplied hypothesis from public training data alone."""
    _rows(rows, "train")
    if model not in TASKS:
        raise ValueError("Unknown reference model")
    times = np.asarray(rows[0]["time"])
    scale = float(np.sqrt(np.median(np.diff(times)) * (times[-1] - times[0])))
    if TASKS[model] == T2:
        return _t2(rows, model == "t2-modulated", scale)
    if TASKS[model] != BASIN:
        return _reactor(model, rows, scale)
    raw = detention._formula({"up": 1.5, "down": 1.5})
    spec = _formula(
        rows,
        raw["equations"],
        {"h_down": observed("h_down"), "h_up": observed("initial_up")},
        {},
        " ".join(raw["parameters"]),
    )
    # Keep the two original generic hydraulic gain starts, in physical units.
    spec["formula"] = validate_formula(spec["graph"], raw)
    balance = check_transfer_balance(
        {"provenance": {"case": BASIN}}, spec["graph"], spec["formula"]
    )
    if balance["status"] != "pass":
        raise ValueError("Unverified transfer")
    return spec | {"balance": balance}
