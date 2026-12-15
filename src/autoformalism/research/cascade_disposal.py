"""Conditional disposal fits for the frozen D-33 and double-peak training graphs."""

from __future__ import annotations

from copy import deepcopy
from math import log

import numpy as np
from scipy.optimize import minimize, nnls

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import discovery_checks as checks
from autoformalism.research.feasible_readout import Readout, _solve
from autoformalism.research.fitting_input_support import analyze_support
from autoformalism.research.revision_search import MARGIN_SD
from autoformalism.research.staged_fit_search import Search

LAGS = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 75, 90, 120, 180, 240, 360)
PRODUCTS = {"tissue": ("Gt",), "plasma": ("Gp",), "both": ("Gt", "Gp")}
FAMILIES = ("original", "shared_product", "replace", "add", "lag_only", *PRODUCTS)
SHARED = ("original", "shared_product")
STATE = "disposalMemory"
RATE = "disposalLogRate"


def revise(parent: dict, family: str) -> dict:
    """Edit only a terminal U, keeping the original memory for plasma glucose."""
    if family not in FAMILIES:
        raise ValueError("Unknown disposal probe")
    spec = deepcopy(parent)
    g, f, evidence = spec["graph"], spec["formula"], spec["evidence"]
    eq, keys = f["equations"], f["parameters"]
    names = {STATE, RATE, "actionBase", "actionLag", "actionGt", "actionGp"}
    bindings = evidence["assignments"]
    if (
        names
        & (set(keys) | set(g["variable_types"]) | set().union(*g["sources"].values()))
        or g["variable_types"]["U"] != "algebraic"
        or any("U" in sources for sources in g["sources"].values())
        or set(g["sources"]["U"]) != {"Uii", "autoM0", "EGP", "Gp", "Gt"}
        or bindings
        != [{"requirement_id": "delayed_insulin_action", "memory_states": ["autoM0"]}]
        or evidence["offsets"].get("U") != "Uii"
    ):
        raise ValueError("Unexpected disposal graph")
    if family == "original":
        return spec
    if family not in SHARED:
        g["variable_types"][STATE] = "differential"
        g["sources"][STATE] = ["I", STATE]
        g["initializers"][STATE] = {
            "mode": "map",
            "public_initials": ["I"],
            "state_initials": [],
        }
        f["initializers"][STATE] = "I/100"
        eq[STATE] = f"exp({RATE})*(I/100-{STATE})"
        keys[RATE] = -log(30)
        evidence["memory_drivers"][STATE] = "I"
        bindings[0]["memory_states"] = ["autoM0", STATE] if family == "add" else [STATE]
    parser = RestrictedParser()
    old = parser.parse(eq["U"], location="U").symbols & keys.keys()
    if family == "add":
        eq["U"] += f"+abs(actionLag)*{STATE}"
        keys["actionLag"] = 0.0
    elif family == "replace":
        if eq["U"].count("autoM0") != 1:
            raise ValueError("Expected one shared memory term")
        eq["U"] = eq["U"].replace("autoM0", STATE)
    else:
        # Raw positive lag, with the same units for both shared and split controls.
        lag = STATE
        if family == "shared_product":
            if (
                eq["autoM0"]
                != (
                    "exp(autoM0r)/17.320508075688775*(((I-(25.57853641147267))"
                    "/111.50952787686013)-autoM0)"
                )
                or f["initializers"]["autoM0"]
                != "((I-(25.57853641147267))/111.50952787686013)"
            ):
                raise ValueError("Different shared lag normalization")
            lag = "((25.57853641147267+111.50952787686013*autoM0)/100)"
        for k in old:
            del keys[k]
        keys["actionBase"] = 1.0
        eq["U"] = "Uii+abs(actionBase)"
        if family == "lag_only":
            eq["U"] += f"+abs(actionLag)*{lag}"
            keys["actionLag"] = 1.0
        else:
            for name in PRODUCTS["both" if family == "shared_product" else family]:
                scale = {"Gt": 130, "Gp": 170}[name]
                eq["U"] += f"+abs(action{name})*{lag}*({name}/{scale})"
                keys[f"action{name}"] = 1.0
    g["sources"]["U"] = sorted(
        parser.parse(eq["U"], location="U").symbols - keys.keys()
    )
    return spec


def engine(inputs: tuple, family: str, steps: int) -> Search:
    """Verify the changed graph and its input support before fitting."""
    contract, item, rows = inputs
    spec = revise(item["spec"], family)
    support = analyze_support(contract, spec, rows)
    if (
        support["missing"]
        or support["missing_inputs"]
        or checks.preflight(contract, spec, rows)["reasons"]
    ):
        raise ValueError("Disposal probe failed structural checks")
    e = Search(contract, spec, rows, support, 100)
    e.set_resolution(steps)
    return e


def solve(
    a: np.ndarray, y: np.ndarray, c: np.ndarray, d: np.ndarray, caps: np.ndarray
) -> tuple:
    """Fit the intersection of linear floors and per-event error balls.

    First try the simpler floor-only solution. Exchange only violated floor
    rows into the small convex subproblem. Check primal feasibility against
    every row and require near-stationarity with nonnegative multipliers.
    """
    if (
        caps.ndim != 1
        or not len(caps)
        or len(y) % len(caps)
        or not np.all(np.isfinite(caps))
        or min(caps) < 0
    ):
        raise ValueError("Invalid event budgets")
    size = len(y) // len(caps)
    x = _solve(a, y, c, d)
    design = a.reshape(len(caps), size, -1)

    def slack(v):
        return caps - np.mean((a @ v - y).reshape(len(caps), size) ** 2, axis=1)

    def gradients(v):
        r = (a @ v - y).reshape(len(caps), size)
        return (-2 / size) * np.einsum("ij,ijk->ik", r, design)

    if min(slack(x)) >= -1e-10:
        return x, 0
    active = set(np.flatnonzero(c @ x - d < 1e-9).tolist())
    for step in range(1, 33):
        ix = sorted(active)
        result = minimize(
            lambda v: -slack(v).mean(),
            x,
            jac=lambda v: -gradients(v).mean(axis=0),
            constraints={
                "type": "ineq",
                "fun": lambda v, ix=ix: np.r_[slack(v), c[ix] @ v - d[ix]],
                "jac": lambda v, ix=ix: np.vstack((gradients(v), c[ix])),
            },
            method="SLSQP",
            options={"maxiter": 120, "ftol": 1e-13},
        )
        x = result.x
        # Match the floor solver's absolute feasibility tolerance. The
        # independent replay checks all event losses again in original units.
        if not np.isfinite(x).all() or min(slack(x)) < -1e-8:
            raise ArithmeticError("No verified event-feasible solution")
        floors = c @ x - d
        if min(floors) < -1e-9:
            active.add(int(np.argmin(floors)))
            continue
        margin = np.r_[slack(x), floors]
        close = margin < 1e-7
        rows = np.vstack((gradients(x), c))[close]
        normal = -gradients(x).mean(axis=0)
        dual, err = nnls(rows.T, normal)
        if err > 2e-6 or abs(dual @ margin[close]) > 1e-7:
            raise ArithmeticError("Unverified constrained stationarity")
        return x, step
    raise ArithmeticError("Unresolved per-event readout constraint")


def sweep(e: Search, extra: list, frozen: dict, family: str, caps: np.ndarray) -> dict:
    """Profile the exclusive linear gains at each discrete continuous-time lag."""
    records = e.records + [e.model.record(r) for r in extra]
    rd = Readout(e, "U", records)
    n = len(rd.obs)
    if len(e.rows) != len(caps) or len(set(rd.lengths)) != 1 or not extra:
        raise ValueError("Expected matched equal-length events and removals")
    use = np.arange(n).reshape(len(caps), -1)[:, 1:].ravel()
    sd = e.scales["U"]
    floor = np.r_[rd.public["Uii"][:n], np.zeros(sum(rd.lengths) - n)] + MARGIN_SD * sd
    params = {k: frozen[k] for k in e.keys if k not in rd.keys and k != RATE}
    params.update(dict.fromkeys(rd.keys, 0.0))
    results = []
    for tau in (None,) if family in SHARED else LAGS:
        if tau:
            params[RATE] = -log(tau)
        values = e.model.run(records, e.vector(params))
        base, design = rd._design(values)
        a = design[use] / sd
        y = (rd.obs[use] - base[use]) / sd
        c = np.vstack((design, np.eye(len(rd.keys))[rd.positive]))
        d = np.r_[floor - base, np.zeros(len(rd.positive))]
        free = np.linalg.lstsq(a, y, rcond=None)[0]
        row = {
            "minutes": tau,
            "unrestricted_nmse": float(np.mean((a @ free - y) ** 2)),
            "unrestricted_floor_slack": float(np.min(design @ free + base - floor)),
        }
        results.append(row)
        try:
            constrained = _solve(a, y, c, d)
            row["floor_nmse"] = float(np.mean((a @ constrained - y) ** 2))
            x, passes = solve(a, y, c, d, caps)
        except ArithmeticError as exc:
            row["unresolved"] = str(exc)
            continue
        # Round negative solver noise to zero for magnitude coordinates.
        x[rd.positive] = np.maximum(x[rd.positive], 0)
        losses = np.mean((a @ x - y).reshape(len(caps), -1) ** 2, axis=1)
        if np.min(c @ x - d) < -1e-8 or np.max(losses - caps) > 2e-8:
            raise ArithmeticError("Lost feasibility after magnitude projection")
        row.update(
            nmse=float(losses.mean()),
            passes=passes,
            per_event=losses.tolist(),
            parameters=params | dict(zip(rd.keys, x.tolist(), strict=True)),
        )
    available = [row for row in results if "nmse" in row]
    return {
        "readout": rd.keys,
        "profile": results,
        "best": min(available, key=lambda r: r["nmse"], default=None),
    }
