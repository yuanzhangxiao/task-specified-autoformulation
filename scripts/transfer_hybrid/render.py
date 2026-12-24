"""Readable equations and locked forecast exhibits. Raw logs never enter the page."""

from __future__ import annotations

import re

import numpy as np

from . import fit, issue
from . import modes as m
from . import records as r


def fmt(v):
    """Display rounding only. Exact numbers are retained in machine exports."""
    return f"{v:.6g}"


def law(j, t):
    s = t.driver
    if "+" in s or "-" in s:
        s = f"({s})/√2"
    a = z = f"z{j}"
    b = f"w{j}"
    k = fmt(t.rate)
    d = f"u{j}"
    text = [f"{d} = {s}"]
    if t.op != "X":
        f = t.op.replace("**", "^")
        text.append(f"f{j}(X) = " + re.sub(r"\bA\b", f"({fmt(t.scale)})", f))
        if not t.after:
            text.append(f"v{j} = f{j}({d}) - f{j}(0)")
            d = f"v{j}"
    if t.mode == "direct":
        a = d
    elif t.mode == "integral":
        text.append(f"{z}' = {d}")
    elif t.mode in m.DAMPED:
        text.extend(
            [f"{z}' = {k} {b}", f"{b}' = {k} ({d} - {z} - {fmt(2 * t.zeta)} {b})"]
        )
        if t.mode == "velocity":
            a = b
    else:
        text.append(f"{z}' = {k} ({d} - {z})")
        if t.dimension == 2:
            text.append(f"{b}' = {k} ({z} - {b})")
            a = b if t.mode == "cascade" else f"{z} - {b}"
    if t.after:
        a = f"f{j}({a}) - f{j}(0)"
    text.append(f"h{j} = {a}")
    return "\n".join(text)


def equations(item, which=None):
    """Show every map, differential equation, and scaled argument."""
    h = (
        fit.as_hypothesis(item["pick"], item["refit"])
        if which is None
        else fit.as_hypothesis(which)
    )
    lines = [law(i, t) for i, t in enumerate(h.terms, 1)]
    y = "ŷ = " + fmt(h.gains[0])
    for j, b in enumerate(h.gains[1:], 1):
        y += (" + " if b >= 0 else " - ") + fmt(abs(b)) + f" h{j}"
    return "\n\n".join([*lines, y])


def compact(row):
    return {
        "equation": equations(row),
        "terms": row["pick"]["terms"],
        "gains": row["refit"],
        "sponsors": row["pick"]["origins"],
        "branch": row["pick"]["branch"],
        "budget": row["arms_cost"],
        "effects": row["predictions"],
    }


def illustrated(row, score):
    current = compact(row)
    rival = score["alternative"]
    if rival:
        options = issue.eligible(row)
        current["other"] = {
            "selected": equations(row, options[row["pick"]["branch"]]),
            "alternative": equations(row, options[rival["branch"]]),
        }
    return current


def plot_data(y, values, review, cut):
    """Local display only. Round per point and omit all raw device commands."""
    # Keep up to 720 points per event plus each preselected comparison instant.
    curves = {"observed": y}
    for key in review["answers"]:
        for kind in ("refit", "prefix"):
            curves[f"{key}_{kind}"] = values[f"{key}_{kind}"]
    n = y.shape[1]
    base = np.linspace(0, n - 1, min(n, 720), dtype=int)
    records = []
    for event in range(len(y)):
        marks = {
            item["tick"] for item in review["paired"].values() if item["event"] == event
        }
        for item in review["answers"].values():
            alt = item["alternative"]
            if alt and alt["event"] == event:
                marks.add(alt["tick"])
        for v in curves.values():
            marks.update((int(np.argmax(v[event])), int(np.argmin(v[event]))))
        pos = np.unique(np.r_[base, sorted(marks)]).astype(int)
        records.append(
            {
                "i": (pos + cut).tolist(),
                "v": {k: points(v[event, pos]) for k, v in curves.items()},
            }
        )
    return records


def points(row):
    return [float(f"{x:.5g}") for x in row]


def case(data, key, desc, cmd, y, values, row, hypotheses):
    """Hold the simulated truth, public descriptions and model statements apart."""
    outcomes = data["answers"]
    alternatives = {}
    for k, s in outcomes.items():
        alt = s["alternative"]
        if alt is None:
            continue
        i = alt["event"]
        n = y.shape[1]
        sel = row["primary"][k]["pick"]["branch"]
        a, b = [values[f"{k}_b{j}"][i] for j in (sel, alt["branch"])]
        pos = np.unique(
            np.r_[np.linspace(0, n - 1, min(n, 720), dtype=int), alt["tick"]]
        )
        alternatives[k] = {
            "i": (pos + cmd.cut).tolist(),
            "v": {
                "preferred": points(a[pos]),
                "rival": points(b[pos]),
                "observed": points(y[i, pos]),
            },
        }
    return {
        "key": key,
        "task": desc,
        "data": data,
        "cut": cmd.cut,
        "scale": row["primary"]["D"]["scale"],
        "profiles": {k: illustrated(v, outcomes[k]) for k, v in row["primary"].items()},
        "exact": {k: compact(v) for k, v in row["prefix"].items()},
        "proposals": {str(s): hypotheses[f"{key}-{s}"]["states"] for s in r.SEEDS},
        "forms": {
            k: v["operators"] for k, v in row["primary"].items() if k.startswith("LF")
        },
        "records": plot_data(y, values, data, cmd.cut),
        "alternatives": alternatives,
    }
