"""Post-hoc check of a redundant cumulative counter in the adult C proposal."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from jsonschema import Draft202012Validator
from scipy.integrate import solve_ivp

from scripts import deg_construct as study
from scripts.deg_blood import save, sha

# These are the only three reviewed expressions for which the checks apply.
# Never execute a string supplied by a proposer.
FLUX = {"A": "b*x*y", "B": "b*(t-c)/(t+c)*x*y", "C": "b*t*x*y/(1+d*t)"}


def reviewed(arm: str, reply: dict) -> dict:
    """Check the exact reviewed dynamics and return the two active states."""
    Draft202012Validator(study.public.schema()).validate(reply)
    flow = "a*x+" + FLUX[arm]
    expected = [
        ("x", "1", "-" + flow.replace("+", "-", 1)),
        ("y", "0", flow if arm == "B" else flow + "-c*y"),
    ]
    if arm == "C":
        expected.append(("z", "0", "c*y"))
    target = "y*exp(-d*t)" if arm == "B" else "c*y"
    states = reply["states"]
    parsed = [(s["name"], s["initial"], s["rhs"]) for s in states]
    if parsed != expected or reply["output"] != target:
        raise ValueError("Equivalence check restricted to reviewed expressions")
    return reply | {"states": states[:2]}


def inspect(arm: str, result: dict) -> dict:
    """Replay the full dynamics and cumulative incidence with an independent solver."""
    params = result["estimate"]["params"]
    a, b, c = (params[k] for k in "abc")
    d = params.get("d", 0.0)

    def full(t, state):
        x, y, _, _ = state
        if arm == "A":
            s = b
        elif arm == "B":
            s = b * (t - c) / (t + c)
        else:
            s = b * t / (1 + d * t)
        flow = a * x + s * x * y
        loss = 0 if arm == "B" else c * y
        recorded = y * np.exp(-d * t) if arm == "B" else loss
        return [-flow, flow - loss, loss, recorded]

    sol = solve_ivp(
        full,
        (0, 0.95),
        [1, 0, 0, 0],
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
        t_eval=np.arange(96) / 100,
    )
    if not sol.success or sol.y.min() < -1e-10:
        raise ArithmeticError("Invalid trajectory")
    x, y, z, integral = sol.y
    np.testing.assert_allclose(x + y + z, 1, rtol=0, atol=1e-10)
    idx = np.r_[25:86:5, 95]
    rate = np.diff(integral[idx]) / np.diff(sol.t[idx]) * result["estimate"]["scale"]
    np.testing.assert_allclose(rate, result["predicted"], rtol=1e-4, atol=1e-4)
    return {
        "largest_absolute_rate_discrepancy": max(abs(rate - result["predicted"])),
        "predictions": {
            str(i): {
                "normal": x[i],
                "mutant": y[i],
                "removed": z[i],
                "mutant_among_active": y[i] / (x[i] + y[i]),
            }
            for i in (80, 90)
        },
    }


def run(root: Path, table: Path) -> None:
    """Keep the original rejection intact and store a separate diagnostic."""
    study.run(root, table, True)
    for arm in "ABC":
        original = root / f"{arm}-fit.json"
        save(
            root / f"{arm}-check-inputs.json",
            {
                "code": sha(Path(__file__)),
                "receipt": sha(root / f"{arm}-receipt.json"),
                "fit": sha(original),
            },
        )
        output = root / f"{arm}-check.json"
        if output.exists():
            continue
        reply = json.loads(
            (root / f"{arm}-response.json").read_bytes(),
            object_pairs_hook=study.api._unique,
        )
        candidate = reviewed(arm, reply)
        record = json.loads(original.read_text())
        if arm == "C":
            if record != {"failure": "ValueError"}:
                raise ValueError("Unexpected original status")
            record = study.fit(candidate, table)
        save(output, record | inspect(arm, record["result"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=study.ROOT / "construction")
    cli.add_argument("--table", type=Path, default=study.COUNTS)
    args = cli.parse_args()
    run(args.root, args.table)
