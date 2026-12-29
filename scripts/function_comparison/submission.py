"""Offline forecast from a published fit, with a second numerical integration."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from autoformalism.benchmarks.audited_release import read_seal
from scripts.feedback_paths import graph, integrate
from scripts.formal_evaluation import identity as ids
from scripts.independent_verifier import training
from scripts.joint_construction import deploy
from scripts.model_discovery import forecast, inputs
from scripts.process_evidence import coordinates

BOUND = 0.001
FORMAT = "expansion-forecast-1"
KIND = "selected-discovery-equation-v1"


def compact(record: dict, *, eligible: bool = True) -> dict:
    """Keep just the chosen equation, scales and ancestry. No other options or text."""
    label = record["primary"]
    fit = None
    name = None
    if label and eligible:
        decision = record["strategies"][label]
        name = decision["forecast"]
        fit = decision["selected"][name]["fit"]
        if fit["result"]["issues"]:
            raise ValueError("Cannot export a failed selection")
    return {
        "kind": KIND,
        "source": record[ids.DIGEST],
        "packet": record["packet"],
        "training": record["inputs"]["training"],
        "settings": record["settings"],
        "selection": name,
        "fit": fit,
        "eligible": eligible,
        "fit_digest": ids.content_hash(fit) if fit is not None else None,
    }


def _steps(
    rate, state: np.ndarray, delta: np.ndarray, left: np.ndarray, right: np.ndarray
):
    """Restart the independent solver at each forcing knot. Use solver time units."""
    out = []
    for h, u, v in zip(delta, left.T, right.T, strict=True):
        if not h > 0:
            raise ValueError("Nonpositive interval")

        def step(t, x, h=h, u=u, v=v):
            return rate(x, u + (v - u) * (t / h))

        solved = solve_ivp(
            step, (0.0, h), state, method="DOP853", rtol=1e-10, atol=1e-12
        )
        if not solved.success or not np.isfinite(solved.y).all():
            raise ArithmeticError("Independent integration failed")
        state = solved.y[:, -1]
        out.append(state)
    return np.array(out).T


def comparison(brief, spec: dict, q: dict) -> np.ndarray:
    """Re-evaluate both readouts and ordinary states without the fitted RK kernel."""
    mesh = integrate.Mesh.build(brief, spec["settings"], [q])
    data = mesh.batch
    fit = spec["fit"]
    option = fit["option"]
    theta = np.asarray(fit["result"]["theta"], float)
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        if "readout" in option:
            link = coordinates.Link.restore(brief, option["readout"])
            p = link.check(theta)
            i = brief.u.index(link.source)
            y0, u0 = data.initials[0, 0], data.left[i, 0]

            def read(x, u):
                return link.read(x[0], u[i], y0, u0, p)

            def balance(x, u):
                return np.atleast_1d(link.rate(read(x, u), p))

            path = _steps(balance, np.zeros(1), data.delta, data.left, data.right)
            return read(path, data.right)[None, :] * mesh.unit[:, None]
        f = integrate.Field.build(brief, graph.restore(brief, option["model"]))

        def derivative(x, u):
            return np.asarray(f.rhs(x, u, theta)).reshape(-1)

        initial = data.args(len(f.states))[0][:, 0]
        path = _steps(derivative, initial, data.delta, data.left, data.right)
    return path[: len(mesh.unit)] * mesh.unit[:, None]


def checked(brief, spec: dict, q: dict) -> tuple[dict, dict]:
    """Use the selected forecast unchanged or explicitly fail this entire event."""

    def fail(reason, discrepancy=None):
        event = {
            "time": q["time"],
            "targets": deploy.constant(q, brief),
            "fallback": True,
        }
        return event, {"issues": reason, "max_sd": discrepancy}

    if spec["fit"] is None:
        return fail(["no eligible training fit"])
    fit = spec["fit"]
    record = {
        "primary": "chosen",
        "settings": spec["settings"],
        "strategies": {
            "chosen": {
                "forecast": "fixed",
                "selected": {"fixed": {"fit": fit, "endorsed": False}},
            }
        },
    }
    try:
        out = forecast.answer(brief, record, q, "chosen")
        if out["issues"]:
            return fail(out["issues"])
        repeat = comparison(brief, spec, q)
        names = brief.task.names("targets")
        sd = np.array([spec["settings"]["sd"][y] for y in names])
        value = np.array([out["curve"]["targets"][y][1:] for y in names])
        if (
            repeat.shape != value.shape
            or not np.isfinite(repeat).all()
            or not np.all(sd > 0)
        ):
            raise ArithmeticError("Missing reference samples")
        error = float(np.max(np.abs(repeat - value) / sd[:, None]))
        if not np.isfinite(error):
            raise ArithmeticError("Nonfinite comparison")
        if error > BOUND:
            return fail(["accuracy check failed"], error)
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        return fail(["integration_" + type(exc).__name__])
    return out["curve"], {"issues": [], "max_sd": error}


def export(
    packet: Path, base: Path, digest: str, folder: Path, *, eligible: bool = True
) -> str:
    """Derive the portable fit from the exact authenticated policy result."""
    _, record = forecast.model(packet, base, digest)
    data = compact(record, eligible=eligible)
    key = ids.content_hash(data)
    return ids.write(folder / (key + ".json"), data)[ids.DIGEST]


def write_once(path: Path, doc: dict, verify: bool) -> None:
    text = json.dumps(doc, sort_keys=True, allow_nan=False) + "\n"
    if not verify and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            f.write(text)
    if path.is_symlink() or path.read_bytes() != text.encode():
        raise ValueError("Changed submission")


def run(
    handout: Path,
    models: Path,
    entry: str,
    packet: str,
    digest: str,
    output: Path,
    *,
    verify: bool = False,
) -> dict:
    """Read only the named public packet, request and compact fixed model."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", entry) or not re.fullmatch(
        r"packet_[0-9a-f]{16}", packet
    ):
        raise ValueError("Invalid name")
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid model digest")
    spec = ids.read(models / (digest + ".json"), digest)
    src = handout / "packets" / packet
    if any(output.resolve().is_relative_to(d.resolve()) for d in [handout, models]):
        raise ValueError("Separate submissions from public inputs")
    if (
        spec["packet"] != packet
        or spec["training"] != inputs.files(src)
        or spec["kind"] != KIND
        or (
            spec["fit"] is not None
            and (
                not spec["eligible"]
                or ids.content_hash(spec["fit"]) != spec["fit_digest"]
            )
        )
    ):
        raise ValueError("Different model or training packet")
    t = training.receive(src)
    request = read_seal(handout / "requests" / (packet + ".json"))
    schedules = forecast.validate(t.brief, packet, request)
    if any(
        r["slot"] != ids.content_hash([packet, i, r["schedule"]])
        for i, r in enumerate(request["batch"])
    ):
        raise ValueError("Unexpected slot order")
    events, audits = {}, {}
    for key in sorted(schedules, reverse=verify):
        events[key], audits[key] = checked(t.brief, spec, schedules[key])
    document = {"format": FORMAT, "method": entry, "packet": packet, "events": events}
    path = output / entry / (packet + ".json")
    write_once(path, document, verify)
    return {
        "model": digest,
        "entry": entry,
        "packet": packet,
        "sha256": ids.sha(path),
        "audit": audits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("handout", "models", "roster", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--entry", required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with args.roster.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["entry"] == args.entry]
    if not rows or len({r["packet"] for r in rows}) != len(rows):
        parser.error("Absent or duplicate entry")
    for r in rows:
        result = run(
            args.handout,
            args.models,
            args.entry,
            r["packet"],
            r["sha256"],
            args.output,
            verify=args.verify,
        )
        print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
