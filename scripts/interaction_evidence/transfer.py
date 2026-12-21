"""Generate a crossed suite of blind rate laws with separate schedule draws."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_worker as worker
from scripts.curve_families import grammar, parents, positive, prepare
from scripts.graph_release import locks

from . import evidence, messages, responses, stage

TRAIN = 35021
FRESH = 35022
SHIFTS = (0, 4, 8)
INNERS = ("X+Y", "X-Y", "X*Y/3", "X/(1+Y**2)")
OUTERS = ("sin({})", "tanh({})", "exp(-({})**2)")
N = len(INNERS) * len(OUTERS)


def formula(i: int) -> str:
    """Local evaluation key only. Never added to prompts or candidate menus."""
    if not 0 <= i < N:
        raise ValueError("Unexpected control index")
    a, b = divmod(i, len(INNERS))
    return OUTERS[a].format(INNERS[b])


def _extra(i: int, t: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Independent continuous-time convolution, without parsing a proposed formula."""
    p, w = np.polynomial.legendre.leggauss(16)
    q = (p + 1) / 2
    dt = np.diff(t)[:, None]

    def scale(a):
        return 3 * np.tanh(a[:-1, None] + np.diff(a)[:, None] * q)

    x, y = scale(u), scale(v)
    outer, inner = divmod(i, len(INNERS))
    z = (x + y, x - y, x * y / 3, x / (1 + y**2))[inner]
    extra = 0.7 * (np.sin(z), np.tanh(z), np.exp(-(z**2)) - 1)[outer]
    weight = 0.5 * dt * w * np.exp(-positive.RATE * dt * (1 - q))
    a = np.zeros_like(t)
    for j, delta in enumerate(np.sum(weight * extra, axis=1)):
        a[j + 1] = np.exp(-positive.RATE * dt[j, 0]) * a[j] + delta
    return a


def simulate(i: int, seed: int, n: int):
    """Share inputs and initial observations across systems, with independent events."""
    grammar.bind(grammar.compile_shape(formula(i)), 3, "u", "v")
    rows, affine = positive.simulate("linear", seed, n)
    for row in rows:
        t = np.array(row["time"])
        u, v = (np.array(row["inputs"][k]) for k in ("u", "v"))
        row["targets"]["y"] = (
            np.asarray(row["targets"]["y"]) + _extra(i, t, u, v)
        ).tolist()
    return rows, affine


def training(i: int) -> dict:
    """Refit the common affine parent and expose only its two available inputs."""
    rows, a = simulate(i, TRAIN, 10)
    case = positive.make("linear")["case"]
    case["rows"] = rows
    y = np.concatenate([r["targets"]["y"] for r in rows])
    coef = np.linalg.lstsq(a, y, rcond=None)[0]
    case["spec"]["formula"]["parameters"] = dict(zip("abc", coef.tolist(), strict=True))
    slots, patterns, meta = parents.samples(case)
    slots.pop(case["target"])
    patterns["source_bins"].pop(case["target"])
    case["drivers"] = list(case["contract"]["external_inputs"])
    meta["source_count"] = len(slots)
    return {
        "case": case,
        "slots": slots,
        "patterns": patterns,
        "scale": float(np.std(y)),
        **meta,
    }


def paired(round_id: int, i: int) -> dict:
    """Each case has the same seed in its two treatments, changing between rounds."""
    if not (0 <= round_id < len(SHIFTS) and 0 <= i < N):
        raise ValueError("Unexpected sampling block")
    seed = (i + SHIFTS[round_id]) % N
    a, b = ("p", "e") if (i + round_id) % 2 else ("e", "p")
    return {"catalog": f"{a}{seed:02d}", "surface": f"{b}{seed:02d}"}


def _case(i: int) -> dict:
    box = training(i)
    return {
        "training": content_hash(box),
        "packet": prepare.request(box["case"], box["patterns"]),
        "evidence": evidence.describe(responses.terminal(box)),
    }


def identity():
    return {
        "stage": stage.identity(),
        "generator": content_hash(Path(__file__).read_text()),
    }


def freeze(root: Path) -> dict:
    """Freeze all training cases without loading any fresh schedules or proposals."""
    code = identity()
    pin = locks.pin(root, {"n": N, "seed": TRAIN, "offsets": SHIFTS}, code)
    frozen = [
        locks.stage(root, f"case-{i:02d}", pin, partial(_case, i)) for i in range(N)
    ]
    output = {}
    for j in range(len(SHIFTS)):
        tasks, requests = {}, {}
        for i, item in enumerate(frozen):
            for arm, label in paired(j, i).items():
                tasks[label] = {
                    "case": i,
                    "label": label,
                    "arm": arm,
                    "training": item["training"],
                }
                requests[label] = messages.extend(item["packet"], item["evidence"], arm)
        folder = root / f"round-{j}"
        with _lock(folder):
            step = locks.pin(folder, {"plan": pin, "round": j}, code)
            index = stage.pin_batch(folder, step, tasks, requests, worker.SAMPLING)
            output[j] = index["artifact_sha256"]
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    root = cli.parse_args().root
    with _lock(root):
        print(freeze(root))
