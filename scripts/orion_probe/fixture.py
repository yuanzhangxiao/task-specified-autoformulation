"""Generate public training events and input-only requests. No future outputs."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from math import tanh
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release

PROMPT = (
    "A controller receives a command and returns a measured signal. Build a "
    "compact continuous-time model that can predict the signal for a new "
    "command.\n"
    "\n"
    "Required mechanism:\n"
    "- Explain how memory of the command, persistent coupling and nonlinear "
    "feedback jointly produce the measured output.\n"
    "\n"
    "Target channels:\n"
    "- reading(t): measured signal, which can take either sign\n"
    "\n"
    "Declared external inputs:\n"
    "- control(t): imposed command, which can take either sign\n"
    "\n"
    "Supplied auxiliaries:\n"
    "- none\n"
    "\n"
    "Every run uses the same hidden preparation. The initial output is "
    "measured separately for each run. Use piecewise-linear interpolation "
    "between command samples. Predict the entire response from that start "
    "and the supplied command.\n"
)

# Each entry specifies the measured start followed by (sample, drive) corners.
TRAIN = (
    (-0.16, ((0, 0), (12, 0), (19, 0.72), (200, 0.72))),
    (0.07, ((0, 0), (28, -0.83), (200, -0.83))),
    (0.18, ((0, 0), (9, 0), (13, 1), (34, 1), (39, 0), (200, 0))),
    (-0.02, ((0, 0), (40, 0), (44, -0.93), (89, -0.93), (97, 0), (200, 0))),
    (0.12, ((0, 0), (25, 0.47), (72, 0.47), (96, -0.58), (200, -0.58))),
    (-0.22, ((0, 0), (37, -0.68), (97, -0.68), (110, 0.63), (200, 0.63))),
    (0.03, ((0, 0), (44, 0.91), (71, 0), (114, -1), (152, 0.21), (200, 0.21))),
    (
        -0.09,
        (
            (0, 0),
            (8, 0),
            (14, -0.52),
            (31, -0.52),
            (40, 0),
            (94, 0),
            (102, 0.8),
            (132, 0.8),
            (143, 0),
            (200, 0),
        ),
    ),
)
REQUESTS = (
    (0.10, ((0, 0), (17, 0), (21, -0.76), (44, -0.76), (51, 0), (200, 0))),
    (-0.11, ((0, 0), (33, 0.54), (200, 0.54))),
    (
        0.01,
        (
            (0, 0),
            (26, 0.88),
            (62, 0.88),
            (70, -0.7),
            (141, -0.7),
            (162, 0.22),
            (200, 0.22),
        ),
    ),
    (
        -0.19,
        (
            (0, 0),
            (46, -0.9),
            (80, 0.38),
            (97, 0.38),
            (121, -0.33),
            (154, 0.69),
            (200, 0.69),
        ),
    ),
)


def request(spec) -> dict:
    initial, knots = spec
    positions, levels = zip(*knots, strict=True)
    return {
        "initial": {"reading": initial},
        "time": (np.arange(201) / 10).tolist(),
        "inputs": {"control": np.interp(np.arange(201), positions, levels).tolist()},
        "auxiliaries": {},
        "covariates": {},
    }


def field(state, u):
    """A filtered drive and three dissipative stages with net negative feedback."""
    memory, first, second, reading = state
    return (
        0.62 * (u - memory),
        -first - tanh(15 * reading) + 0.38 * memory + 0.14 * (u - memory),
        first - second,
        second - reading,
    )


def integrate(spec, *, method="DOP853") -> list[float]:
    """Respect every command corner and retain all state components across it."""
    start, knots = spec
    t = np.asarray(request(spec)["time"])
    states = np.empty((len(t), 4))
    states[0] = [0.0, 0.37, -0.21, start]
    for (i, x), (j, y) in itertools.pairwise(knots):

        def rhs(s, z, a=t[i], v=x, slope=(y - x) / (t[j] - t[i])):
            return field(z, v + slope * (s - a))

        result = solve_ivp(
            rhs,
            (t[i], t[j]),
            states[i],
            method=method,
            t_eval=t[i + 1 : j + 1],
            rtol=1e-11,
            atol=1e-13,
            max_step=0.1,
        )
        if not result.success or not np.isfinite(result.y).all():
            raise ArithmeticError("Unresolved reference integration")
        states[i + 1 : j + 1] = result.y.T
    return states[:, -1].tolist()


def _training():
    rows = []
    for i, spec in enumerate(TRAIN):
        row = request(spec)
        del row["initial"]
        rows.append(
            row
            | {
                "trajectory_id": f"train_{i:03d}",
                "targets": {"reading": integrate(spec)},
            }
        )
    return {"name": "train", "rows": rows}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity():
    return {"generator": sha(Path(__file__)), "protocol": "signed-loop-probe-1"}


def _documents(training: dict):
    return {
        "public/proposer_prompt.txt": PROMPT,
        "public/train.json": _text(training),
        "requests.json": _text([request(r) for r in REQUESTS]),
    }


def _text(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n"


def check(root: Path):
    """Authenticate bytes, content and input-only request ordering on every read."""
    manifest = sealed_read(root / "manifest.json")
    plan = sealed_read(root / "plan.json")
    if (
        plan["code"] != identity()
        or manifest["plan"] != plan["artifact_sha256"]
        or plan["config"] != locks.plain({"training": TRAIN, "schedules": REQUESTS})
    ):
        raise ValueError("Changed generator or schedules")
    if set(manifest["files"]) != {
        "public/train.json",
        "public/proposer_prompt.txt",
        "requests.json",
    }:
        raise ValueError("Incomplete input set")
    if any(sha(root / k) != v for k, v in manifest["files"].items()):
        raise ValueError("Public content changed")
    text, rows = release.packet(root / "public")
    req = release.read_json(root / "requests.json")
    if (
        text != PROMPT
        or len(rows) != len(TRAIN)
        or req != [request(r) for r in REQUESTS]
        or content_hash([text, rows]) != manifest["public"]
        or content_hash(req) != manifest["requests"]
    ):
        raise ValueError("Different input payload")
    return manifest, rows, req


def prepare(root: Path):
    with _lock(root):
        pin = locks.pin(root, {"training": TRAIN, "schedules": REQUESTS}, identity())
        if not (root / "manifest.json").exists():
            data = locks.stage(root, "training", pin, _training)
            docs = _documents(data)
            for k, text in docs.items():
                p = root / k
                p.parent.mkdir(exist_ok=True, parents=True)
                if p.exists() and p.read_bytes() != text.encode():
                    raise ValueError("Conflicting input file")
                if not p.exists():
                    temporary = p.with_suffix(".part")
                    temporary.write_bytes(text.encode())
                    temporary.replace(p)
            sealed_write(
                root / "manifest.json",
                {
                    "plan": pin,
                    "files": {k: sha(root / k) for k in docs},
                    "public": content_hash([PROMPT, data["rows"]]),
                    "requests": content_hash([request(r) for r in REQUESTS]),
                },
            )
        return check(root)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(prepare(parser.parse_args().root))
