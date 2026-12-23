"""Private design and exact held-input solutions of the synthetic systems."""

from __future__ import annotations

import numpy as np

from .records import CLASSES

SEED = 832149761233700412
FAMILIES = ("reservoir", "feedback", "cascade", "adaptation")
GRIDS = (24, 32, 40, 48)
EVENTS = 16


def designs() -> list[dict]:
    """Fix the entire design independently of any constructor or observed errors."""
    rng = np.random.default_rng(SEED)
    blocks = [
        (family, setting, (label,), trial)
        for family in FAMILIES
        for setting in ("return", "weak", "persistent")
        for label in CLASSES
        for trial in range(3)
    ]
    for trial in range(6):
        family = FAMILIES[trial % len(FAMILIES)]
        blocks.extend(
            [
                (family, "tied" if trial < 3 else "silent", ("N", "C"), trial),
                (family, "proportional" if trial < 3 else "silent", ("N", "H"), trial),
                (family, "no_return", ("C", "H"), trial),
            ]
        )
    records = []
    for family, design, labels, trial in blocks:
        seed = int(rng.integers(2**62))
        # The three independent random streams cover designs, IDs and noise.
        g = np.random.default_rng(seed)
        records.append(
            {
                "family": family,
                "stratum": design,
                "repeat": trial,
                "time": np.linspace(0, 1, int(g.choice(GRIDS)) + 1).tolist(),
                "sd": float(g.uniform(0.027, 0.089)),
                "start": float(g.uniform(-1.3, 1.3)),
                "query": int(g.integers(2)),
                "rival_rate": float(g.uniform(3.0, 9.0)),
                "rate": float(g.uniform(5.0, 13.0)),
                "gain": float(g.choice([-1, 1]) * g.uniform(0.55, 1.30)),
                "step": float(g.choice([-1, 1]) * g.uniform(0.65, 1.25)),
                "signal_seed": int(g.integers(2**62)),
                "members": [
                    {
                        "label": label,
                        "name": rng.bytes(12).hex(),
                        "noise_seed": int(rng.integers(2**62)),
                    }
                    for label in labels
                ],
            }
        )
    return records


def commands(d: dict, rng: np.random.Generator) -> np.ndarray:
    """Randomized matched interventions with an independently changing companion."""
    n = len(d["time"]) - 1
    levels = np.zeros((EVENTS, 2, n + 1))
    index, kind = d["query"], d["stratum"]
    for i in range(0, EVENTS, 2):
        # Both members share the entire nuisance history, except in alias controls.
        rival = levels[i : i + 2, 1 - index]
        for left, right in ((1, n // 3), (n // 3, 2 * n // 3), (2 * n // 3, n + 1)):
            rival[:, left:right] = float(rng.uniform(-1.2, 1.2))
        start = int(rng.integers(2, n // 2))
        end = int(rng.integers(start + n // 8, n - n // 6))
        size = float(rng.choice([-1, 1]) * rng.uniform(0.6, 1.4))
        if kind == "weak":
            size *= 0.045
        if kind in ("persistent", "no_return"):
            end = n + 1
        if kind == "no_return":
            size = d["step"]
        if kind != "silent":
            levels[i + 1, index, start:end] = size
        if kind in ("tied", "proportional"):
            rival[:] = levels[i : i + 2, index] * (1 if kind == "tied" else 2)
    return levels[rng.permutation(EVENTS)]


def _law(d: dict, label: str, x: np.ndarray):
    """N never uses the query, even counterfactually under an aliased design."""
    u = x[:, d["query"]]
    v = x[:, 1 - d["query"]]
    mode = label
    if label == "N" and d["stratum"] in ("tied", "proportional"):
        mode = "C" if d["stratum"] == "tied" else "H"
        u = v if mode == "C" else v / 2
    elif label == "N":
        u = np.zeros_like(v)
    family = d["family"]
    if family == "reservoir":
        drive = u
    elif family == "feedback":
        drive = np.tanh(u * (1.4 + 0.32 * v))
    elif family == "cascade":
        drive = (u**2 / (0.5 + u**2)) * (1 + 0.3 * np.tanh(v))
    elif family == "adaptation":
        drive = np.tanh(u)
    else:
        raise ValueError("Unknown private family")
    return u, v, drive, mode


def response(d: dict, label: str, x: np.ndarray) -> np.ndarray:
    """Right endpoint readout uses the current input and the pre-switch state.

    Hidden variables start at zero. w is an exponential memory of v. The
    query-driven state r has a linear lag or the bounded nonlinear feedback
    r' = rate * (p - r) * (1 - 0.45 r). The second lag s is serial with r
    for the cascade or slower and parallel with r for adaptation.
    """
    if label not in CLASSES:
        raise ValueError("Unknown label")
    u, v, p, mode = _law(d, label, x)
    time = np.asarray(d["time"])
    w, r, s = np.zeros((3, len(x)))
    answer = np.empty_like(v, dtype=float)
    for j in range(len(time)):
        f = p[:, j]
        direct = f
        history = r
        if d["family"] == "feedback":
            multiplier = 1 + 0.25 * np.tanh(v[:, j])
            direct = f * multiplier
            history = (r + 0.17 * f) * multiplier
        elif d["family"] == "cascade":
            direct = f * (1 + 0.25 * w)
            history = s * (1 + 0.25 * w)
        elif d["family"] == "adaptation":
            history = r - 0.85 * s
        if mode == "H":
            effect = history
            if d["stratum"] == "no_return":
                # Before the step r=0, afterwards u=step. A return reveals history.
                effect = direct + (1 - u[:, j] / d["step"]) * r
        else:
            effect = direct
        answer[:, j] = d["start"] + 0.36 * v[:, j] + 0.54 * w + d["gain"] * effect
        if j == len(time) - 1:
            break
        dt = time[j + 1] - time[j]
        h = d["rate"] * dt
        w += (v[:, j] - w) * -np.expm1(-dt * d["rival_rate"])
        if d["family"] == "cascade":
            s = f + np.exp(-h) * (s - f + h * (r - f))
        if d["family"] == "adaptation":
            s += (f - s) * -np.expm1(-0.22 * h)
        if d["family"] == "feedback":
            # Exact Riccati flow. Since |r|,|f| <= 1 the denominator stays positive.
            decay = np.exp(-h * (1 - 0.45 * f))
            denominator = 1 - 0.45 * r + 0.45 * (r - f) * decay
            r = f + (r - f) * decay * (1 - 0.45 * f) / denominator
        else:
            r += (f - r) * -np.expm1(-h)
    return answer


def witness(d: dict, label: str) -> None:
    """Check class certificates on an independent pulse, never used for inference."""
    n = len(d["time"])
    x = np.zeros((2, 2, n))
    a, b = n // 5, n // 2
    x[1, d["query"], a:b] = d["step"]
    y = response(d, label, x)
    gap = np.abs(y[1] - y[0])
    if np.any(gap[:a]) or not np.all(np.isfinite(gap)):
        raise ValueError("Noncausal response")
    if label == "N":
        ok = not np.any(gap)
    elif label == "C":
        ok = max(gap[a:b]) > 1e-6 and not np.any(gap[b:])
    else:
        ok = max(gap[b:]) > 1e-6
    if not ok:
        raise ValueError("Invalid influence certificate")
