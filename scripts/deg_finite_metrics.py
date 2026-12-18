"""Score the fixed D2 projection and the previous ODE against the same cohorts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts import deg_finite_study as study
from scripts import deg_reduction as ode
from scripts import deg_simulation as sim

D_LOCK = "623a326126bd794d14839bb144bc1a53933a8c894cfeb4dc7579bb51e6d8d3f5"
D_FOUNDER = "2e076856aff8b74be7af3c0039b7096a85e1045d88814cda9e0184e78048ff7a"


def early(y: np.ndarray) -> dict:
    """Report local structure for the first threshold in the baseline schedule."""
    peak = int(np.argmax(y[:16, 0]))
    trough = int(np.argmin(y[15:46, 0])) + 15
    return {"peak": [peak, y[peak, 0]], "trough": [trough, y[trough, 0]]}


def errors(ref: np.ndarray, pred: np.ndarray, old: np.ndarray) -> dict:
    """Quantify discrepancy, sampling error and excess squared error on fractions."""
    if ref.shape[1] < 2 or pred.shape[1] < 2:
        raise ValueError("At least two reference and simulated histories needed")
    summary = study.compare(ref, pred)
    change = pred.mean(axis=1) - ref.mean(axis=1)
    variance = np.mean(
        ref.var(axis=1, ddof=1) / ref.shape[1]
        + pred.var(axis=1, ddof=1) / pred.shape[1]
    )
    # Inverting nested fractions gives total variation over 0,1,2,3,4+.
    dist = np.diff(change, axis=-1, prepend=0.0, append=0.0)
    return summary | {
        "sampling_rms": np.sqrt(variance),
        "mse_less_sampling": summary["mean_rmse"] ** 2 - variance,
        "mean_total_variation": np.mean(np.abs(dist).sum(axis=-1)) / 2,
        "max_absolute_error": np.max(np.abs(change)),
        "ode_rmse": float(ode.rmse(old - ref.mean(axis=1))),
    }


def contrast(y: np.ndarray, tag: str) -> dict:
    """Whole-history resampling for a timing contrast between two settings."""
    if tag not in ("shift", "large"):
        raise ValueError("Unknown perturbation")
    a, b = y
    j = 0 if tag == "shift" else 3
    rng = np.random.default_rng(314159 + y.shape[1])

    def event(panel):
        reached = panel >= 0.1
        return np.where(reached.any(axis=-1), reached.argmax(axis=-1), np.nan)

    def resample(histories):
        n = len(histories)
        w = rng.multinomial(n, np.full(n, 1 / n), size=5000)
        return np.einsum("ij,jk->ik", w, histories[:, :, j]) / n

    u = resample(a)
    v = resample(b)
    lag = event(v) - event(u)
    mask = np.isfinite(lag)
    bounds = [0.025, 0.975]
    return {
        "mean_fraction_change": np.mean(b[:, :, j] - a[:, :, j]),
        "fraction_interval": np.quantile((v - u).mean(axis=1), bounds).tolist(),
        "n_without_both_events": int((~mask).sum()),
        "delay_interval": np.quantile(lag[mask], bounds, method="inverted_cdf").tolist()
        if mask.any()
        else None,
    }


def score(split: str, ref: np.ndarray, pred: np.ndarray, old_fit: dict) -> dict:
    """Compare class moments and timing at all 101 annual censuses."""
    models = study.SETTINGS[split]
    old = ode.forecast(models, old_fit)
    result = errors(ref, pred, old)
    result["scenarios"] = scenarios = {}
    for index, model in enumerate(models):
        i = slice(index, index + 1)
        r = ref[index].mean(axis=0)
        p = pred[index].mean(axis=0)
        row = errors(ref[i], pred[i], old[i])
        row.update(
            t10_reference=ode.timing(r),
            t10_projected=ode.timing(p),
            t10_ode=ode.timing(old[index]),
            final_reference=r[-1].tolist(),
            final_projected=p[-1].tolist(),
        )
        if model.name == "shift50":
            row["early"] = [early(v) for v in (r, p, old[index])]
        scenarios[model.name] = row
    labels = [m.name for m in models]
    if split == "test":
        result["capacity"] = comparison(ref, pred, labels, "shift50", "large", "large")
    a, b = ("mid40", "mid60") if split == "fresh" else ("shift50", "shift70")
    result["shift"] = comparison(ref, pred, labels, a, b, "shift")
    return result


def comparison(
    ref: np.ndarray, pred: np.ndarray, labels: list[str], a: str, b: str, tag: str
) -> dict:
    pair = [labels.index(a), labels.index(b)]
    return {
        "reference": contrast(ref[pair], tag),
        "prediction": contrast(pred[pair], tag),
    }


def run(root: Path) -> dict:
    """Reverify prior and current archives. Save one small, deterministic summary."""
    lock = study.select(root, test=True)
    if study.digest(sim.ROOT / "locked.json") != D_LOCK or (
        study.digest(sim.ROOT / "extinction.json") != D_FOUNDER
    ):
        raise ValueError("Unexpected D baseline")
    d = json.loads((sim.ROOT / "locked.json").read_text())
    old = d["models"][d["winner"]]
    summary = {
        "projection": lock["winner"],
        "ode": old,
        "metrics_sha256": study.digest(Path(__file__)),
        "d2_lock": study.digest(root / "locked.json"),
    }
    for split in ("test", "fresh", "founder"):
        study.evaluate(root, lock, split)
        settings = study.SETTINGS[split]
        with np.load(root / f"{split}.npz", allow_pickle=False) as data:
            if split == "founder":
                summary["founder"] = ode.extinction(data, settings)
                summary["founder_reference"] = json.loads(
                    (sim.ROOT / "extinction.json").read_text()
                )
                continue
            pred = ode.fractions(data, settings)
        if split == "test":
            ref = study.original("test")
        else:
            ref = ode.fractions(study.reference(root), settings)
            summary["reference_sha256"] = study.digest(root / "reference/fresh.csv")
        summary[split] = score(split, ref, pred, old)
    sim.lock(root / "metrics.json", summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=study.ROOT)
    results = run(cli.parse_args().root)
    for split in ("test", "fresh"):
        print(split, results[split]["mean_rmse"], results[split]["ode_rmse"])
