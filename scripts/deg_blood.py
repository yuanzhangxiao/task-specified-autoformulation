"""Fit marker competition on donor-separated data, then stress-test an AML link."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit, logit, wrightomega

from scripts.deg_proposals import FIELDS, ROOT, proposals
from scripts.deg_slates import slates

SOURCE = (
    "https://seer.cancer.gov/archive/csr/1975_2017/"
    "browse_csr.php?pageSEL=sect_13_table.13&sectionSEL=13"
)
SNAPSHOT = "e1f281a34216808db3f4cce1dc81a837301f89ef1f20fd135c715cc07bcc41e2"
GROUPS = ["DNMT3A", "TET2", "other"]
GENES = {name: i for i, name in enumerate(GROUPS)}
STRUCTURE = ["competition", "strata", "age"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, data: dict) -> None:
    """Freeze deterministic receipts atomically; never overwrite divergent results."""
    payload = (
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Conflicting run at {path}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    stage = path.with_suffix(f".{os.getpid()}.tmp")
    stage.write_bytes(payload)
    stage.replace(path)


def read(root: Path, split: str) -> pd.DataFrame:
    """Require the exact locally reconstructed evidence snapshot."""
    path = root / "evidence" / f"{split}.csv"
    if sha(path) != json.loads((path.parent / "sha256.json").read_text())[path.name]:
        raise ValueError("Evidence checksum mismatch")
    return pd.read_csv(path)


def panel(df: pd.DataFrame) -> pd.DataFrame:
    """Use only first-visit marker eligibility, retaining zeros at subsequent visits."""
    if not df.vaf.between(0, 1).all() or not df.age.between(0, 125).all():
        raise ValueError("Unexpected marker range")
    group = df.sort_values("age").groupby("clone_id")
    if (
        df.duplicated(["clone_id", "age"]).any()
        or (group[["person_id", "gene"]].nunique() != 1).any().any()
    ):
        raise ValueError("Inconsistent trajectory")
    frame = df.join(
        group.first()[["age", "vaf"]].rename(
            columns={"age": "start", "vaf": "initial"}
        ),
        on="clone_id",
    )
    frame = frame[
        (frame.start >= 55)
        & (frame.age > frame.start)
        & (frame.initial >= 0.002)
        & (frame.initial < 0.5)
    ].copy()
    if frame.empty:
        raise ValueError("No follow-up for eligible markers")
    frame["group"] = frame.gene.map(GENES).fillna(2).astype(int)
    frame["weight"] = 1 / frame.groupby("person_id").age.transform("size")
    return frame


def integral(age: np.ndarray, basis: str) -> np.ndarray:
    """Age-effect primitives in years, with sigmoid midpoint 75 and width 10."""
    if basis == "constant":
        return np.zeros_like(age)
    if basis == "linear":
        return (age - 75) ** 2 / 40
    if basis == "sigmoid":
        return 10 * np.logaddexp(0, (age - 75) / 10)
    if basis == "quadratic":
        return (age - 55) ** 3 / 1200
    raise ValueError("Unknown age law")


def predict(
    spec: dict,
    x: np.ndarray,
    p: np.ndarray,
    gene: np.ndarray,
    start: np.ndarray,
    age: np.ndarray,
) -> np.ndarray:
    """Exact flow of p' = (b_gene + c f(age)) p (1-p)^q."""
    if not np.all((p > 0) & (p < 1)) or np.any(age < start):
        raise ValueError("Invalid initial condition or clock")
    slope = x[gene] if spec["strata"] == "gene" else x[0]
    change = slope * (age - start)
    if spec["age"] != "constant":
        change = change + x[-1] * (
            integral(age, spec["age"]) - integral(start, spec["age"])
        )
    if spec["competition"] == "pairwise":
        return expit(logit(p) + change)
    if spec["competition"] == "crowded":
        # For z = p/(1-p), log(z)+z has derivative equal to selection.
        z = wrightomega(logit(p) + p / (1 - p) + change)
        return z / (1 + z)
    raise ValueError("Unknown competition rule")


def forecasts(frame: pd.DataFrame, spec: dict, x: np.ndarray) -> np.ndarray:
    """Diploid single-copy approximation for a tracked autosomal variant."""
    return 0.5 * predict(
        spec,
        x,
        2 * frame.initial.to_numpy(),
        frame.group.to_numpy(),
        frame.start.to_numpy(),
        frame.age.to_numpy(),
    )


def losses(frame: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    """Log-scale errors with an offset for observed zero alternative reads."""
    return np.log(pred + 0.001) - np.log(frame.vaf.to_numpy() + 0.001)


def score(frame: pd.DataFrame, pred: np.ndarray) -> tuple[dict, np.ndarray]:
    """Average within donor first so donors with many markers do not dominate."""

    def means(values):
        return pd.Series(values, index=frame.person_id).groupby(level=0).mean()

    square = means(losses(frame, pred) ** 2)
    return {
        "donors": len(square),
        "markers": frame.clone_id.nunique(),
        "visits": len(frame),
        "rmslog": np.sqrt(square.mean()),
        "mae_vaf_pp": 100 * means(abs(frame.vaf.to_numpy() - pred)).mean(),
    }, square.to_numpy()


def key(spec: dict) -> str:
    return "-".join(spec[k] for k in STRUCTURE)


def fit(train: pd.DataFrame, validation: pd.DataFrame, spec: dict) -> dict:
    """Bound annual signed effects, estimating parameters on training donors only."""
    size = 3 if spec["strata"] == "gene" else 1
    init = [0.05] * size + ([0.0] if spec["age"] != "constant" else [])

    def residual(x):
        return losses(train, forecasts(train, spec, x)) * np.sqrt(
            train.weight.to_numpy()
        )

    res = least_squares(residual, init, bounds=(-1.0, 1.0), max_nfev=300)
    if not res.success:
        raise ArithmeticError(res.message)
    return {
        "spec": spec,
        "x": res.x.tolist(),
        "train": score(train, forecasts(train, spec, res.x))[0],
        "validation": score(validation, forecasts(validation, spec, res.x))[0],
    }


def stage(root: Path) -> dict:
    """Fit all structural controls once without accessing test measurements."""
    out = root / "blood"
    train, valid = (read(root, split) for split in ("train", "validation"))
    if set(train.person_id) & set(valid.person_id):
        raise ValueError("Overlapping participants")
    save(
        out / "inputs.json",
        {
            "code": sha(Path(__file__)),
            **{
                fold: sha(root / "evidence" / f"{fold}.csv")
                for fold in ("train", "validation")
            },
        },
    )
    train, valid = panel(train), panel(valid)
    fits = {}
    for values in itertools.product(*(FIELDS["A"][k] for k in STRUCTURE)):
        spec = dict(zip(STRUCTURE, values, strict=True))
        path = out / "models" / f"{key(spec)}.json"
        if not path.exists():
            save(path, fit(train, valid, spec))
        fits[key(spec)] = json.loads(path.read_text())
    return fits


def lock(root: Path, fits: dict, provider: str) -> dict:
    """Lock the paired LLM portfolios and the exhaustive controls before testing."""
    packet = (
        slates(root / "slates") if provider == "codex" else proposals(root / "batch")
    )
    candidates = {arm: packet["models"][arm] for arm in "AB"}
    for arm in ["fixed", "varying"]:
        candidates[arm] = {
            name: f["spec"] | {"progression": 1}
            for name, f in fits.items()
            if (f["spec"]["age"] == "constant") == (arm == "fixed")
        }
    winners = {}
    for arm, models in candidates.items():
        if not models:
            continue
        label = min(
            models,
            key=lambda k: (
                fits[key(models[k])]["validation"]["rmslog"],
                models[k]["progression"],
                k,
            ),
        )
        winners[arm] = {"label": label, **models[label]}
        if arm in ("A", "B"):
            first = min(models)
            winners[arm + "_first"] = {"label": first, **models[first]}
    frozen = {
        "audit": packet["audit"],
        "models": fits,
        "candidates": candidates,
        "winners": winners,
    }
    save(root / "blood" / provider / "locked.json", frozen)
    return frozen


def aml(path: Path) -> np.ndarray:
    """Read the all-races, both-sexes AML column only, never the CML panel."""
    if sha(path) != SNAPSHOT:
        raise ValueError("Unexpected AML source")
    table = path.read_text().split('<table id="table2"')[1].split("</table>")[0]
    rows = re.findall(
        r'<th id="(h_t_1_r_\d+_0)"[^>]*>([^<]*)</th>\s*'
        r'<td\s+headers="\1 h_t_1_c_0_2 h_t_1_c_1_2 "\s*>([\d.]+)</td>',
        table,
    )
    if [r[1] for r in rows[-7:]] != [f"{a}-{a + 4}" for a in range(55, 85, 5)] + [
        "85+"
    ]:
        raise ValueError("Missing AML age bands")
    return np.array([float(row[2]) for row in rows[-7:]])


def stress(
    spec: dict, x: np.ndarray, rates: np.ndarray, mix: np.ndarray, initial: float
) -> dict:
    """Hypothetical equal initial clone sizes, age 55. Estimate only a scale."""
    # Average over fixed gene weights and uniform exposure within each age group.
    ages = np.arange(55, 95, 0.05) + 0.025
    p = predict(spec, x, np.array(initial), np.arange(3)[:, None], np.array(55.0), ages)
    annual = np.broadcast_to(p, (3, len(ages))) ** spec["progression"]
    curve = (mix @ annual).reshape(8, 100).mean(axis=1)
    curve = np.r_[curve[:6], curve[6:].mean()]
    scale = rates[:4].sum() / curve[:4].sum()
    return {
        "predicted": (curve * scale).tolist(),
        "mape_75plus": 100 * np.mean(abs(curve[4:] * scale / rates[4:] - 1)),
    }


def contrasts(scores: dict[str, np.ndarray]) -> dict:
    """Paired differences in donor-weighted RMS log error, conditional on fits."""
    n = len(scores["fixed"])
    samples = np.random.default_rng(211).integers(n, size=(5000, n))
    results = {}
    for a, b in [
        ("B", "A"),
        ("B_first", "A_first"),
        ("A", "carry"),
        ("varying", "fixed"),
        ("fixed", "carry"),
        ("varying", "carry"),
    ]:
        if a not in scores or b not in scores:
            continue
        diff = np.sqrt(scores[a][samples].mean(axis=1)) - np.sqrt(
            scores[b][samples].mean(axis=1)
        )
        results[f"{a}-{b}"] = {
            "difference": np.sqrt(scores[a].mean()) - np.sqrt(scores[b].mean()),
            "interval": np.quantile(diff, [0.025, 0.975]).tolist(),
        }
    return results


def evaluate(root: Path, provider: str, frozen: dict) -> dict:
    """Test only immutable choices. Cache scores without feeding them back."""
    folder = root / "blood" / provider
    stamp = {
        "lock": sha(folder / "locked.json"),
        "aml": sha(root / "aml.html"),
        "panel": sha(root / "evidence/test.csv"),
    }
    if json.loads((folder / "locked.json").read_text()) != frozen:
        raise ValueError("Model drift")
    save(folder / "score-inputs.json", stamp)
    path = folder / "test.json"
    if path.exists():
        return json.loads(path.read_text())
    train, valid, test = [read(root, part) for part in ("train", "validation", "test")]
    if set(test.person_id) & (set(train.person_id) | set(valid.person_id)):
        raise ValueError("Donor leakage")
    frame = panel(test)
    sizes = np.bincount(panel(train).drop_duplicates("clone_id").group, minlength=3)
    mix = sizes / sizes.sum()
    rates = aml(root / "aml.html")
    baseline, errors = score(frame, frame.initial.to_numpy())
    summary = {"carry": baseline}
    losses_by_donor = {"carry": errors}
    for arm, spec in frozen["winners"].items():
        x = np.array(frozen["models"][key(spec)]["x"])
        pred = forecasts(frame, spec, x)
        metrics, losses_by_donor[arm] = score(frame, pred)
        summary[arm] = {
            **metrics,
            "ages80plus": score(frame.loc[frame.age >= 80], pred[frame.age >= 80])[0]
            if (frame.age >= 80).any()
            else None,
            "aml": {
                str(p): stress(spec, x, rates, mix, p) for p in [0.005, 0.01, 0.05]
            },
        }
    results = {
        "test": summary,
        "aml_observed": rates.tolist(),
        "mix": mix.tolist(),
        "contrasts": contrasts(losses_by_donor),
    }
    save(path, results)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=["fit", "lock", "test"])
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--provider", choices=["codex", "aces"], default="codex")
    args = cli.parse_args()
    lockfile = args.root / "blood" / args.provider / "locked.json"
    if args.phase == "test" and not lockfile.exists():
        cli.error("Freeze selection first")
    fits = stage(args.root)
    if args.phase != "fit":
        frozen = lock(args.root, fits, args.provider)
        print(json.dumps(frozen["winners"], indent=2))
        if args.phase == "test":
            print(json.dumps(evaluate(args.root, args.provider, frozen), indent=2))
