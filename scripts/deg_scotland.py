"""Pin a separate Scottish diagnostic series with distinct 85-89 and 90+ groups."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.deg_blood import save, sha
from scripts.deg_external import ROOT

URL = (
    "https://www.opendata.nhs.scot/dataset/c2c59eb1-3aff-48d2-9e9c-60ca8605431d/"
    "resource/0b163930-94e7-4ecd-9c8a-ba252dc1011c/download/"
    "opendata_inc2024comb_scotland.csv"
)
DIGEST = "d652d27df5db5ebda2cf4dd689e53a7110426588a45799557bcbeeb26a90a699"
SEXES = ["All", "Male", "Females"]
GROUPS = ["Under5", *(f"{i}To{i + 4}" for i in range(5, 90, 5)), "90AndOver"]
DEFINITION = "C00-C97, excluding C44"


def source(root: Path, download: bool) -> Path:
    """Require the publicly released national 2020-2024 summary CSV."""
    path = root / "scotland.csv"
    if not path.exists() and download:
        root.mkdir(parents=True, exist_ok=True)
        payload = subprocess.run(
            ["curl", "-fLsS", "--max-time", "45", URL],
            check=True,
            stdout=subprocess.PIPE,
        ).stdout
        if hashlib.sha256(payload).hexdigest() != DIGEST:
            raise ValueError("Unexpected Public Health Scotland download")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(payload)
        tmp.replace(path)
    if sha(path) != DIGEST:
        raise ValueError("Changed Scottish source")
    return path


def panel(frame: pd.DataFrame) -> pd.DataFrame:
    """Use the published rates, checking units against the published crude rates."""
    rows = frame.loc[
        (frame.Country == "S92000003")
        & (frame.CancerSite == "All cancer types")
        & (frame.CancerSiteICD10Code == DEFINITION)
        & (frame.Year == "2020-2024")
    ]
    if len(rows) != 3 or set(rows.Sex) != set(SEXES):
        raise ValueError("Incomplete Scottish all-cancer sex rows")
    data = rows.set_index("Sex").loc[SEXES]
    counts = data[[f"IncidencesAge{a}" for a in GROUPS]].to_numpy(float)
    rates = data[[f"IncidenceRateAge{a}" for a in GROUPS]].to_numpy(float)
    if (
        not np.isfinite([counts, rates]).all()
        or (rates <= 0).any()
        or (counts <= 0).any()
        or (counts % 1).any()
    ):
        raise ValueError("Missing or invalid Scottish count or rate")
    if not np.array_equal(counts[0], counts[1] + counts[2]) or not np.array_equal(
        counts.sum(1), data.IncidencesAllAges
    ):
        raise ValueError("Sex or age totals disagree")
    # Exposure is derived for integrity checks, never independently observed.
    raw = counts * 100_000 / rates
    exposure = np.rint(raw)
    if (
        (exposure <= 0).any()
        or np.max(abs(exposure - raw)) > 0.001
        or not np.array_equal(exposure[0], exposure[1] + exposure[2])
        or not np.allclose(
            counts.sum(1) * 100_000 / exposure.sum(1),
            data.CrudeRate,
            rtol=1e-10,
            atol=1e-10,
        )
    ):
        raise ValueError("Implied exposures or crude rates disagree")
    return pd.DataFrame(
        {
            "country": "Scotland",
            "age": range(6, 20),
            "cases": counts[0, 5:].astype(int),
            "py": exposure[0, 5:].astype(int),
            "rate1e5": rates[0, 5:],
        }
    )


def prepare(root: Path = ROOT, download: bool = False) -> dict:
    """Seal source, extraction convention and table independently of CI5plus."""
    path = source(root, download)
    data = panel(pd.read_csv(path, encoding="cp1252"))
    payload = data.to_csv(index=False, sep="\t", lineterminator="\n").encode()
    digest = hashlib.sha256(payload).hexdigest()
    target = root / "scotland.tsv"
    if target.exists() and sha(target) != digest:
        raise ValueError("Changed Scottish panel")
    manifest = {
        "source": URL,
        "period": "2020-2024",
        "units": "cases per 100,000 person-years",
        "sex": "All",
        "cancer": DEFINITION,
        "ages": {str(i): GROUPS[i - 1] for i in range(6, 20)},
        "py": "rounded exposure inferred from cases and published age-specific rate",
        "sha256": {
            path.name: DIGEST,
            target.name: digest,
            "script": sha(Path(__file__)),
        },
    }
    save(root / "scotland-manifest.json", manifest)
    if not target.exists():
        tmp = target.with_suffix(".part")
        tmp.write_bytes(payload)
        tmp.replace(target)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    print(prepare(args.root, args.download)["sha256"]["scotland.tsv"])
