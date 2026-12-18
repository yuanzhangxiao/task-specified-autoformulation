"""Assemble three external CI5plus populations without fitting or scoring models."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.deg_blood import save, sha

ROOT = Path("output/deg-study/external")
ARCHIVE = "CI5plus_Summary.zip"
URL = f"https://gco.iarc.who.int/media/ci5/data/ci5plus/{ARCHIVE}"
DIGEST = "426143e944fd3efc6b5998a206457c57f4bf6747168eca1fbe9ec061cb1e19a5"
# Australian state and territory records. The first includes the ACT.
COUNTRIES = {
    "Australia": (3600299, 3600399, 3600499, 3600599, 3600699, 3600799, 3600899),
    "New Zealand": (55400099,),
    "Republic of Korea": (41000099,),
}
MAPPING = {code: name for name, codes in COUNTRIES.items() for code in codes}
YEARS = range(2008, 2018)
AGES = range(6, 19)
KEYS = ["id_code", "sex", "year", "age"]


def source(root: Path, download: bool) -> Path:
    """Keep only the byte-identical October 2024 summary archive."""
    path = root / ARCHIVE
    if not path.exists() and download:
        root.mkdir(parents=True, exist_ok=True)
        data = subprocess.run(
            ["curl", "-fLsS", "--max-time", "90", URL],
            check=True,
            stdout=subprocess.PIPE,
        ).stdout
        if hashlib.sha256(data).hexdigest() != DIGEST:
            raise ValueError("Unexpected CI5plus download")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)
    if sha(path) != DIGEST:
        raise ValueError("Changed CI5plus source")
    return path


def aggregate(data: pd.DataFrame) -> pd.DataFrame:
    """Include a single all-site exposure per registry, sex, year and age."""
    rows = data.loc[
        data.id_code.isin(MAPPING)
        & data.sex.isin([1, 2])
        & data.year.isin(YEARS)
        & data.age.isin(AGES)
        & (data.cancer_code == 1),
        [*KEYS, "cases", "py"],
    ].copy()
    expected = pd.MultiIndex.from_product(
        [sorted(MAPPING), [1, 2], YEARS, AGES], names=KEYS
    )
    if not rows.set_index(KEYS).index.sort_values().equals(expected):
        raise ValueError("Incomplete or duplicate registry cells")
    values = rows[["cases", "py"]].to_numpy(float)
    if (
        not np.isfinite(values).all()
        or (values[:, 0] < 0).any()
        or (values[:, 1] <= 0).any()
        or (values[:, 0] % 1).any()
    ):
        raise ValueError("Invalid count or person-years")
    rows["country"] = rows.id_code.map(MAPPING)
    panel = rows.groupby(["country", "age"], as_index=False)[["cases", "py"]].sum()
    panel["rate1e5"] = panel.cases * 100_000 / panel.py
    return panel


def parse(path: Path) -> tuple[pd.DataFrame, dict[int, str]]:
    """Read the pinned aggregate tables in memory without extracting any files."""
    with zipfile.ZipFile(path) as z:
        if json.loads(z.read("info.json"))["database"]["version"] != "2024 1.1":
            raise ValueError("Unexpected database release")
        cancer = pd.read_csv(z.open("cancer_dict.csv"))
        if cancer.loc[cancer.cancer_code == 1, "icd10"].tolist() != ["C00-96/C44"]:
            raise ValueError("Unexpected all-cancer definition")
        ids = pd.read_csv(z.open("id_dict.csv")).set_index(
            "id_code", verify_integrity=True
        )
        selected = ids.loc[list(MAPPING)]
        if not (selected.ethnic_code == 99).all():
            raise ValueError("Unexpected subpopulation")
        names = selected.id_label.to_dict()
        if any(name.split(",")[0] != MAPPING[code] for code, name in names.items()):
            raise ValueError("Wrong registry label")
        return aggregate(pd.read_csv(z.open("data.csv"))), names


def prepare(root: Path = ROOT, download: bool = False) -> dict:
    """Atomically publish one fixed panel, rejecting changes on replay."""
    path = source(root, download)
    panel, names = parse(path)
    buf = io.StringIO()
    panel.to_csv(buf, sep="\t", index=False, lineterminator="\n")
    payload = buf.getvalue().encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    target = root / "panel.tsv"
    if target.exists() and sha(target) != digest:
        raise ValueError("Changed external panel")
    manifest = {
        "source": URL,
        "version": "2024 1.1",
        "years": [min(YEARS), max(YEARS)],
        "age_ids": list(AGES),
        "sex": [1, 2],
        "units": "cases per 100,000 person-years",
        "cancer": "CI5plus 1, C00-96 excluding C44",
        "countries": {name: list(codes) for name, codes in COUNTRIES.items()},
        "registries": {str(k): v for k, v in names.items()},
        "sha256": {ARCHIVE: DIGEST, "panel.tsv": digest, "script": sha(Path(__file__))},
    }
    save(root / "manifest.json", manifest)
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
    print(prepare(args.root, args.download)["sha256"]["panel.tsv"])
