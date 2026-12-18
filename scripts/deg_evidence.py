"""Rebuild donor-separated Fabre measurements and an independent marrow summary."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pandas as pd

DEFAULT = Path("output/deg-study/evidence")
# Figshare file ids pin published versions. The source bytes were also checked
# against the API's computed_md5 before recording these SHA-256 values.
FILES = {
    "fabre.tsv": (
        28917615,
        "12f2cb440fa3b37c407437cc7319fb16314be3a6419cdc7f0537364c088eeb93",
    ),
    "excluded.txt": (
        28917612,
        "0d3627e88105edd0707a83646fde8e3fffe11f5fcf654b055e2973f4b81a71e7",
    ),
    "excluded_lymph.txt": (
        28917573,
        "3e0c9920488d913939d109c5af200b083b9ce103a4a849952fb443613fa488ec",
    ),
    "genes.txt": (
        28917558,
        "c68ea0f1ef8ee0adda7ad7f3fd4bfb9257478a83353ebb32190487180f76f4e2",
    ),
    "jakobsen.tsv": (
        43521618,
        "cc2bc5fd74c23c9fe93815d0449f6e7b6ec3ddfe8c90141b51ca8ba52189ffe4",
    ),
}
KEY = ["SardID", "Gene", "CHR", "START", "END", "REF", "ALT"]
COUNTS = ["MUTcount_Xadj", "WTcount", "TOTALcount"]


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def checkpoint(path: Path, data: bytes) -> str:
    """Write only missing or damaged stages, including after an interruption."""
    if not path.exists() or path.read_bytes() != data:
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        part.write_bytes(data)
        part.replace(path)
    return digest(data)


def fetch(root: Path, download: bool) -> dict[str, str]:
    """Use local pinned sources by default. Never execute source material."""
    hashes = {}
    for name, (file_id, expected) in FILES.items():
        path = root / name
        if path.exists():
            data = path.read_bytes()
        elif download:
            url = f"https://ndownloader.figshare.com/files/{file_id}"
            data = subprocess.run(
                [
                    "curl",
                    "-q",
                    "-fsSL",
                    "--proto",
                    "=https",
                    "--retry",
                    "2",
                    "--connect-timeout",
                    "10",
                    "--max-time",
                    "60",
                    "--max-filesize",
                    "5000000",
                    url,
                ],
                check=True,
                stdout=subprocess.PIPE,
                timeout=200,
            ).stdout
        else:
            raise FileNotFoundError(f"Missing {path}, run with --download")
        if digest(data) != expected:
            raise ValueError(f"Source checksum mismatch for {name}")
        hashes[name] = checkpoint(path, data)
    return hashes


def token(key: str) -> str:
    """Deterministic study pseudonym, not a guarantee of anonymity."""
    return digest(("deg-fabre-v1:" + key).encode())[:24]


def blood(
    table: pd.DataFrame, genes: set[str], excluded: set[str], lymph: set[str]
) -> dict[str, pd.DataFrame]:
    """Partition on donor ID before selecting autosomal marker trajectories."""
    if table.SardID.isna().any() or not genes:
        raise ValueError("Missing subject ID or gene panel")
    donors = set(table.SardID) - excluded
    ordered = sorted(donors, key=token)
    n = round(len(ordered) / 5)
    partitions = {
        "train": ordered[2 * n :],
        "validation": ordered[n : 2 * n],
        "test": ordered[:n],
    }
    # Keep the initial donor assignments fixed when applying the second filter.
    use = table.Gene.isin(genes) & table.CHR.ne("X") & ~table.SardID.isin(lymph)
    return {
        name: trajectories(table.loc[use & table.SardID.isin(group)].copy())
        for name, group in partitions.items()
    }


def trajectories(frame: pd.DataFrame) -> pd.DataFrame:
    """Use the ratio of counts, preserving true zeros and sub-rounding variation."""
    if frame.empty:
        raise ValueError("Empty donor split after marker filters")
    if (
        frame[KEY].isna().any().any()
        or not frame.CHR.isin(map(str, range(1, 23))).all()
    ):
        raise ValueError("Missing marker or invalid chromosome")
    count = frame[COUNTS].apply(pd.to_numeric, errors="coerce")
    alt, ref, depth = (count[key] for key in COUNTS)
    age = pd.to_numeric(frame.Age, errors="coerce")
    reported = pd.to_numeric(frame.VAF, errors="coerce")
    valid = (
        age.between(0, 125)
        & count.ge(0).all(axis=1)
        & count.mod(1).eq(0).all(axis=1)
        & (depth > 0)
        & (alt + ref == depth)
        # The supplied VAF column has mixed precision. Use counts throughout.
        & reported.between(0, 1)
        & ((reported - alt / depth).abs() <= 0.0005)
    )
    if not valid.all():
        raise ValueError("Invalid age or incompatible read counts and VAF")
    ids = frame[KEY].agg("|".join, axis=1).map(token)
    out = pd.DataFrame(
        {
            "person_id": frame.SardID.map(token),
            "clone_id": ids,
            "gene": frame.Gene,
            "age": age,
            "vaf": alt / depth,
            "alt_count": alt.astype(int),
            "depth": depth.astype(int),
        }
    )
    if out.duplicated(["clone_id", "age"]).any():
        raise ValueError("Repeated age within a marker trajectory")
    if out.groupby("clone_id").size().min() < 2:
        raise ValueError("Marker without longitudinal readings")
    return out.sort_values(["person_id", "clone_id", "age"], ignore_index=True)


def marrow(table: pd.DataFrame) -> pd.DataFrame:
    """Count classes in QC-passing single HSC/MPPs, one row per marrow donor."""
    cells = table.loc[
        table.Single_cell.eq(True)
        & table.PassedQC.eq(True)
        & table.Cluster.eq("HSC/MPP")
    ].copy()
    if cells.empty or cells.Cell.duplicated().any() or cells.Sample.isna().any():
        raise ValueError("Duplicate cell or missing sample")
    genotype = cells.Genotype
    wild = genotype.isin(["WT-CH", "WT-control"])
    mutant = genotype.str.match(r"^(DNMT3A|TET2)(-|$)", na=False)
    unknown = genotype.eq("Undetermined")
    if not (wild | mutant | unknown).all():
        raise ValueError("Unrecognized genotype")
    cells = cells.assign(wild=wild, mutant=mutant, unknown=unknown)
    cells["donor"] = ("marrow:" + cells.Sample).map(token)
    out = (
        cells.groupby(["donor", "Sample_type", "Age"])[["wild", "mutant", "unknown"]]
        .sum()
        .reset_index()
    )
    if out.donor.duplicated().any() or out.shape[0] != cells.Sample.nunique():
        raise ValueError("Inconsistent donor metadata")
    if (out.wild + out.mutant == 0).any():
        raise ValueError("No determinate genotypes for a donor")
    out["mutant_fraction"] = out.mutant / (out.wild + out.mutant)
    return out


def summarize(train: pd.DataFrame, donors: pd.DataFrame) -> bytes:
    """Descriptive support of the training data and separate marrow study."""
    older = train[train.age >= 80]
    observed = {
        "donors": train.person_id.nunique(),
        "marker_series": train.clone_id.nunique(),
        "observations": len(train),
        "zero_alt": int((train.alt_count == 0).sum()),
        "age_range": [float(train.age.min()), float(train.age.max())],
        "donors_ever_80_or_older": older.person_id.nunique(),
        "markers_ever_80_or_older": older.clone_id.nunique(),
        "markers_per_gene": train.groupby("gene").clone_id.nunique().to_dict(),
    }
    by_group = {}
    for name, group in donors.groupby("Sample_type"):
        by_group[name] = {
            "donors": len(group),
            "wild": int(group.wild.sum()),
            "mutant": int(group.mutant.sum()),
            "unknown": int(group.unknown.sum()),
            "donor_median": float(group.mutant_fraction.median()),
            "donor_range": [
                float(group.mutant_fraction.min()),
                float(group.mutant_fraction.max()),
            ],
        }
    results = {"blood_train": observed, "marrow": by_group}
    return (json.dumps(results, allow_nan=False, indent=2) + "\n").encode()


def run(root: Path, download: bool = False) -> None:
    """Checkpoint each source, fold and marrow summary. No holdout statistics."""
    root.mkdir(parents=True, exist_ok=True)
    hashes = fetch(root, download)
    folds = blood(
        pd.read_csv(root / "fabre.tsv", sep="\t", dtype=str),
        set((root / "genes.txt").read_text().split()),
        set((root / "excluded.txt").read_text().split()),
        set((root / "excluded_lymph.txt").read_text().split()),
    )
    folds["marrow"] = marrow(pd.read_csv(root / "jakobsen.tsv", sep="\t"))
    for name, table in folds.items():
        file = f"{name}.csv"
        hashes[file] = checkpoint(root / file, table.to_csv(index=False).encode())
    hashes["summary.json"] = checkpoint(
        root / "summary.json", summarize(folds["train"], folds["marrow"])
    )
    hashes["deg_evidence.py"] = digest(Path(__file__).read_bytes())
    checkpoint(root / "sha256.json", (json.dumps(hashes, indent=2) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--download", action="store_true", help="Fetch missing inputs")
    args = parser.parse_args()
    run(args.root, args.download)
