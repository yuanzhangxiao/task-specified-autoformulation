"""England 2019, an independent challenge with separate 85-89 and 90+ groups."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from scripts.deg_blood import save, sha

ROOT = Path("output/deg-study/hybrid-panel")
URL = "https://files.digital.nhs.uk/DF/6C15F5/Incidence_reference_table_final.ods"
DIGEST = "9bad330f30e03e83f5abd2fb9ef206c4fba261787d16ee5941fff31e90a509e0"
SITE = "C00-C97 excl. C44"
TABLE = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
SEXES = ("Males", "Females")
AGES = {f"{i} to {i + 4}": i for i in range(25, 90, 5)} | {"90 and over": 90}


def source(root: Path, download: bool) -> Path:
    """Download only on request, and parse only the verified NHS snapshot."""
    path = root / "england19.ods"
    if download and not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        payload = subprocess.run(
            ["curl", "-fsSL", "--max-time", "60", URL],
            check=True,
            stdout=subprocess.PIPE,
        ).stdout
        if hashlib.sha256(payload).hexdigest() != DIGEST:
            raise ValueError("Unexpected England workbook")
        temp = path.with_suffix(".part")
        temp.write_bytes(payload)
        temp.replace(path)
    if sha(path) != DIGEST:
        raise ValueError("Changed England workbook")
    return path


def rows(path: Path) -> pd.DataFrame:
    """Read Table 1 national age-specific rates, excluding other geographies."""
    output = []
    with zipfile.ZipFile(path) as archive, archive.open("content.xml") as src:
        inside = False
        for event, node in ElementTree.iterparse(src, events=("start", "end")):
            if node.tag == TABLE + "table":
                if event == "end" and inside:
                    break
                inside = node.get(TABLE + "name") == "Table_1"
            if not inside or event != "end" or node.tag != TABLE + "table-row":
                continue
            cells = ["".join(child.itertext()) for child in node]
            node.clear()
            if (
                len(cells) >= 11
                and cells[0] == SITE
                and cells[2:6] == ["Country", "E92000001", "England", "All"]
                and cells[6] in SEXES
                and cells[7] in AGES
                and cells[9] == "Age-specific"
            ):
                output.append(
                    (cells[6], AGES[cells[7]], float(cells[8]), float(cells[10]))
                )
    return pd.DataFrame(output, columns=["sex", "age", "cases", "rate"])


def combine(raw: pd.DataFrame) -> pd.DataFrame:
    """Weight the two reported rates by implied population exposure."""
    expected = pd.MultiIndex.from_product([SEXES, AGES.values()], names=["sex", "age"])
    ordered = raw.set_index(["sex", "age"], verify_integrity=True)
    if len(ordered) != len(expected) or not expected.isin(ordered.index).all():
        raise ValueError("Incomplete national age and sex coverage")
    frame = ordered.loc[expected, ["cases", "rate"]].astype(float)
    if (
        not np.isfinite(frame.to_numpy()).all()
        or (frame.cases <= 0).any()
        or (frame.rate <= 0.05).any()
        or (frame.cases % 1 != 0).any()
    ):
        raise ValueError("Invalid rates or counts")
    # The 2019 publication rounds to one decimal. Propagate that uncertainty.
    frame["py"] = 1e5 * frame.cases / frame.rate
    frame["lo"] = 1e5 * frame.cases / (frame.rate + 0.05)
    frame["hi"] = 1e5 * frame.cases / (frame.rate - 0.05)
    result = frame.groupby(level="age")[["cases", "py", "lo", "hi"]].sum().reset_index()
    result["cases"] = result.cases.astype(int)
    result["rate"] = 1e5 * result.cases / result.py
    result["rate_min"] = 1e5 * result.cases / result.hi
    result["rate_max"] = 1e5 * result.cases / result.lo
    return result[["age", "rate", "cases", "py", "rate_min", "rate_max"]]


def load(root: Path = ROOT, download: bool = False) -> pd.DataFrame:
    """Recreate and verify the grouped table without printing clinical outcomes."""
    path = source(root, download)
    frame = combine(rows(path))
    payload = frame.to_csv(index=False, sep="\t", lineterminator="\n").encode()
    digest = hashlib.sha256(payload).hexdigest()
    table = root / "england19.tsv"
    if table.exists() and sha(table) != digest:
        raise ValueError("Changed England table")
    save(
        root / "manifest.json",
        {
            "source": URL,
            "table": "Table_1",
            "year": 2019,
            "sexes": SEXES,
            "site": SITE,
            "ages": AGES,
            "units": "registrations per 100000 person-years",
            "py": "implied from age-specific counts and one-decimal sex-specific rates",
            "sha256": {
                path.name: DIGEST,
                table.name: digest,
                "script": sha(Path(__file__)),
            },
        },
    )
    if not table.exists():
        temp = table.with_suffix(".part")
        temp.write_bytes(payload)
        temp.replace(table)
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    print(
        len(load(download=parser.parse_args().download)),
        "groups",
        sha(ROOT / "manifest.json"),
    )
