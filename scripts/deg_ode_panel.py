"""Reserve additional CI5plus catchments with the 85+ case counts held back."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import deg_external as data
from scripts import deg_forecast as prior
from scripts.deg_blood import save, sha

MANIFEST = Path("output/deg-study/ode-panel/eligibility.json")
FIELDS = [*data.KEYS, "py", "cancer_code"]
# Reviewed against id_dict.csv. Keep distinct named catchments, no parent series.
AREAS = {
    156: (2, 3, 7, 9, 14, 15, 18),
    170: (4,),
    250: (2, 3, 4, 5, 6, 8, 16, 17, 91),
    276: (2, 12, 30),
    380: (19, 29, 34),
    724: (1, 2, 10, 14),
    756: (2, 8, 10, 11),
    764: (2, 4, 5),
}
COUNTRIES = {
    f"{country}{area:03d}99": country
    for country, areas in AREAS.items()
    for area in areas
}
PRIOR = (
    3200799,
    15600199,
    17000199,
    25001499,
    27601699,
    38003399,
    39200299,
    61600799,
    72400399,
    75600599,
    76400199,
    79200199,
)


def _coverage(rows: pd.DataFrame, ids: pd.DataFrame, ages: range) -> pd.DataFrame:
    """Retain original row numbers for the later, restricted case read."""
    return rows[
        rows.id_code.isin(ids.id_code)
        & rows.sex.isin([1, 2])
        & rows.year.isin(data.YEARS)
        & rows.age.isin(ages)
        & (rows.cancer_code == 1)
    ]


def eligible(ids: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct the earlier selection, retaining all reviewed remaining areas."""
    if "cases" in rows or ids.id_code.duplicated().any():
        raise ValueError("Need exposure metadata and unique registry identities")
    allowed = ids[(ids.ethnic_code == 99) & ~ids.country_code.isin(prior.EXCLUDE)]
    frame = _coverage(rows, allowed, data.AGES)
    if not np.isfinite(frame.py).all():
        raise ValueError("Invalid person-years")
    picked = prior.regions(frame, allowed)
    if tuple(sorted(picked.id_code)) != PRIOR:
        raise ValueError("Earlier registry selection changed")
    stats = frame.groupby("id_code").py.agg(["min", "size"])
    complete = (stats["min"] > 0) & (
        stats["size"] == 2 * len(data.YEARS) * len(data.AGES)
    )
    labels = allowed[
        allowed.id_code.isin(stats.index[complete]) & ~allowed.id_code.isin(PRIOR)
    ].sort_values("id_code")
    if (
        dict(zip(labels.id_code.astype(str), labels.country_code, strict=True))
        != COUNTRIES
        or labels.id_label.duplicated().any()
        or labels.id_label.isin(picked.id_label).any()
        or not (labels.registry_code * 100 + 99).eq(labels.id_code).all()
    ):
        raise ValueError("Additional catchments changed")
    return labels


def _manifest(labels: pd.DataFrame) -> dict:
    """Bind the public archive and the exposure-only selection before reading cases."""
    return {
        "archive": data.URL,
        "version": "2024 1.1",
        "sha256": {
            data.ARCHIVE: data.DIGEST,
            "panel": sha(Path(__file__)),
            "source": sha(Path(data.__file__)),
            "prior": sha(Path(prior.__file__)),
        },
        "excluded_countries": list(prior.EXCLUDE),
        "excluded_registries": list(PRIOR),
        "criteria": "All positive person-years, both sexes, all years and ages",
        "years": list(data.YEARS),
        "sex": [1, 2],
        "cancer_code": 1,
        "ethnic_code": 99,
        "age_train": list(data.AGES)[:-1],
        "age_held": 18,
        "country": COUNTRIES,
        "registry": dict(zip(labels.id_code.astype(str), labels.id_label, strict=True)),
    }


def load(evaluate: bool = False) -> dict[str, tuple[str, pd.DataFrame]]:
    """Return pooled 25-84 counts and person-years, adding 85+ on explicit request."""
    if type(evaluate) is not bool:
        raise ValueError("Use a boolean to request the held outcomes")
    path = data.source(data.ROOT, False)
    with zipfile.ZipFile(path) as archive:
        ids = pd.read_csv(archive.open("id_dict.csv"))
        rows = pd.read_csv(archive.open("data.csv"), usecols=FIELDS)
        labels = eligible(ids, rows)
        save(MANIFEST, _manifest(labels))
        ages = data.AGES if evaluate else data.AGES[:-1]
        expected = _coverage(rows, labels, ages)
        # Parse cases only for the permitted lines. The archive has a single header.
        permitted = set(expected.index + 1) | {0}
        selected = pd.read_csv(
            archive.open("data.csv"),
            skiprows=lambda i: i not in permitted,
            usecols=[*FIELDS, "cases"],
        )
    pd.testing.assert_frame_equal(
        selected[FIELDS], expected[FIELDS].reset_index(drop=True), check_dtype=False
    )
    cases = selected.cases.to_numpy(float)
    if not np.isfinite(cases).all() or (cases < 0).any() or (cases % 1).any():
        raise ValueError("Invalid registration counts")
    grouped = selected.groupby(["id_code", "age"])[["cases", "py"]].sum()
    return {
        str(r.id_code): (r.id_label, grouped.loc[r.id_code])
        for r in labels.itertuples()
    }


if __name__ == "__main__":
    print(len(load()), "calibration series", sha(MANIFEST))
