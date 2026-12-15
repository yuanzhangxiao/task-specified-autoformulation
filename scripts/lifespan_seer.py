"""Retrospective external age-curve transfer, with no fitting or selection."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import tempfile
from pathlib import Path
from statistics import mean

SOURCE = "https://seer.cancer.gov/archive/csr/1975_2017/browse_csr.php?pageSEL=sect_02_table.07&sectionSEL=2"
SNAPSHOT = "b19178f6179cc1c46dcb942f107e9d3cea5e475475b75e6f920cd2703b62a787"
AGE = ["<1", "1-4"] + [f"{lo}-{lo + 4}" for lo in range(5, 85, 5)] + ["85+"]
TITLE = "Age-Specific SEER Incidence Rates, 2013-2017"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def observed(path: Path) -> list[float]:
    """Read only the two-total incidence column in the pinned HTML."""
    snapshot = path.read_bytes()
    if digest(snapshot) != SNAPSHOT:
        raise ValueError("SEER source differs")
    source = snapshot.decode("utf-8")
    table = source.split(f'<h3 class="caption">{TITLE}</h3>')[1].split("</table>")[0]
    for expected in [
        '<table id="table2"',
        "Age at Diagnosis</th>",
        'id="h_t_1_c_0_2"   colspan="3" rowspan="1">All Races</th>',
        'id="h_t_1_c_1_2" headers="h_t_1_c_0_2 " class="subhead" '
        'colspan="1">  Both Sexes</th>',
    ]:
        if expected not in table:
            raise ValueError("Unexpected SEER header")
    cells = re.findall(
        r'<th id="(h_t_1_r_\d+_0)"[^>]*>(.*?)</th>\s*'
        r'<td\s+headers="\1 h_t_1_c_0_2 h_t_1_c_1_2 "\s*>([\d,.]+)</td>',
        table,
    )
    if [c[1] for c in cells] != AGE:
        raise ValueError("Unaligned source rows")
    return [float(c[2].replace(",", "")) for c in cells]


def unique(fields):
    out = dict(fields)
    if len(out) != len(fields):
        raise ValueError("Duplicate model label")
    return out


def predictions(path: Path, length: int) -> tuple[dict, str]:
    """Require one finite nonnegative age-band average per interval."""
    data = path.read_bytes()
    obj = json.loads(data, object_pairs_hook=unique)
    if not isinstance(obj, dict) or not obj:
        raise ValueError("Expected nonempty label to rates object")
    for key, values in obj.items():
        if (
            not key.strip()
            or not isinstance(values, list)
            or len(values) != length
            or any(type(x) not in (float, int) or not 0 <= x < math.inf for x in values)
        ):
            raise ValueError(f"Expected {length} finite nonnegative rates per label")
    return obj, digest(data)


def ape(y: float, f: float) -> float:
    return 100.0 * abs(f / y - 1)


def evaluate(y: list[float], f: list[float], split: list[float] | None) -> dict:
    """Score every supplied label. No coefficient or level estimation."""
    paired = [ape(v, x) for v, x in zip(y[2:], f[1:], strict=True)]
    low, high = sorted(y[:2])
    fit_interval = min(high, max(low, f[0]))
    young_min = ape(fit_interval, f[0])
    young_max = max(ape(low, f[0]), ape(high, f[0]))
    if split is not None:
        if not math.isclose(
            (split[0] + 4 * split[1]) / 5, f[0], rel_tol=1e-4, abs_tol=1e-4
        ):
            raise ValueError("Split rates do not reproduce the locked 0-4 mean")
        f19 = split + f[1:]
        errors = [ape(a, b) for a, b in zip(y, f19, strict=True)]
    else:
        f19 = None
        errors = None
    return {
        "mape_19": mean(errors) if errors else None,
        "mape_5plus": mean(paired),
        "mape_5_84": mean(paired[:-1]),
        "mape_25_84": mean(paired[4:-1]),
        "mape_18_range": [(sum(paired) + x) / 18 for x in [young_min, young_max]],
        "mape_under_25": mean(errors[:6]) if errors else None,
        "predicted_19": f19,
        "absolute_pct_error_19": errors,
        "early_drop": f[0] > f[1],
        "infant_to_1_4_drop": split[0] > split[1] if split else None,
        "age_1_4_to_5_9_drop": split[1] > f[1] if split else None,
        "late_drop": f[-2] > f[-1],
        "early_change": f[1] - f[0],
        "late_change": f[-1] - f[-2],
    }


def persist(path: Path, body: str) -> None:
    """Permit exact replay only. Write new sensitivity runs elsewhere."""
    if path.exists():
        if path.read_bytes() != body.encode("utf-8"):
            raise ValueError("Existing run differs. Use --out with a separate folder")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(body.encode("utf-8"))
    Path(f.name).replace(path)


def transcript(y: list[float]) -> str:
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["age", "incidence_per_100000"])
    writer.writerows(zip(AGE, y, strict=True))
    return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("locked_rates", type=Path)
    parser.add_argument("--split-rates", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    args = parser.parse_args()
    frozen, identity = predictions(args.locked_rates, 18)
    parts, split_id = {}, None
    if args.split_rates:
        parts, split_id = predictions(args.split_rates, 2)
        if parts.keys() != frozen.keys():
            raise ValueError("Split models must match frozen models exactly")
    rates = observed(args.snapshot)
    result = {
        "source": SOURCE,
        "source_sha256": SNAPSHOT,
        "table": "NCI SEER CSR 1975-2017, table 2.7, table2",
        "population": (
            "21 SEER areas, 2013-2017, all races, both sexes, "
            "all cancer sites (invasive)"
        ),
        "units": "incidence per 100000, MAPE in percent",
        "script_sha256": digest(Path(__file__).read_bytes()),
        "lock_sha256": identity,
        "split_sha256": split_id,
        "ages": AGE,
        "observed": rates,
        "age_0_4_range": sorted(rates[:2]),
        "observed_early_change_range": sorted(rates[2] - x for x in rates[:2]),
        "observed_late_change": rates[-1] - rates[-2],
        "scores": {
            key: evaluate(rates, f, parts.get(key)) for key, f in frozen.items()
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    persist(args.out / "rates.csv", transcript(rates))
    persist(
        args.out / "scores.json",
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n",
    )
    print(f"Scored {len(frozen)} frozen curves in {args.out}")


if __name__ == "__main__":
    main()
