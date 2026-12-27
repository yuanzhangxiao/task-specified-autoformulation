"""Read-only joins after both the scientific and numerical decisions are sealed."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from scripts.effect_verifier import study
from scripts.formal_evaluation import identity as ids

from . import fit_panel, fixed, requirements, transfer, witness

FITS = "2ddddbce839a73ff6e9f57a668417363121ea706d38e8726849a07ab02905d0f"
CURVES = "080396220ab1d1fe10a48e48e76202c562bbc13a63314f59ce63a4ed57df357b"
EXTERNAL = "df1e4f9c93f4b9809f65aa646e843dde6a4eba53f90bb29f21789ec237f0f283"
VALIDITY = "a04a6d48e76396ca8c3dc721da00429f30898813c998113c31d9f2dd38d42bca"
CATALOG = "4f70d97434890e65feb2ab07fd30dc6528ba602166ce2cb4e1d556799a4028bd"
CONTROLS = "ead2135acf42fecdc47f406d1fe107490b5447cbeb2ecdaeddd80bd61055f109"
PAIRS = "c588a102ab823de50b30690e102b2528aca6886fc71f660dddfe2a21794311b5"
CONTROL_RUN = "3033fe63c086700e18d49e75394cd892f449c384d0403e2b564f77057ad3ad43"
REVIEW = "365f03900d6fe47b61eed4da5e467b3f512d60b329c70911f774075609772ffb"


def verified(path: Path, pin: str) -> Path:
    """Do not join on an unverified filename or accept a partial replay."""
    if path.is_symlink() or ids.sha(path) != pin:
        raise ValueError(f"Unrecognized study object {path.name}")
    return path


def read_controls(reader: Path, root: Path) -> list[dict]:
    folder = reader / "controls"
    spec = json.loads(verified(folder / "controls.json", CONTROLS).read_bytes())
    pairs = json.loads(verified(folder / "pairs.json", PAIRS).read_bytes())
    assay = ids.read(root / "controls.json", CONTROL_RUN)
    ids_to_pair = {k: n for n, pair in pairs["pairs"].items() for k in pair}
    if (
        assay["supplied"] != CONTROLS
        or pairs["controls_sha256"] != CONTROLS
        or ids_to_pair.keys() != assay["results"].keys()
        or set(ids_to_pair) != {a["id"] for a in spec["cases"]}
        or len(spec["cases"]) != 2 * len(pairs["pairs"])
    ):
        raise ValueError("Incompatible analytic controls")
    rows = []
    for c in spec["cases"]:
        r = assay["results"][c["id"]]
        if (r["expected"] == "consistent") != c["satisfied"]:
            raise ValueError("Mismatched control label")
        rows.append(c | r | {"pair": ids_to_pair[c["id"]]})
    return sorted(rows, key=lambda x: (x["pair"], not x["satisfied"]))


@dataclass(frozen=True)
class Records:
    root: Path
    reader: Path
    design: dict
    specs: dict
    context: dict
    panel: dict
    earlier: dict
    labels: dict
    catalog: dict
    curves: dict
    behavior: dict
    controls: list[dict]
    names: dict

    def values(self, key: str, slot: str) -> np.ndarray:
        """Read predictions only after the decision-to-curve join succeeds."""
        item = self.curves[key]["fits"][slot]
        path = verified(self.root / "curves" / item["path"], item["sha256"])
        a = np.load(path, allow_pickle=False)
        row = self.curves[key]
        if (
            a.shape[:2] != (len(row["events"]), len(row["targets"]))
            or not np.isfinite(a).all()
        ):
            raise ValueError("Wrong training layout or invalid prediction")
        return a


def check_alignment(
    panel: dict, curves: dict, behavior: dict, catalog: dict, old: dict
):
    """All available fits count, including those outside the original choice sets."""
    if any(part.keys() != panel.keys() for part in (curves, behavior, catalog, old)):
        raise ValueError("Incomplete primary roster")
    for key, v in panel.items():
        choices = curves[key]
        fits = choices["fits"]
        w = v["selection"]["effects"]["declared"]
        s = w["scientific_first"]["choice"]
        if (
            any(
                d.keys() != v["models"].keys()
                for d in (
                    fits,
                    behavior[key]["models"],
                    catalog[key],
                    old[key]["models"],
                )
            )
            or choices["original"] != v["primary"]
            or old[key]["original"] != v["primary"]
            or choices["forecast"] != w["primary"]["key"]
            or choices["scientific"] != (s and s["key"])
            or any(fits[k]["loss"] != m["loss"] for k, m in v["models"].items())
        ):
            raise ValueError("Model or choice mismatch")


def assemble(root: Path, base: Path) -> Records:
    """Verify the locked reports before opening independent comparison tables."""
    reader = base / fixed.READER
    design = fit_panel.design(root)
    panel = fixed.load(root / "fixed", transfer.PRIMARY)
    tasks = requirements.supplied(reader)
    ctx = witness.supplied(reader)
    items, _, _ = study.restore(base / fixed.ARCHIVE, fixed.ASSESSMENT)
    review = ids.read(base / fixed.ARCHIVE / "score.json", REVIEW)["roster"]
    labels = {key.split("/")[0]: v for key, v in review.items()}
    earlier = {key.split("/")[0]: v for key, v in items.items()}
    cat = ids.read(root / "catalog.json", CATALOG)
    roster = read_seal(verified(root / "curves/roster.json", CURVES))
    ex = read_seal(verified(root / "external/index.json", EXTERNAL))
    validity = read_seal(verified(root / "domain_check/index.json", VALIDITY))
    if (
        roster["plan"]["fixed"] != transfer.PRIMARY
        or roster["plan"]["design"] != fit_panel.DESIGN
        or cat["fixed"] != transfer.PRIMARY
        or ex["roster"] != CURVES
        or validity["roster"] != CURVES
        or validity["packets"].keys() != roster["packets"].keys()
        or set(roster["packets"])
        != {token for token, d in design.items() if d["primary"]}
        or panel.keys() != labels.keys()
    ):
        raise ValueError("Mixed external or review receipts")
    columns, behavior = {}, {}
    for key, (token, digest) in ex["reports"].items():
        task = roster["packets"][token]
        pin, valid = validity["packets"][token]
        check = read_seal(verified(root / "domain_check" / (token + ".json"), pin))
        if (
            valid != len(task["fits"]) * len(task["events"])
            or check["totals"] != {"valid": valid}
            or check["roster"] != CURVES
        ):
            raise ValueError("Invalid behavior contrast input")
        result = read_seal(verified(root / "external" / (token + ".json"), digest))
        if (
            key != task["code"]
            or result["roster"] != CURVES
            or result["code"] != ex["code"]
        ):
            raise ValueError("Wrong behavior panel")
        columns[key] = task | {"token": token}
        behavior[key] = result["report"]
    check_alignment(panel, columns, behavior, cat["tasks"], earlier)
    display = ids.PROJECT / "scripts/mechanism_effects/exhibits.json"
    names = json.loads(display.read_bytes())["names"]
    return Records(
        root,
        reader,
        design,
        tasks,
        ctx,
        panel,
        earlier,
        labels,
        cat["tasks"],
        columns,
        behavior,
        read_controls(reader, root),
        {k: names[k + "/full"] for k in panel},
    )
