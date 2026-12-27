"""Generate an offline review with equations, measured trajectories and tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import assessment, tables

HERE = Path(__file__).parent
MEASUREMENT = "978a1d9463646c63ff26be6de7f2c106d89a5eca03d4a2f7f4dfc8bc6867b9e7"
EXTENT = "69b7b646889805b9c2a0c3743b5e18f9a5b6b7af8e2fd08d84db0ac47fe9ed95"
SUPPLEMENT = "39fecb145e685bcffb67d398df601c25a2ea3b2cd727f262a3b30e778573ed65"
SUMMARY = "f2b9f7954d81c91b9c51434f53855ea79ba327d9cd7b5526de68a92f7a640ee9"
READINGS = (
    "PROTOCOL.md",
    "READING.md",
    "SUPPLEMENT_PLAN.md",
    "SUPPLEMENT_READING.md",
    "specs.json",
    "other_specs.json",
    "roster.json",
    "scope/PLAN.md",
    "scope/NOTES.md",
    "scope/scope.json",
    "controls/PLAN.md",
    "controls/NOTES.md",
    "controls/controls.json",
    "controls/pairs.json",
)


def safe_data(data: dict) -> str:
    """Keep citations, labels and model strings inert inside the JSON script."""
    raw = json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return raw.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")


def render(data: dict, smoke=False) -> str:
    template = (HERE / "report.html").read_text()
    css = (HERE / "report.css").read_text()
    code = (HERE / "report.js").read_text()
    if smoke:
        code += "\n" + (HERE / "smoke.js").read_text()
    return (
        template.replace("@@STYLE@@", css)
        .replace("@@CODE@@", code)
        .replace("@@DATA@@", safe_data(data))
    )


def atomic(path: Path, text: str):
    tmp = path.with_suffix(".partial")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def in_bands(recorded: list, model: list, steps: list, view: str) -> int:
    """Number of established steps compatible with the sampled fraction recovered."""
    views = ("absolute", "controlled") if view == "both" else (view,)
    total = 0
    for a, p, step in zip(recorded, model, steps, strict=True):
        if step["established"] and all(
            p[k] is not None
            and a[k]["lower"] is not None
            and a[k]["lower"] <= p[k] <= a[k]["upper"]
            for k in views
        ):
            total += 1
    return total


def return_counts(observed: list[dict], simulated: dict) -> dict:
    """Keep a missing witness distinct from an actual reversal in the model."""
    absent = reverse = 0
    for obs, sign in zip(observed, simulated["simulated_directions"], strict=True):
        if obs["established"]:
            absent += sign == 0
            reverse += sign == -obs["established"]
    if absent + reverse != simulated["contrary"]:
        raise ValueError("Inconsistent count of qualitative misses")
    return {"no_clear_simulated_return": absent, "opposite_direction": reverse}


def measured(root: Path, design: dict) -> dict:
    """Tabulate the diagnostic after both analyses are frozen."""
    folder = root / "measurement"
    result = ids.read(folder / "results.json", MEASUREMENT)
    extent = ids.read(folder / "extent.json", EXTENT)
    if extent["basis"] != MEASUREMENT:
        raise ValueError("Recovery and size decisions differ")
    ids.read(folder / "plan.json", result["ticket"])
    cases, rows = [], []
    for q, size in zip(result["tasks"], extent["values"], strict=True):
        name = design[q["packet"]]["name"]
        obs = q["observations"]
        usable = [x for x in obs if len(x["held"]) >= 2]
        if (
            len(usable) != len(size["observed"])
            or q["eligible"].keys() != size["simulations"].keys()
        ):
            raise ValueError("Size records do not match the fitted panel")
        fixed = {
            "condition": name,
            "packet": q["packet"],
            "source": q["source"],
            "target": q["target"],
            "sigma": q["sigma"],
            "pairs": len(obs),
            "compatible": sum(x["compatible"] for x in obs),
            "old_pairs": q["old_pairs"],
            "established": sum(bool(x["established"]) for x in obs),
        }
        cases.append(
            fixed
            | {
                "observations": [
                    {k: v for k, v in x.items() if k not in {"prefix", "held"}}
                    | {
                        "base": x["prefix"][-1],
                        "first": x["held"][0],
                        "last": x["held"][-1],
                    }
                    for x in obs
                    if len(x["held"]) >= 2
                ],
                "status": q["status"],
                "choice": q["choice"],
                "size": size,
                "responses": {
                    slot: [
                        v
                        for x, v in zip(obs, r["simulated_directions"], strict=True)
                        if len(x["held"]) >= 2
                    ]
                    for slot, r in q["eligible"].items()
                },
            }
        )
        for k, r in q["eligible"].items():
            sizes = {
                mode + "_size_in_bounds": in_bands(
                    size["observed"], size["simulations"][k], usable, mode
                )
                if q["sigma"] > 0
                else None
                for mode in ("absolute", "controlled", "both")
            }
            rows.append(
                fixed
                | {"model": k, "lead": q["choice"] == k, "full_status": q["status"]}
                | {
                    a: v
                    for a, v in r.items()
                    if a not in {"simulated_directions", "contrary"}
                }
                | return_counts(obs, r)
                | {"other_open": " | ".join(r["other_open"])}
                | sizes
            )
    atomic(folder / "fits.csv", tables.csv_text(rows))
    return {"q": result["q"], "cases": sorted(cases, key=lambda r: r["condition"])}


def package(root: Path, reader: Path, summary: dict) -> str:
    """Include only selected results, formal programs and public protocols."""
    files = {
        "REPORT.html": root / "REPORT.html",
        "summary.json": root / "summary.json",
        "catalog.json": root / "catalog.json",
        "assay.json": root / "controls.json",
        "measurement/plan.json": root / "measurement" / "plan.json",
        "measurement/results.json": root / "measurement" / "results.json",
        "measurement/extent.json": root / "measurement" / "extent.json",
        "measurement/fits.csv": root / "measurement" / "fits.csv",
    }
    for name in (
        "INDEPENDENT_VERIFIER_RESULTS",
        "INDEPENDENT_VERIFIER_PLAN",
        "MEASURED_ROLE_CONTROL",
        "RECOVERY_MEASUREMENT_PLAN",
        "EFFECT_VERIFIER_LANGUAGE",
    ):
        doc = "PHASE_C_" + name + ".md"
        files["docs/" + doc] = ids.PROJECT / "docs" / doc
    for fname in summary["tables"]:
        files[f"tables/{fname}.csv"] = root / "tables" / (fname + ".csv")
    for name in READINGS:
        files["readings/" + name] = reader / name
    path = root / "independent-verifier.zip"
    tmp = path.with_suffix(".partial")
    filesums = {}
    with zipfile.ZipFile(tmp, "w") as z:
        for name, f in sorted(files.items()):
            if f.is_symlink():
                raise ValueError("Linked result file")
            payload = f.read_bytes()
            z.writestr(
                zipfile.ZipInfo(name), payload, compress_type=zipfile.ZIP_DEFLATED
            )
            filesums[name] = hashlib.sha256(payload).hexdigest()
        z.writestr(
            zipfile.ZipInfo("SHA256SUMS.txt"),
            "".join(f"{digest}  {k}\n" for k, digest in filesums.items()),
        )
    with zipfile.ZipFile(tmp) as z:
        if any(hashlib.sha256(z.read(k)).hexdigest() != v for k, v in filesums.items()):
            raise ValueError("Output archive failed verification")
    tmp.replace(path)
    return ids.sha(path)


def publish(root: Path, base: Path, *, portable=False, check_page=False):
    result = assessment.Assessment.load(root, base, SUPPLEMENT)
    summary = result.publish()
    if summary[ids.DIGEST] != SUMMARY:
        raise ValueError("Study changed, review text and figures")
    details = result.details()
    with _lock(root / "delivery"):
        details["sampling"] = measured(root, result.s.design)
        atomic(root / "REPORT.html", render(details))
        print("Report", ids.sha(root / "REPORT.html"), flush=True)
        if portable:
            print("ZIP", package(root, result.s.reader, summary), flush=True)
        if check_page:
            (root / "checks").mkdir(exist_ok=True)
            atomic(root / "checks" / "smoke.html", render(details, True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--base", type=Path, default=Path("output"))
    p.add_argument("--zip", action="store_true")
    p.add_argument("--check-page", action="store_true")
    args = p.parse_args()
    publish(args.root, args.base, portable=args.zip, check_page=args.check_page)
