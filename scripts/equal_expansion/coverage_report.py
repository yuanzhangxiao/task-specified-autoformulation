"""Build an offline report and checked tables from the expansion audit."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash

from . import (
    assess,
    coverage_figure,
    coverage_pilot,
    coverage_stats,
    family_space,
    menus,
    panel,
    report,
)

HERE = Path(__file__).parent
NOTE = "PHASE_C_EXPANSION_COVERAGE.md"


def _json(data: object) -> str:
    return json.dumps(data, separators=(",", ":"), allow_nan=False)


def _models(root: Path, folder: Path, trials: list[dict]) -> dict:
    """Read selected equations and cross-check them against every replay."""
    plan = sealed_read(folder / "comparison/plan.json")
    pins = {
        coverage_stats._key(r): r["formula_sha256"]
        for r in sealed_read(folder / "replay/summary.json")["trials"]
    }
    records = {}
    for j, part in enumerate(("assess", "broader-results")):
        base = root / part
        receipt = sealed_read(base / "summary.json")
        if receipt["artifact_sha256"] != plan["experiments"][j]:
            raise ValueError("Unexpected study inputs")
        for case, pin in receipt["cases"].items():
            row = sealed_read(base / case / "score.json")
            if row["artifact_sha256"] != pin:
                raise ValueError("Different fitted equations")
            records[family_space.BUDGETS[j], case] = row["value"]["draws"]
    models, errors = {}, {}
    parent = panel.positive.make("linear")
    for r in trials:
        draw = records[r["budget"], r["case"]][r["draw"]]
        score = draw["scores"][r["method"]]
        key = content_hash(score["formula"])
        if (
            pins.pop(coverage_stats._key(r), None) != key
            or r["original"] != score["fresh"]
            or [t["family"] for t in score["terms"]] != r["fitted_terms"]
        ):
            raise ValueError("Different methods or equations")
        r["formula_sha256"] = key
        models[key] = score["formula"]
        cache_key = (r["id"], key)
        if cache_key not in errors:
            trial = {"terms": score["terms"], "model": {"formula": score["formula"]}}
            error = assess._recovery(panel.draw()[r["id"] - 1], parent, trial)
            errors[cache_key] = error["effect_relative_error"]
        relative = errors[cache_key]
        if not isfinite(relative) or (
            r["budget"] == "primary"
            and not isclose(relative, score["effect_relative_error"], abs_tol=1e-12)
        ):
            raise ValueError("Changed rate recovery metric")
        r["rate_relative_error"] = relative
        r["terms"] = [
            {k: t[k] for k in ("family", "arguments", "scale", "source")}
            for t in score["terms"]
        ]
    if pins:
        raise ValueError("Replay did not cover these formulas")
    return models


def rate_counts(laws: list, trials: list) -> list:
    """Apply the earlier 5% criterion to the fitted rate on independent inputs."""
    inside = {law["id"] for law in laws if law["catalogue"]}
    rows = []
    for budget in family_space.BUDGETS:
        for covered in (True, False):
            for method in menus.METHODS:
                values = [
                    r["rate_relative_error"]
                    for r in trials
                    if r["budget"] == budget
                    and (r["id"] in inside) == covered
                    and r["method"] == method
                ]
                rows.append(
                    {
                        "budget": budget,
                        "catalogue": covered,
                        "method": method,
                        "fits": len(values),
                        "within_5pct": sum(v <= 0.05 for v in values),
                        "median": median(values),
                    }
                )
    return rows


def equations(laws: list) -> list[dict]:
    """One row per independent equation, with the same group for every method."""
    rows = []
    for law in laws:
        data = {
            k: law[k]
            for k in (
                "id",
                "case",
                "group",
                "shape",
                "scale",
                "catalogue",
                "literal",
                "template",
            )
        }
        data.update(
            gain=law["gain"],
            identity=_json(law["identity"]),
            deterministic_proposals=_json(law["proposed"]),
        )
        for budget in family_space.BUDGETS:
            for key in ("possible", "offered"):
                data[f"{budget}_{key}"] = law[budget][key]
            for method, row in law[budget]["methods"].items():
                for metric, value in row.items():
                    data[f"{budget}_{method}_{metric}"] = value
        rows.append(data)
    return rows


def comparisons(tables: dict) -> list[dict]:
    """Export each paired comparison with one vote per equation."""
    rows = []
    for budget, panels in tables.items():
        for panel_name, stats in panels.items():
            for key in (*coverage_stats.SPLITS, "outside_detail"):
                for group, row in stats[key].items():
                    for method in ("20b", "combined"):
                        data = row["methods"]
                        diff = data[method]["vs_deterministic"]
                        rows.append(
                            {
                                "budget": budget,
                                "panel": panel_name,
                                "criterion": key,
                                "group": group,
                                "n": row["n"],
                                "method": method,
                                "deterministic": data["deterministic"]["mean"],
                                "alternate": data[method]["mean"],
                                "difference": diff["difference"],
                                "lower95": diff["interval"][0],
                                "upper95": diff["interval"][1],
                                "lower": diff["practical"][0],
                                "close": diff["practical"][1],
                                "higher": diff["practical"][2],
                            }
                        )
    return rows


def html(info: dict, trials: list, models: dict, image: bytes) -> str:
    """Embed validated data without treating any equation as HTML or code."""
    packed = _json({"info": info, "trials": trials, "models": models})
    safe = (
        packed.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    )
    return (
        (HERE / "coverage_report.html")
        .read_text()
        .replace("<!--FIGURE-->", base64.b64encode(image).decode())
        .replace("<!--DATA-->", safe)
    )


def export(root: Path, folder: Path) -> Path:
    """Package the full comparison, the evaluator evidence and no raw replies."""
    info, trials = coverage_stats.analyze(folder)
    models = _models(root, folder, trials)
    info["rates"] = rate_counts(info["laws"], trials)
    image = coverage_figure.make(info)
    note = HERE.parents[1] / "docs" / NOTE
    pilot = sealed_read(folder / "pilot/summary.json")
    pilot_plan = sealed_read(folder / "pilot/plan.json")
    if pilot["plan"] != pilot_plan["artifact_sha256"] or pilot_plan["code"][
        0
    ] != content_hash(Path(coverage_pilot.__file__).read_text()):
        raise ValueError("Changed pilot audit")
    info["pilot"] = pilot["groups"]
    files = {
        "REPORT.html": html(info, trials, models, image).encode(),
        "coverage.png": image,
        "equations.csv": report.csv_bytes(equations(info["laws"])),
        "pilot.csv": report.csv_bytes(
            [r | {"identity": _json(r["identity"])} for r in pilot["rows"]]
        ),
        "trials.csv": report.csv_bytes(
            [
                r
                | {"fitted_terms": _json(r["fitted_terms"]), "terms": _json(r["terms"])}
                for r in trials
            ]
        ),
        "comparisons.csv": report.csv_bytes(comparisons(info["tables"])),
        "summary.json": _json(info).encode(),
        "fitted-equations.json": _json(models).encode(),
        NOTE: note.read_bytes(),
    }
    for key in (
        "main/plan",
        "main/blocks",
        "main/catalogue",
        "repeat/catalogue",
        "comparison/llm-0",
        "sources/summary",
        "replay/summary",
        "controls/summary",
    ):
        files[key.replace("/", "-") + ".json"] = _json(
            sealed_read(folder / (key + ".json"))
        ).encode()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, data in sorted(files.items())
    ).encode()
    path = folder / "report"
    archive = folder / "expansion-coverage.zip"
    with _lock(path), ZipFile(archive, "w") as bundle:
        for name, data in sorted(files.items()):
            (path / name).write_bytes(data)
            bundle.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    return archive


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    archive = export(args.root, args.folder)
    print(archive, hashlib.sha256(archive.read_bytes()).hexdigest())
