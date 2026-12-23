"""Export the paper's figures and tidy source tables from authenticated records."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib
import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_ablations import verify_export
from scripts.formal_evaluation import identity as ids
from scripts.orion_grouped.cold import separate

from . import evidence

PAPER = "19b04dcdcb7c399c74916bc2b4e91fbf46620569135be737b9c67a7afe09dffa"
NOTES = ("PHASE_C_PAPER", "PHASE_C_PAPER_GAPS", "PHASE_C_FAST_INPUTS")


def _csv(path: Path, rows: Iterable[dict]):
    items = list(rows)
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
        w.writeheader()
        for item in items:
            w.writerow(
                {
                    k: json.dumps(v) if isinstance(v, list | dict) else v
                    for k, v in item.items()
                }
            )


def _t2(archive: ZipFile) -> dict:
    labels = {
        r["variant"]: r["event"]
        for r in evidence.rows(archive, "events")
        if "t2_canonical_named_" in r["variant"]
        and r["protocol"] == "test_meal_180g_t0"
    }
    return {
        "A   Insulin change with infusion": [
            r
            for r in evidence.rows(archive, "supplement_series")
            if r["active_split"] == "test" and r["variant"] in labels
        ],
        "B   Insulin after the 180 g meal": [
            r
            for r in evidence.rows(archive, "forecasts")
            if labels.get(r["variant"]) == r["event"] and r["target"] == "I"
        ],
    }


def _tables(dst: Path, report: dict, test: Path, ablation: Path):
    roster = report["forecast"]["variants"]
    coverage = report["forecast"]["overlap"]
    covered = set(coverage["panels"])
    _csv(
        dst / "coverage.csv",
        (
            {
                "variant": r["variant"],
                "panel": r["panel"],
                "label": r["label"],
                "presentation": r["presentation"],
                "test_nmse": r["test_nmse"],
                "public_document": coverage["documents"][r["variant"]],
                "panel_in_plans": int(r["panel"] in covered),
                "matching_plans": coverage["matches"][r["variant"]],
            }
            for r in roster
        ),
    )
    _csv(
        dst / "blind.csv",
        ({"decision": k, **v} for k, v in report["assessment"]["blind"].items()),
    )
    with ZipFile(ablation) as archive:
        for k in ["prefit", "summary", "by_panel"]:
            (dst / ("validation-" + k + ".csv")).write_bytes(archive.read(k + ".csv"))
    with ZipFile(test) as archive:
        for k in ["groups", "variants", "events", "supplement"]:
            (dst / ("official-" + k + ".csv")).write_bytes(archive.read(k + ".csv"))
        series = _t2(archive)
    for key, records in zip(("infusion", "meal"), series.values(), strict=True):
        _csv(dst / (key + ".csv"), records)
    return series


def _traces(events: dict):
    for name, d in sorted(events.items()):
        for i, t in enumerate(d["time"]):
            m, x, v = d["hidden"][i]
            yield {
                "protocol": name,
                "time": t,
                "input": d["input"][i],
                "observed": d["measured"][i],
                "hard": d["forecast"][i],
                "easy": d["other_forecast"][i],
                "hard_m": m,
                "hard_x": x,
                "hard_v": v,
                **{f"easy_sensor_{key}": a[i] for key, a in d["auxiliaries"].items()},
            }


def _summary(events: dict, readout: dict):
    cols = (
        "event",
        "nmse",
        "other_nmse",
        "max_error",
        "max_drive",
        "min_drive",
        "minimum_max_error",
        "witness",
        "thirds",
        "last_share",
        "last_forecast_sd",
        "last_observed_sd",
        "last_observed_drive",
        "last_forecast_drive",
        "final_error_from_past",
        "final_error_from_last_third",
        "stage_replay_error",
    )
    for name, d in sorted(events.items()):
        rec = {k: d[k] for k in cols}
        h = np.asarray(d["hidden"])
        pre = (h[500:550] * readout["slopes"]).mean(0)
        yield {"protocol": name, **rec, "window_50_55_m_x_v_terms": pre.tolist()}


def _notes(dst: Path):
    """Keep local navigation and render references to checkout files as code paths."""
    docs = ids.PROJECT / "docs"

    def target(m):
        title, url = m.groups()
        if url in {f"{k}.md" for k in NOTES}:
            return m[0]
        path = url.removeprefix("../") if url.startswith("../") else "docs/" + url
        return f"{title} (`{path}`)"

    for name in NOTES:
        md = (docs / (name + ".md")).read_text()
        (dst / (name + ".md")).write_text(
            re.sub(r"\[([^\]]+)\]\(([^)]+)\)", target, md)
        )


def _publish(src: Path, out: Path):
    hashes = {}
    for item in sorted(src.iterdir()):
        target = out / item.name
        digest = ids.sha(item)
        if target.is_symlink() or (target.exists() and ids.sha(target) != digest):
            raise ValueError(f"Changed export. Use a fresh directory for {target}")
        if not target.exists():
            item.replace(target)
        hashes[target.name] = ids.sha(target)
    return hashes


def build(results: Path, device: Path, test: Path, ablation: Path, out: Path):
    separate(out, [results, device, test, ablation])
    record = ids.read(results / "paper.json", PAPER)
    info, events, matches = evidence.device_inputs(device)
    pins = json.loads(verify_export.PINS.read_bytes())
    if ids.sha(test) != evidence.TEST or ids.sha(ablation) != pins["archive"]:
        raise ValueError("Unrecognized archives")
    matplotlib.use("Agg")
    from . import figures

    with _lock(out), TemporaryDirectory(dir=out) as temp:
        folder = Path(temp)
        _notes(folder)
        series = _tables(folder, record, test, ablation)
        _csv(folder / "device-traces.csv", _traces(events))
        _csv(folder / "device-scores.csv", _summary(events, info["readout"]))
        _csv(folder / "matched-windows.csv", matches)
        figures.draw(folder, events, matches, series)
        (folder / "paper.json").write_bytes((results / "paper.json").read_bytes())
        guide = Path(__file__).with_name("README.md").read_text()
        (folder / "README.md").write_text(guide.replace("](../../docs/", "]("))
        for item in ("tables.tex", "figures.tex", "check.py"):
            source = Path(__file__).with_name(item)
            (folder / item).write_bytes(source.read_bytes())
        hashes = _publish(folder, out)
        return ids.write(
            out / "sources.json",
            {
                "paper": PAPER,
                "post_score": True,
                "archives": {
                    "TEST.zip": evidence.TEST,
                    "COMPARISONS.zip": pins["archive"],
                    "EVIDENCE.zip": evidence.ASSESSMENT,
                },
                "plans": evidence.BASELINE,
                "files": hashes,
            },
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("results", "device", "test", "ablation", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    print(build(**vars(ap.parse_args()))[ids.DIGEST])


if __name__ == "__main__":
    main()
