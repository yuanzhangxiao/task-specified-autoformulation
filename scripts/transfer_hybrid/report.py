"""Render a local offline dashboard and numerical CSV files from verified scores."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import compare, issue, render, train
from . import records as r


def entries(root: Path, digest: str):
    summary = ids.read(root / "summary.json", digest)
    scores = ids.read(root / "scores.json", summary["scores"])
    packet, history = train.open_run(root, scores["design"], scores["decisions"])
    manifest = ids.read(root / "issued.json", scores["issued"])
    states = ids.read(root / "states.json", history["states"])["rows"]
    ids.exact(scores["cases"], set(packet["cases"]))
    counts = Counter(t["system"] for t in scores["cases"].values())
    material = []
    models = {}
    for key, data in scores["cases"].items():
        dec = ids.read(root / "decisions" / (key + ".json"), history["results"][key])
        spec = packet["cases"][key]
        cmd = r.request(root, key, spec)
        labels = issue.names(dec)
        curves = r.load(
            root / "issued" / (key + ".npz"), manifest["cases"][key]["arrays"], *labels
        )
        (y,) = r.load(root / "vault" / (key + ".npz"), spec["answers"], "y")
        view = render.case(
            data,
            key,
            spec["description"],
            cmd,
            y,
            dict(zip(labels, curves, strict=True)),
            dec,
            states,
        )
        view["outputCount"] = counts[data["system"]]
        material.append(view)
        models[key] = {
            k: view[k]
            for k in ("task", "scale", "profiles", "exact", "proposals", "forms")
        } | {"dt": data["dt"], "system": data["system"], "output": data["output"]}
    material.sort(
        key=lambda t: (
            compare.STRATA.index(t["data"]["group"]),
            t["data"]["system"],
            t["data"]["output"],
        )
    )
    return {
        "summary": summary,
        "cases": material,
        "digest": digest,
        "seeds": list(r.SEEDS),
    }, models


def csv_data(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, list(rows[0]))
    writer.writeheader()
    for v in rows:
        if any(
            isinstance(s, str) and s.lstrip().startswith(("=", "+", "-", "@"))
            for s in v.values()
        ):
            raise ValueError("Unsafe string in numerical export")
        writer.writerow(v)
    return stream.getvalue().encode()


def exports(bundle):
    rows = []
    events = []
    for case in bundle["cases"]:
        info = case["data"]
        base = {
            "system": info["system"],
            "cohort": info["group"],
            "output": info["output"] + 1,
        }
        for seed in r.SEEDS:
            for arm in r.ARMS:
                tag = train.name(arm, seed)
                a = info["answers"][tag]
                ref = base | {"seed": seed, "arm": arm}
                rows.append(
                    ref
                    | {
                        "nmse": a["score"]["mean"],
                        "same_trial_nmse": a["prefix"]["mean"],
                        "train_nmse": a["training"],
                        "selection_nmse": a["selection"],
                        "states": a["states"],
                        "terms": a["terms"],
                        "complexity": a["cost"],
                        "trials": a["charges"]["calls"],
                        "same_trial_cap": info["common"],
                        "slots": a["charges"]["slots"],
                        "sponsored_terms": a["profile"]["survived"],
                        "additional_maps": a["profile"]["extra_distinct"],
                        "fallback_records": len(a["issues"]),
                        "alternative": bool(a["alternative"]),
                        "case": case["key"],
                    }
                )
                for j, (x, y) in enumerate(
                    zip(a["score"]["events"], a["prefix"]["events"], strict=True)
                ):
                    events.append(
                        ref | {"record": j + 1, "nmse": x, "same_trial_nmse": y}
                    )
    systems = []
    for d in bundle["summary"]["systems"]:
        systems.append(
            {
                "system": d["system"],
                "cohort": d["group"],
                "outputs": d["outputs"],
                **{k + "_" + a: d[k][a] for k in compare.METHODS for a in r.ARMS},
            }
        )
    return {
        "systems.csv": csv_data(systems),
        "paired.csv": csv_data(rows),
        "records.csv": csv_data(events),
    }


def dashboard(bundle: dict):
    """Treat every model-provided string as inert data, even in the HTML parser."""
    text = json.dumps(bundle, allow_nan=False, separators=(",", ":"), ensure_ascii=True)
    for character in "<>&":
        text = text.replace(character, f"\\u{ord(character):04x}")
    layout = (r.HERE / "exhibit.html").read_text(encoding="utf-8")
    script = (r.HERE / "exhibit.js").read_text(encoding="utf-8")
    if (
        layout.count("@@DATA@@") != 1
        or layout.count("@@ANALYSIS@@") != 1
        or "</script" in script.lower()
    ):
        raise ValueError("Invalid layout")
    return layout.replace("@@ANALYSIS@@", script).replace("@@DATA@@", text).encode()


def write(root: Path, digest: str, output: Path):
    data, models = entries(root, digest)
    packages = exports(data) | {
        "REPORT.html": dashboard(data),
        "models.json": (
            json.dumps(
                models, ensure_ascii=True, indent=2, allow_nan=False, sort_keys=True
            )
            + "\n"
        ).encode(),
    }
    output.mkdir(parents=True, exist_ok=True)
    checks = {}
    for name, content in packages.items():
        path = output / name
        code = hashlib.sha256(content).hexdigest()
        if path.is_symlink() or (path.exists() and ids.sha(path) != code):
            raise ValueError("Report differs. Choose a new output directory.")
        if not path.exists():
            with path.open("xb") as f:
                f.write(content)
        checks[name] = code
    files = r.sources("render", "report") | {
        k: ids.sha(r.HERE / k) for k in ("exhibit.js", "exhibit.html")
    }
    return ids.write(
        output / "manifest.json",
        {"summary": digest, "sections": checks, "sources": files},
    )[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("summary")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    print(write(args.root, args.summary, args.output))
