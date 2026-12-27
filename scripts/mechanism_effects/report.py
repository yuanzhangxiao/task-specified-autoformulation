"""Render the numerical census and every reviewed fit as one offline HTML report."""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from . import evidence, figure, verify


def serialize(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def encoded(binary: bytes):
    return base64.b64encode(binary).decode("ascii")


def arrays(x):
    """Encode plotting arrays. Full precision is archived separately."""
    if isinstance(x, list) and x and isinstance(x[0], (int, float)):
        a = np.asarray(x, dtype="<f4")
        if not np.isfinite(a).all():
            raise ValueError("Cannot display this numerical range at single precision")
        return encoded(a.tobytes())
    if isinstance(x, list):
        return [arrays(v) for v in x]
    if isinstance(x, dict):
        return {k: arrays(v) for k, v in x.items()}
    return x


def stories(data, series):
    """Choose the illustration after all fits, effects and decisions have been fixed."""
    out = []
    layout = figure.labels()
    for category in ("controlled", "opposition"):
        k, s, t = layout["pairs"][category]
        event, row = figure.example(data, series, k, s, t)
        index = next(
            i
            for i, e in enumerate(series[k]["events"])
            if e["trajectory_id"] == event["trajectory_id"]
        )
        i = int(np.argmin(row["free"][1:])) + 1
        at = event["time"][i]
        text = (
            f"At time {at:g}, increasing F6P supply raises the ADP rate by "
            f"{row['via'][i]:.3f} per unit change while ADP follows its reference."
            f" With all states free, the ADP level response is {row['free'][i]:+.3f}."
            " Its sign reverses within eight schedules."
        )
        if category == "opposition":
            text = (
                f"At time {at:g}, the voltage sensitivity to bias current is "
                f"{row['frozen'][i]:+.3f} with phase motion blocked. Phase contributes "
                f"{row['contrast'][i]:+.3f}, giving {row['free'][i]:+.3f}."
                " Voltage drives phase, so current can act through phase indirectly."
            )
        out.append(
            {
                "k": k,
                "source": s,
                "target": t,
                "index": index,
                "name": event["trajectory_id"],
                "focus": i,
                "text": text,
            }
        )
    return out


def payload(data, series, summary):
    labels = figure.labels()
    if labels["names"].keys() != data["cases"].keys():
        raise ValueError("Editorial names differ from experiment roster")
    labels["order"] = list(labels["names"])
    result = {
        "scores": data["scores"],
        "studies": data["controls"],
        "summary": summary,
        "labels": labels,
        "examples": stories(data, series),
        "cases": {},
    }
    for k, c in data["cases"].items():
        models = {}
        for slot, r in series[k]["models"].items():
            old = c["models"][slot]
            traced = r["trace"]
            matches = [{**p, "series": arrays(p["series"])} for p in traced["rows"]]
            models[slot] = {
                **{name: obj for name, obj in old.items() if name != "equation"},
                "predicted": arrays(r["predicted"]),
                "trace": {**traced, "rows": matches},
            }
        result["cases"][k] = {
            **c,
            "models": models,
            "events": arrays(series[k]["events"]),
        }
    return result


def html(data, series, summary, images):
    here = Path(__file__).parent
    txt = (here / "reader.html").read_text()
    code = (here / "reader.js").read_text()
    for tag in ["comparison", "rivalry"]:
        txt = txt.replace("@@" + tag.upper() + "@@", encoded(images[tag + ".png"]))
    # Only the application source goes in the script. Embedded prompts, equations,
    # labels and external judgments are data and are escaped again on display.
    raw = serialize(payload(data, series, summary)).decode().replace("<", "\\u003c")
    return txt.replace("@@CODE@@", code).replace("@@DATA@@", raw).encode()


def records(data):
    labels = figure.labels()["names"]
    for k, c in data["cases"].items():
        for s, fit in sorted(c["models"].items()):
            info = {
                "system": labels[k],
                "case": k,
                "slot": s,
                "selected": fit["selected"],
                "structure": fit["signature"],
                "training_nmse": fit["training"],
                "automatic_endorsement": fit["old"]["supported"],
                "prior_ai_review": fit.get("review", {}).get("verdict"),
            }
            yield info, c, fit


def measurements(data):
    for info, c, fit in records(data):
        for p in fit["pairs"]:
            measures = p["measurements"].copy()
            if p["decomposition"]:
                for k in ("relay", "return"):
                    measures[k] = p["decomposition"]["stats"][k]
            for name, m in measures.items():
                yield info | {
                    "source": c["names"][p["source"]],
                    "target": c["names"][p["target"]],
                    "controlled_endpoint": fit["endpoint"],
                    "quantity": name,
                    **p["bounds"].get(name, {"bound": None, "onset": None}),
                    **{
                        k: m[k]
                        for k in (
                            "direction",
                            "min",
                            "max",
                            "positive",
                            "negative",
                            "other",
                            "mesh",
                            "floor",
                        )
                    },
                    **{"events_" + k: v for k, v in m["event_counts"].items()},
                    "substeps": fit["steps"],
                    "extra_grid_check": "grid_check" in fit,
                    "precision_check": "precision_check" in fit,
                }


def companions(data):
    for info, c, fit in records(data):
        for item in fit["companions"]:
            yield (
                info
                | {k: v for k, v in item.items() if k != "effect"}
                | {
                    "from_name": c["names"][item["source"]],
                    "to_name": c["names"][item["target"]],
                    **{
                        k: item.get("effect", {}).get(k)
                        for k in (
                            "quantity",
                            "request",
                            "analytic",
                            "grid",
                            "bound",
                            "onset",
                            "direction",
                        )
                    },
                }
            )


def control_rows(data):
    for r in data["controls"]:
        estimate = r["estimate"]
        proof = estimate["certificate"]
        yield {
            "id": r["input"]["id"],
            "states": len(r["input"]["b"]),
            **{
                k: proof[k] for k in ("identity", "initial", "global", "order", "proof")
            },
            **{
                "reference_" + k: r["answer"][k]
                for k in ("identity", "initial", "global")
            },
            "instantaneous": estimate["point"],
            **estimate["graph"],
            "transformed_last": estimate["transformed_graph"]["last"],
        }


def csv_bytes(rows):
    """Quote text that spreadsheet software could treat as a formula."""
    buf = io.StringIO(newline="")
    stream = None
    for row in rows:
        if stream is None:
            stream = csv.DictWriter(buf, fieldnames=list(row), lineterminator="\n")
            stream.writeheader()
        stream.writerow(
            {
                k: (
                    "'" + v
                    if isinstance(v, str)
                    and v.lstrip().startswith(("=", "+", "-", "@"))
                    else v
                )
                for k, v in row.items()
            }
        )
    return buf.getvalue().encode()


def save(path: Path, value: bytes):
    """Publish complete report derivatives atomically. Raw receipts stay immutable."""
    if path.is_symlink():
        raise ValueError("Linked deliverable")
    if path.exists() and path.read_bytes() == value:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(value)
    os.replace(f.name, path)


def make(data, series, dest: Path):
    dest.mkdir(exist_ok=True, parents=True)
    summary = verify.counts(data)
    print("checked training curves", verify.validate_curves(data, series), flush=True)
    raw = {"evidence.json": serialize(data), "curves.json": serialize(series)}
    images = {
        "comparison.png": figure.comparison(data, series),
        "rivalry.png": figure.rivalry(data, series),
    }
    for name, v in raw.items():
        save(dest / name, v)
    pages = html(data, series, summary, images)
    docs = images | {
        "summary.json": json.dumps(
            summary, sort_keys=True, indent=2, allow_nan=False
        ).encode(),
        "effects.csv": csv_bytes(measurements(data)),
        "proposals.csv": csv_bytes(companions(data)),
        "controls.csv": csv_bytes(control_rows(data)),
        "REPORT.html": pages,
    }
    for name, v in docs.items():
        save(dest / name, v)
    print(json.dumps(summary["totals"], sort_keys=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ["base", "archive", "folder", "controls", "reviews"]:
        cli.add_argument(k, type=Path)
    args = cli.parse_args()
    computed, rollouts = evidence.compile_data(
        args.base, args.archive, args.folder, args.controls, args.reviews
    )
    make(computed, rollouts, args.folder)
