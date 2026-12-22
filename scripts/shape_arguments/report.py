"""Publish and check a self-contained equation and forecast browser."""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path
from statistics import fmean

import numpy as np

from scripts.open_expansion import formula
from scripts.open_expansion import report as portable

from . import audit, bundle, metrics, packets, policies

TEMPLATE = Path(__file__).with_name("viewer.html")
SERIES = ("observed", "time", "u", "v")
IN_VIEW = (
    "starting",
    "lm_fixed",
    "lm_random",
    "lm_shape",
    "preset_shape",
    "preset_fixed",
    "combined",
    "library_shape",
    "library_combined",
    "compete",
    "known_operation",
    "supplied",
)


def read(path: Path) -> dict[str, bytes]:
    """Check every member before decoding any artifact."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive names")
        parts = {name: archive.read(name) for name in names}
    expected = parts.pop("MANIFEST.sha256")
    if expected != portable.checks(parts):
        raise ValueError("Archive checksum mismatch")
    return parts


def _traces(npz, k: str, item: dict) -> tuple[dict, dict]:
    name = k + "_"
    needed = set(SERIES)
    needed.update(p for v in item["links"].values() for p in v.values())
    arrays = {n: npz[name + n] for n in needed}
    n, length = arrays["observed"].shape
    shown = set(SERIES)
    shown.update(
        p for v in item["links"].values() for m, p in v.items() if m in IN_VIEW
    )
    lines = {p: portable._encode(arrays[p]) for p in sorted(shown)}
    return {"n": n, "length": length, "lines": lines}, arrays


def _model(model: dict) -> dict:
    form = {"beta": model["beta"], "terms": []}
    for t in model["terms"]:
        form["terms"].append(
            {k: t[k] for k in ("family", "arguments", "theta", "scales", "source")}
            | {
                "center": t.get("center", 0.0),
                "letters": formula.compile_form(t["family"]).parameters,
            }
        )
    return form


def _case(item: dict, rankings: dict, trace: dict) -> dict:
    """Keep model and training-probe details separate from the generated law."""
    draws = {}
    for j, d in item["draws"].items():
        menu = d["slots"]["lm_shape"]
        ops = []
        selected = {
            t["family"]
            for t in d["models"]["lm_shape"]["terms"]
            if t["source"] == "expansion"
        }
        for i, text in enumerate(d["operations"]):
            by_name = {s["template"]: s["score"] for s in rankings[text]["ranking"]}
            ops.append(
                {
                    "text": text,
                    "status": rankings[text]["status"],
                    "top": [
                        {
                            "arg": s["template"],
                            "score": by_name.get(s["template"]),
                            "retained": s["family"] in selected,
                        }
                        for s in [menu[i], menu[i + 3]]
                    ],
                }
            )
        draws[j] = {
            "seed": d["seed"],
            "status": d["status"],
            "ops": ops,
            "methods": {
                m: {
                    "model": _model(d["models"][m]),
                    "forecast": item["links"][j].get(m),
                    "loss": d["scores"][m]["nmse"],
                    "events": d["scores"][m]["events"],
                    "rate": d["scores"][m].get("relative_rate"),
                }
                for m in IN_VIEW
            },
        }
    return trace | {
        "pair": item["pair"],
        "draws": draws,
        "expression": item["expression"],
        "params": item["parameters"],
        "gain": item["law"]["gain"],
    }


def _public(data: dict) -> dict:
    for trial in data["cases"].values():
        target = trial["target"]
        for r in trial["events"]:
            obs = np.asarray(r["observed"])
            if any(obs[0] != r[m][0] for m in trial["scores"]):
                raise ValueError("Changed target at the start of a training rollout")
        sd = float(np.std(np.concatenate([r["observed"] for r in trial["events"]])))
        for m, r in trial["scores"].items():
            errors = [
                float(
                    np.mean(
                        np.square(
                            (np.asarray(t[m])[1:] - np.asarray(t["observed"])[1:]) / sd
                        )
                    )
                )
                for t in trial["events"]
            ]
            np.testing.assert_allclose(fmean(errors), r["nmse"], atol=1e-12, rtol=1e-10)
            r["events"] = errors
            if target not in trial["equations"][m]["equations"]:
                raise ValueError("Missing target equation")
        trial["example"] = int(
            np.argmax([np.ptp(r["observed"]) for r in trial["events"]])
        )
        trial["events"] = [
            {
                "id": r["id"],
                "lines": {k: portable._encode(t) for k, t in r.items() if k != "id"},
            }
            for r in trial["events"]
        ]
    return data


def material(files: dict[str, bytes]) -> dict:
    """Reconstruct the full event table from the portable archive alone."""

    def get(name):
        return json.loads(files[name + ".json"])

    scores = get("summary")
    items = get("models")
    rankings = get("rankings")
    visual, csv = {}, []
    with np.load(io.BytesIO(files["forecasts.npz"]), allow_pickle=False) as arrays:
        for k, item in items.items():
            audit.check_law(item)
            meta, raw = _traces(arrays, k, item)
            csv.extend(bundle.event_rows(k, item, raw))
            visual[k] = _case(item, rankings[k], meta)
            for method in (*metrics.METHODS, "compete"):
                pool = policies.NULLS if method == metrics.SHUFFLED else (method,)
                vals = [
                    d["scores"][m]["nmse"] for d in item["draws"].values() for m in pool
                ]
                mean = (
                    scores["per_case"][k][method]
                    if method == "compete"
                    else scores["cases"][k]["means"][method]
                )
                if None in vals:
                    if mean is not None:
                        raise ValueError("Hidden failure")
                else:
                    np.testing.assert_allclose(
                        fmean(vals), mean, atol=2e-12, rtol=1e-10
                    )
    # CSV order is a presentation choice. Verify every row with multiplicities.
    if sorted(portable._csv(csv).splitlines()) != sorted(
        files["events.csv"].splitlines()
    ):
        raise ValueError("Missing or mismatched event score")
    return {"summary": scores, "visual": visual, "public": _public(get("training"))}


def render(data: dict) -> bytes:
    text = TEMPLATE.read_text()
    if text.count("<!--DATA-->") != 1:
        raise ValueError("Expected one display placeholder")
    return text.replace("<!--DATA-->", portable.safe_json(data)).encode()


def publish(folder: Path, with_note: bool = False) -> dict:
    files = read(folder / "evidence.zip")
    data = material(files)
    html = render(data)
    docs = packets.PLAN.parent
    plans = ["PLAN", "CONTROLS", "TRANSFER"]
    if with_note:
        plans.append("RESULTS")
    for tag in plans:
        doc = docs / ("PHASE_C_SHAPE_ARGUMENTS_" + tag + ".md")
        files[doc.name] = doc.read_bytes()
    files["README.md"] = TEMPLATE.with_name("archive.md").read_bytes()
    files["REPORT.html"] = html
    files["MANIFEST.sha256"] = portable.checks(files)
    package = portable.archive(files)
    archive = folder / "shape-arguments-20261222.zip"
    dest = folder / "report"
    dest.mkdir(parents=True, exist_ok=True)
    tmp = folder / "report.partial"
    tmp.write_bytes(package)
    if read(tmp)["REPORT.html"] != html:
        raise ValueError("Display missing from archive")
    tmp.replace(archive)
    for name in (
        "REPORT.html",
        "summary.json",
        "equations.csv",
        "README.md",
        "example.json",
        "example-arguments.json",
        "packet-schema.json",
    ):
        (dest / name).write_bytes(files[name])
    return {
        "archive": str(archive),
        "html": str(dest / "REPORT.html"),
        "bytes": len(package),
        "equations": len(data["visual"]),
        "variants": len(data["public"]["cases"]),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--with-note", action="store_true")
    args = cli.parse_args()
    print(json.dumps(publish(args.folder, args.with_note), indent=2))
