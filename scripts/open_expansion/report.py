"""Create an offline interactive report and machine-readable, post-selection data."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import arguments, assess, domain, experiment, novelty, results, simulator

TEMPLATE = Path(__file__).with_name("report.html")
DOCS = experiment.PLAN.parent


def _text(x) -> str:
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _csv(rows: list[dict]) -> bytes:
    """Only controlled identifiers and numeric columns are written to spreadsheets."""
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, sorted(set().union(*(r.keys() for r in rows))))
    w.writeheader()
    for r in rows:
        if any(
            isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
            for v in r.values()
        ):
            raise ValueError("Unexpected free text in a numeric CSV")
        w.writerow(r)
    return buf.getvalue().encode()


def _encode(a: np.ndarray) -> str:
    """The interactive curves use 32 bits. All summaries retain double precision."""
    x = np.asarray(a, dtype="<f4")
    if not np.isfinite(x).all():
        raise ValueError("Cannot draw a nonfinite curve")
    return base64.b64encode(x.tobytes()).decode("ascii")


def _trace(item: dict, box: dict, rows: list[dict]) -> tuple[dict, dict]:
    design = assess._layout(box, rows, 32)
    obs = np.array([r["targets"]["y"] for r in rows])
    raw = {"observed": obs, "time": np.array(rows[0]["time"])}
    for name in design.names:
        raw[name] = np.array([r["inputs"][name] for r in rows])
    seen = {}
    link = {}
    for draw, entry in item["draws"].items():
        link[draw] = {}
        for method, model in entry["models"].items():
            score = entry["scores"][method]
            if score["status"] != "ok":
                continue
            key = content_hash(model)
            if key not in seen:
                y = np.array(design.predict(obs[:, 0].tolist(), model))
                values = np.mean(((y - obs[:, 1:]) / box["scale"]) ** 2, axis=1)
                np.testing.assert_allclose(
                    values, score["events"], atol=2e-12, rtol=1e-7
                )
                seen[key] = "p" + str(len(seen))
                raw[seen[key]] = np.column_stack((obs[:, 0], y))
            link[draw][method] = seen[key]
    return {
        "links": link,
        "series": {k: _encode(x) for k, x in raw.items()},
        "length": obs.shape[1],
        "count": obs.shape[0],
    }, raw


def safe_json(data: dict) -> str:
    """No free text, including an invalid mathematical proposal, becomes HTML."""
    return (
        _text(data)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )


def render(bundle: dict, visuals: dict) -> bytes:
    source = TEMPLATE.read_text()
    if source.count("<!--EVIDENCE-->") != 1:
        raise ValueError("Template changed")
    payload = safe_json(
        {"summary": bundle["summary"], "models": bundle["models"], "traces": visuals}
    )
    return source.replace("<!--EVIDENCE-->", payload).encode()


def archive(files: dict[str, bytes]) -> bytes:
    """Stable member order and timestamps, without raw provider receipts."""
    buf = io.BytesIO()
    with zipfile.ZipFile(
        buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, (2026, 12, 21, 0, 0, 0))
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue()


def checks(files: dict[str, bytes]) -> bytes:
    return "".join(
        f"{hashlib.sha256(f).hexdigest()}  {name}\n"
        for name, f in sorted(files.items())
    ).encode()


def replays(root: Path, report: dict) -> dict[str, bytes]:
    """Append post-hoc series under separate names, preserving all original values."""
    files = {}
    summary, models = report["summary"], report["models"]
    for name, loc in (("domain", domain.FOLDER), ("arguments", arguments.FOLDER)):
        path = root / loc / "audit.json"
        if not path.exists():
            continue
        data = sealed_read(path)
        if (
            data["scores"] != summary["scored"]
            or data["choices"]
            != sealed_read(path.with_name("choices.json"))["artifact_sha256"]
        ):
            raise ValueError("Replay belongs to another score or training ledger")
        files[name + ".json"] = (_text(data) + "\n").encode()
        if name == "domain":
            summary[name] = {
                k: v for k, v in data.items() if k not in ("changes", "excluded")
            }
            summary[name]["excluded_count"] = len(data["excluded"])
            summary[name]["changes"] = []
            for r in data["changes"]:
                k, j, m = r["case"], r["draw"], r["method"]
                d = models[k]["draws"][j]
                if d["scores"][m] != r["nominal"]:
                    raise ValueError("Original score changed after training guard")
                d["models"]["guarded_" + m] = r["model"]
                d["scores"]["guarded_" + m] = r["guarded"]
                summary[name]["changes"].append({"case": k, "draw": j, "method": m})
            continue
        if data["domain"] != summary.get("domain", {}).get("artifact_sha256"):
            raise ValueError("Argument experiment used a different divisor check")
        summary[name] = data["summary"]
        for r in data["rows"]:
            requested = r["draw"] == arguments.EXTRA
            draw = novelty.DRAW if requested else r["draw"]
            d = models[r["case"]]["draws"][draw]
            m = "requested_arguments" if requested else "arguments"
            if m in d["scores"]:
                raise ValueError("Repeated argument replay")
            d["models"][m] = r["winner"]
            d["scores"][m] = r["score"]
            d[m + "_names"] = r["proposed"]
        for case in models.values():
            for j, d in case["draws"].items():
                if "arguments" not in d["scores"] or (
                    j == novelty.DRAW and "requested_arguments" not in d["scores"]
                ):
                    raise ValueError("Missing argument control")
    return files


def build(root: Path, folder: Path, *, include_study_note: bool = False) -> dict:
    seal, records = assess.load(root)
    report = results.all_results(records)
    summary = report["summary"]
    summary["scored"] = seal["artifact_sha256"]
    if (root / "history.json").exists():
        summary["history"] = sealed_read(root / "history.json")
    notation = sealed_read(root / "notation" / "audit.json")
    if (
        notation["scores"] != seal["artifact_sha256"]
        or notation["plan"]
        != sealed_read(root / "notation" / "choices.json")["artifact_sha256"]
    ):
        raise ValueError("Different notation run")
    summary["notation"] = notation["summary"]
    visuals, files, arrays = {}, replays(root, report), {}
    files["notation.json"] = (_text(notation) + "\n").encode()
    events = []
    for key, case in report["models"].items():
        i = int(key.split("-")[-1])
        rows = simulator.simulate(i, forecast=True)
        view, raw = _trace(case, records[key]["box"], rows)
        visuals[key] = view
        for name, arr in raw.items():
            tmp = io.BytesIO()
            np.save(tmp, arr, allow_pickle=False)
            arrays[key + "_" + name + ".npy"] = tmp.getvalue()
        for k, d in case["draws"].items():
            for m, s in d["scores"].items():
                for j in range(len(rows)):
                    events.append(
                        {
                            "case": key,
                            "draw": int(k),
                            "method": m,
                            "schedule": j,
                            "status": s["status"],
                            "nmse": s["events"][j] if s["status"] == "ok" else None,
                            "curve": view["links"][k].get(m, ""),
                        }
                    )
    files["REPORT.html"] = render(report, visuals)
    files["forecasts.npz"] = archive(arrays)
    files["events.csv"] = _csv(events)
    for k, v in report.items():
        if k in ("fits", "calls", "prompt_pairs"):
            files[k + ".csv"] = _csv(v)
        else:
            files[k + ".json"] = (_text(v) + "\n").encode()
    notes = ["PLAN", "NUMERICS", "ACCESS", "NOVELTY", "NOTATION"]
    for key in ("domain", "arguments"):
        if key in summary:
            notes.append(key.upper())
    if include_study_note:
        results_note = (DOCS / "PHASE_C_OPEN_EXPANSION_RESULTS.md").read_text()
        if (
            summary["scored"] not in results_note
            or summary.get("domain", {}).get("artifact_sha256", "-missing-")
            not in results_note
            or "arguments.json" not in files
            or json.loads(files["arguments.json"])["artifact_sha256"]
            not in results_note
        ):
            raise ValueError("Study note does not match these three result ledgers")
        notes.append("RESULTS")
    for name in notes:
        doc = DOCS / f"PHASE_C_OPEN_EXPANSION_{name}.md"
        files[doc.name] = doc.read_bytes()
    files["README.md"] = Path(__file__).with_name("package.md").read_bytes()
    files["MANIFEST.sha256"] = checks(files)
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (folder / name).write_bytes(data)
    files["open-expansion.zip"] = archive(files)
    (folder / "open-expansion.zip").write_bytes(files["open-expansion.zip"])
    (folder / "SHA256SUMS").write_bytes(checks(files))
    return locks.plain(
        {
            "source": seal["artifact_sha256"],
            "events": len(events),
            "archive_bytes": len(files["open-expansion.zip"]),
            "cases": len(visuals),
        }
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--include-study-note", action="store_true")
    args = cli.parse_args()
    print(build(args.root, args.folder, include_study_note=args.include_study_note))
