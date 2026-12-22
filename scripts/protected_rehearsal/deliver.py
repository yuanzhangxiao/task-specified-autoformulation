"""Seal the model archive and issue every forecast before scoring the portfolio."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.curve_families import parents
from scripts.forecast_all import score
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.phase_c_run import portable
from scripts.shape_screen import assemble

from . import predict, run


def bundle(
    root: Path, public: Path, name: str, ref: dict, ledger: dict, prior: dict
) -> dict:
    """Make one self-contained selection plus the numerical fallback queue."""
    value = run.load(root, ref, ledger, name)
    tag = ref["public"]
    origin = root / "construction/portable" / tag
    dest = root / "models" / tag
    _, rows = assemble.read_public(public / name, tag)
    if prior["public"] != tag or prior["forecasts"] != len(rows):
        raise ValueError("Wrong forecast population")
    with _lock(dest):
        item = portable._materialize(origin, dest / "base", prior["decision"])
        payload = predict.recipe(value, item, score._scales(rows))
        sha = sealed_write(dest / "selection.json", payload)["artifact_sha256"]
        predict.load(dest, sha)
    return {
        "public": tag,
        "selection": sha,
        "events": len(rows),
        "order": item["order"],
        "original": item["artifact_sha256"],
    }


def archive(directory: Path, manifest: dict) -> Path:
    """Only model definitions, the numerical policy and the binding receipts."""
    files = ["manifest.json"]
    for ref in manifest["tasks"].values():
        tag = ref["public"]
        files.append(f"{tag}/selection.json")
        files.extend(f"{tag}/base/{v}" for v in portable._names(ref))
    path = directory / "MODELS.zip"
    part = directory / "MODELS.zip.part"
    with ZipFile(part, "w") as z:
        for name in sorted(files):
            z.writestr(
                ZipInfo(name),
                (directory / name).read_bytes(),
                compress_type=ZIP_DEFLATED,
            )
    with ZipFile(part) as z:
        if z.namelist() != sorted(files) or z.testzip():
            raise ValueError("Incomplete archive")
        for name in files:
            if z.read(name) != (directory / name).read_bytes():
                raise ValueError("Archive contents differ")
    part.replace(path)
    return path


def _issue(root, public, name, ref, pin):
    """The numerical replay receives no post-start targets or task scores."""
    tag = ref["public"]
    _, rows = assemble.read_public(public / name, tag)
    requests = [inputs(r) for r in rows]
    folder = root / "issued" / tag
    model = root / "models" / tag
    choice = predict.load(model, ref["selection"])
    with _lock(folder):
        records = []
        for j, event in enumerate(requests):
            key = content_hash([pin, ref, event])
            receipt = locks.stage(
                folder, f"event-{j}", key, lambda req=event: predict.one(*choice, req)
            )
            if receipt["design"] != content_hash(event):
                raise ValueError("Prediction order changed")
            records.append(receipt)
        if len(records) != ref["events"]:
            raise ValueError("Missing forecasts")
        result = sealed_write(
            folder / "predictions.json",
            {"plan": pin, "selection": ref["selection"], "predictions": records},
        )
    count = sum(r["fallback"] for r in records)
    print("issued", name, len(records), "fallbacks", count, flush=True)
    return {
        "receipt": result["artifact_sha256"],
        "count": len(records),
        "fallbacks": count,
    }


def settings(root: Path):
    refs, ledger = run.roster(root)
    prior = parents.manifest(root / "construction/portable")
    plan = sealed_read(root / "source/plan.json")
    if (
        set(prior["tasks"]) != set(refs)
        or plan["config"]["archive"] != prior["artifact_sha256"]
    ):
        raise ValueError("Parent recommendation changed")
    config = {
        "decisions": ledger["artifact_sha256"],
        "cohort": prior["artifact_sha256"],
    }
    return refs, ledger, prior, config


def issue(root: Path, public: Path, workers: int = 1):
    refs, ledger, prior, config = settings(root)
    dest, output = root / "models", root / "issued"
    cold.separate(dest, [public])
    cold.separate(output, [public])
    code = run.identity("predict", "deliver")
    with _lock(dest):
        pin = locks.pin(dest, config, code)
        work = {
            n: (root, public, n, r, ledger, prior["tasks"][n]) for n, r in refs.items()
        }
        models = execute(bundle, work, workers)
        saved = sealed_write(dest / "manifest.json", {"plan": pin, "tasks": models})
        archive(dest, saved)
    with _lock(output):
        pin = locks.pin(output, {"models": saved["artifact_sha256"]}, code)
        jobs = {n: (root, public, n, ref, pin) for n, ref in models.items()}
        issued = execute(_issue, jobs, workers)
        if code != run.identity("predict", "deliver") or settings(root)[3] != config:
            raise ValueError("Changed inputs or replay code")
        return sealed_write(output / "manifest.json", {"plan": pin, "tasks": issued})


def index(root: Path):
    refs, ledger, _, cfg = settings(root)
    code = run.identity("predict", "deliver")
    models = sealed_read(root / "models/manifest.json")
    issued = sealed_read(root / "issued/manifest.json")
    if (
        cold.check_plan(root / "models", cfg, code) != models["plan"]
        or cold.check_plan(root / "issued", {"models": models["artifact_sha256"]}, code)
        != issued["plan"]
        or set(refs) != set(issued["tasks"])
        or set(refs) != set(models["tasks"])
    ):
        raise ValueError("Inconsistent delivery records")
    return refs, ledger, models, issued


def read(root, name, ref, models, issued, requests):
    spec = models["tasks"][name]
    binding = issued["tasks"][name]
    folder = root / "issued" / ref["public"]
    saved = sealed_read(folder / "predictions.json")
    if (
        ref["public"] != spec["public"]
        or saved["plan"] != issued["plan"]
        or saved["selection"] != spec["selection"]
        or saved["artifact_sha256"] != binding["receipt"]
        or len(requests) != ref["count"]
        or binding["count"] != len(saved["predictions"])
        or binding["fallbacks"] != sum(p["fallback"] for p in saved["predictions"])
    ):
        raise ValueError("Model or prediction manifest mismatch")
    for j, (r, q) in enumerate(zip(requests, saved["predictions"], strict=True)):
        row = sealed_read(folder / f"event-{j}.json")
        if (
            row["plan"] != content_hash([issued["plan"], spec, r])
            or q["design"] != content_hash(r)
            or row["value"] != q
        ):
            raise ValueError("Prediction differs from the sealed forecast")
    return saved
