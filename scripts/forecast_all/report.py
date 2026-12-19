"""Build a numerical and scientific review from sealed training results."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.cross_response import policy
from scripts.graph_release import locks, release

from . import batch


def _equations(spec: dict, parameters: dict) -> dict:
    """Display actual fitted parameters separately from proposed starting guesses."""
    graph = spec["graph"]
    form = spec["formula"]
    state = []
    for n, expr in sorted(form["equations"].items()):
        lhs = f"d({n})/dt" if graph["variable_types"][n] == "differential" else n
        state.append(f"{lhs} = {expr}")
    for n, i in sorted(graph["initializers"].items()):
        value = (
            i["channel"] + " observed at the start"
            if i["mode"] == "observed_initial"
            else form["initializers"][n]
        )
        state.append(f"{n}(0) = {value}")
    return {
        "equations": state,
        "parameters": parameters,
        "dependencies": graph["sources"],
    }


def _fit(model: dict) -> dict:
    return _equations(model["spec"], model["fit"]["parameters"])


def _models(base: Path, fit: dict) -> dict:
    study = base / "study"
    first = sealed_read(study / "basis/public/report.json")
    old = sealed_read(study / "result.json")
    joint = policy.candidate(
        sealed_read(study / "revision/decision.json")["experiment"]
    )
    models = {}
    if first["models"]:
        m = first["models"][0]
        models["original"] = _equations(m, m["parameters"]) if m.get("formula") else m
    if old["chosen_model"]:
        models["protected_revision"] = _fit(old["chosen_model"])
    if joint:
        models["joint_revision"] = _fit(joint["model"])
    diag = fit["continuation"]["selected"]
    if diag:
        m = diag["model"]
        models[fit["order"][0]] = _equations(m["spec"], m["parameters"]) | {
            "terminal": diag["terminal"],
            "training_replay": diag["replay"],
        }
    if fit["reference"]["model"]:
        models["response_reference"] = {
            "equations": [
                "tau[k] dz[j,k]/dt = x[j] - z[j,k], z[j,k](0) = 0",
                "y(t) = y(0) + sum b[j,k] z[j,k](t)",
                "Each block has a unit driver, then (x - min) / range.",
                "Roles give group, name, minimum and range. Blocks follow tau.",
                "Column indices start at zero.",
            ],
            **fit["reference"]["model"],
        }
    models["persistence"] = {"equations": ["y(t) = y(0)"]}
    return models


def _csv(records: list[dict]) -> str:
    data = io.StringIO(newline="")
    if records:
        writer = csv.DictWriter(data, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        for r in records:
            row = {
                k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                for k, v in r.items()
            }
            writer.writerow(
                {
                    k: "'" + v
                    if isinstance(v, str)
                    and v.lstrip().startswith(("=", "+", "-", "@"))
                    else v
                    for k, v in row.items()
                }
            )
    return data.getvalue()


def _files(panel: dict) -> dict:
    events = []
    targets = []
    for r in panel["events"]:
        meta = {
            k: r[k]
            for k in ("packet", "fold", "event", "source", "prior_route", "cause")
        }
        events.append(
            {
                **meta,
                **{
                    k: r["nmse"].get(k)
                    for k in (
                        "primary",
                        "registered",
                        "joint",
                        "exact",
                        "reference",
                        "persistence",
                    )
                },
                "repair": r["repair"],
                "scientific_status": r["assessment"],
                "fallback": r["fallback_after_failure"],
                "support": r["support"],
                "unassessed_domains": r["unassessed_domains"],
                "warnings": r["scores"][r["source"]]["warnings"],
            }
        )
        for k, s in r["scores"].items():
            for y in r["observed"]:
                targets.append(
                    {
                        **meta,
                        "attempt": k,
                        "target": y,
                        "status": s["status"],
                        "nmse": s.get("per_target", {}).get(y),
                        "rmse": s.get("rmse", {}).get(y),
                        "reason": s.get("reason"),
                        "warnings": s.get("warnings", []),
                    }
                )
    pair_rows = [
        {k: d[k] for k in ("packet", "fold", "source", "arm")} | {"comparison": q}
        for d in panel["checks"]
        for q in d["pairs"]
    ]
    return {
        **(
            {"disagreement.csv": _csv(panel["inspection"]["checks"])}
            if panel.get("inspection") and panel["inspection"]["checks"]
            else {}
        ),
        **(
            {
                "input-sensitivity.json": json.dumps(
                    panel["probes"], indent=2, sort_keys=True
                )
            }
            if panel.get("probes")
            else {}
        ),
        "events.csv": _csv(events),
        "ablation.csv": _csv(panel["summary"]["ablation"]),
        "targets.csv": _csv(targets),
        "trajectories.jsonl": "".join(
            json.dumps(e, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
            for e in panel["events"]
        ),
        "decisions.csv": _csv(panel["decisions"]),
        "interventions.csv": _csv(pair_rows),
        "summary.json": json.dumps(panel["summary"], indent=2, sort_keys=True),
        "equations.json": json.dumps(panel["models"], indent=2, sort_keys=True),
        "scientific-reviews.json": json.dumps(
            panel["science"], indent=2, sort_keys=True
        ),
    }


def _render(data: dict) -> str:
    """All names, models and explanation text remain data, never executable HTML."""
    template = Path(__file__).with_name("review.html").read_text()
    body = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return template.replace(
        "__REVIEW_DATA__",
        body.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"),
    )


def collect(
    results: Path,
    forecasts: Path,
    base: Path,
    numerical: Path,
    paths: list[Path],
    audit: Path | None,
    effort: Path | None,
    controls: Path | None,
    clause: Path | None = None,
    probes: Path | None = None,
    inspection: Path | None = None,
) -> dict:
    locked = batch.verify(forecasts, base, numerical, paths)
    summary = sealed_read(results / "summary.json")
    ledger = sealed_read(results / "ledger.json")
    if (
        summary["ledger"] != ledger["artifact_sha256"]
        or sealed_read(results / "plan.json")["config"]["forecasts"]
        != locked["artifact_sha256"]
    ):
        raise ValueError("Unbound score report")
    data = {
        "summary": summary,
        "decisions": ledger["decisions"],
        "models": {},
        "science": {},
        "events": [],
        "checks": [],
        "controls": None,
        "timing": None,
        "audit": None,
        "clause": None,
        "probes": None,
        "inspection": None,
    }
    if audit:
        proof = sealed_read(audit / "verified.json")
        receipt = sealed_read(audit / "plan.json")
        if (
            proof["plan"] != receipt["artifact_sha256"]
            or receipt["config"]["summary"] != summary["artifact_sha256"]
        ):
            raise ValueError("Unrelated verification")
        data["audit"] = proof
    if effort:
        cost = sealed_read(effort / "effort.json")
        plan = sealed_read(effort / "plan.json")
        if (
            cost["plan"] != plan["artifact_sha256"]
            or plan["config"]["locked"] != locked["artifact_sha256"]
        ):
            raise ValueError("Unrelated timing")
        data["timing"] = cost
    if inspection:
        stamp = sealed_read(inspection / "plan.json")
        order = sealed_read(inspection / "ranking.json")
        comparison = sealed_read(inspection / "audit.json")
        if (
            stamp["config"]["forecasts"] != locked["artifact_sha256"]
            or order["plan"] != stamp["artifact_sha256"]
            or order["artifact_sha256"] != comparison["ranking"]
            or comparison["scores"] != ledger["artifact_sha256"]
        ):
            raise ValueError("Unrelated forecast comparison")
        data["inspection"] = comparison
    if controls:
        data["controls"] = sealed_read(controls / "summary.json")["controls"]
    if probes:
        evidence = sealed_read(probes / "summary.json")
        stamp = sealed_read(probes / "plan.json")
        if (
            evidence["plan"] != stamp["artifact_sha256"]
            or stamp["config"]["forecasts"] != locked["artifact_sha256"]
            or evidence["requests"] != locked["requested"]
        ):
            raise ValueError("Unrelated input sensitivity analysis")
        data["probes"] = evidence
    if clause:
        comparison = sealed_read(clause / "results.json")
        pin = sealed_read(clause / "locked.json")
        if pin["artifact_sha256"] != comparison["lock"]:
            raise ValueError("Unmatched clause control")
        for name in ("same", "separate_u", "separate_v"):
            a, b = (
                comparison["results"][f"{name}/{arm}"]
                for arm in ("specified", "omitted")
            )
            if a["data"] != b["data"]:
                raise ValueError("Different observations across prompt versions")
        data["clause"] = comparison
    index = {(a["packet"], a["event"]): a for a in ledger["events"]}
    for p in sorted(paths):
        _, rows = release.packet(p)
        truth = {r["trajectory_id"]: r for r in rows}
        for d in ledger["decisions"]:
            key = d["key"]
            name, fold = key.split("/")
            if name != p.name:
                continue
            f = sealed_read(numerical / key / "recommendation.json")
            data["models"][key] = _models(base / key, f)
            data["science"][key] = {
                "original_action": f["original_action"],
                "assessment": f["scientific_review"],
                "report": f["scientific_report"],
                "interpretation": f["channel_scope"]["basis"],
                "reason": f["original_reason"],
                "graph_repair": f["graph_repair"],
                "attempts": f["continuation"]["attempted"],
            }
            if fold == "full":
                continue
            pred = sealed_read(forecasts / key / "predictions.json")["value"]
            ids = sealed_read(forecasts / key / "receipt.json")["events"]
            diagnostics = sealed_read(results / name / (fold + ".json"))["value"][
                "details"
            ]
            data["checks"].extend(diagnostics)
            for eid, item in zip(ids, pred["forecasts"], strict=True):
                r = index[name, eid]
                obs = truth[eid]
                if r["source"] not in data["models"][key]:
                    raise ValueError("Missing model for forecast")
                data["events"].append(
                    r
                    | {
                        "time": obs["time"],
                        "observed": obs["targets"],
                        "inputs": obs["inputs"],
                        "covariates": obs["covariates"],
                        "auxiliaries": obs["auxiliaries"],
                        "predictions": {
                            k: v["predicted"]
                            for k, v in item["attempts"].items()
                            if v["status"] == "forecast"
                        },
                        "training_warnings": pred["training_warnings"],
                    }
                )
    if len(data["events"]) != len(index):
        raise ValueError("Missing display data")
    return data


def render(out: Path, data: dict) -> dict:
    with _lock(out):
        template = Path(__file__).with_name("review.html")
        code = {
            "py": content_hash(Path(__file__).read_text()),
            "page": content_hash(template.read_text()),
        }
        pin = locks.pin(out, {"panel": content_hash(data)}, code)
        files = _files(data) | {"REPORT.html": _render(data)}
        if data.get("probes"):
            files["input-sensitivity.json"] = json.dumps(
                data["probes"], indent=2, sort_keys=True
            )
        if data.get("clause"):
            files["synthetic-clause-control.json"] = json.dumps(
                data["clause"], indent=2, sort_keys=True
            )
        for name, body in files.items():
            p = out / name
            if p.is_symlink() or (p.exists() and p.read_text() != body):
                raise ValueError(f"Use a new location for changed file {p}")
            if not p.exists():
                p.write_text(body)
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            for name, body in files.items():
                z.writestr(
                    zipfile.ZipInfo(name),
                    body.encode(),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
        dest = out / "forecast-review.zip"
        if dest.is_symlink() or (
            dest.exists() and dest.read_bytes() != archive.getvalue()
        ):
            raise ValueError("Use a different path for a changed archive")
        if not dest.exists():
            dest.write_bytes(archive.getvalue())
        return sealed_write(
            out / "manifest.json",
            {"plan": pin, "files": {k: content_hash(v) for k, v in files.items()}},
        )


if __name__ == "__main__":
    parser = batch.arguments()
    for name in (
        "audit",
        "effort",
        "controls",
        "clause",
        "probes",
        "inspection",
        "results",
        "out",
    ):
        parser.add_argument("--" + name, type=Path, required=name in ("results", "out"))
    a = parser.parse_args()
    payload = collect(
        a.results,
        a.root,
        a.base,
        a.numerical,
        a.public,
        a.audit,
        a.effort,
        a.controls,
        a.clause,
        a.probes,
        a.inspection,
    )
    print(render(a.out, payload)["artifact_sha256"])
