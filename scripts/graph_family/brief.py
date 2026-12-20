"""Assemble an offline study report and the precise numerical evidence behind it."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import fmean, median
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.graph_diagnosis import envelope
from scripts.graph_release import release

from . import (
    evaluate,
    generation_check,
    paired_report,
    partition,
    predict,
    schedules,
    search,
    train,
)

LABELS = {
    "parent": "Original",
    "refit": "Refit only",
    "fixed": "Same dependencies",
    "edges": "New edges only",
    "broad": "Broad search",
    "staged": "Staged expansion",
    "alternative": "Reweighted shortlist",
}
EXERCISES = ("all", "omissions", "singles")


def csv_text(rows: list[dict]) -> str:
    handle = io.StringIO()
    writer = csv.DictWriter(handle, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue()


def flatten(rows: list[dict], name: str) -> dict:
    return {row["trajectory_id"]: next(iter(row[name].values())) for row in rows}


def collect(root: Path, packet: Path, run: str, rows: list[dict], final: bool = True):
    main = root / run
    pin = sealed_read(main / "plan.json")["config"]
    text, _ = release.packet(packet)
    if pin != train.configuration(text, rows, run):
        raise ValueError("Changed public data or assignments")
    issued = root / (run + "-issued")
    tr = sealed_read(main / "training.json")
    waves = sealed_read(issued / "issued.json")
    val = sealed_read(issued / "scores.json")
    if (
        waves["fitting"] != tr["artifact_sha256"]
        or val["issued"] != waves["artifact_sha256"]
    ):
        raise ValueError("Mismatched experiment")
    include_edges = final or (root / (run + "-edges") / "scores.json").exists()
    if include_edges:
        extra = root / (run + "-edges")
        x = sealed_read(extra / "issued.json")
        edge = sealed_read(extra / "scores.json")
        y = sealed_read(root / (run + "-partition") / "training.json")
        if (
            edge["issued"] != x["artifact_sha256"]
            or x["training"] != y["artifact_sha256"]
            or x["requests"] != waves["requests"]
        ):
            raise ValueError("Different input requests in restricted trials")
    all_y = flatten(rows, "targets")
    groups = {}
    for part, omit in pin["assign"].items():
        eventset = part.split("-")[0]
        body = groups.setdefault(eventset, {})
        retained = train.subset(rows, omit)
        sd = float(np.std(np.concatenate(list(flatten(retained, "targets").values()))))
        parent = sealed_read(main / part / "parent.json")
        if parent["public"] != content_hash([text, retained]):
            raise ValueError("Contaminated fit")
        for key in omit or sorted(all_y):
            block = waves["curves"][part][key]
            expected = val["panels"][eventset]["records"][key]
            if include_edges:
                block = block | x["curves"][part][key]
                expected = expected | edge["panels"][eventset]["details"][key]
            if key in body or any("failure" in w for w in block.values()):
                raise ValueError("Unpaired or failed event needs individual review")
            scores = {
                a: evaluate.one(v, np.array(all_y[key]), sd) for a, v in block.items()
            }
            for a, v in scores.items():
                if v["review"] or abs(v["nmse"] - expected[a]["nmse"]) > 1e-10:
                    raise ValueError("Numerical replay or score differs")
            body[key] = {
                "part": part,
                "scale": sd,
                "nmse": {a: v["nmse"] for a, v in scores.items()},
                "curves": {a: w["predicted"] for a, w in block.items()},
                "gap": max(v["gap"] for v in scores.values()),
            }
    if any(set(v) != set(all_y) for v in groups.values()):
        raise ValueError("Missing event")
    return groups


def add_alternative(root: Path, full: dict, packet: Path):
    """Supplementary proposal selection, fixed before the new schedules were scored."""
    trial = sealed_read(root / "all-alt" / "training.json")
    anchor = sealed_read(root / "all" / "full" / "parent.json")
    issued = sealed_read(root / "all-alt-issued" / "issued.json")
    checks = sealed_read(root / "all-alternative" / "verified.json")
    if (
        trial["parent"] != anchor["artifact_sha256"]
        or trial["artifact_sha256"] != checks["training"]
        or issued["artifact_sha256"] != checks["issued"]
        or set(issued["curves"]) != set(full)
    ):
        raise ValueError("Supplement has a different parent or request set")
    actual = flatten(release.packet(packet)[1], "targets")
    for k, v in full.items():
        pred = issued["curves"][k]
        sigma = trial["model"]["scales"]["output"]
        if abs(sigma - v["scale"]) > 1e-12 * sigma:
            raise ValueError("Incompatible output normalization")
        detail = evaluate.one(pred, np.array(actual[k]), sigma)
        if "failure" in detail or detail["review"] or detail != checks["losses"][k]:
            raise ValueError("Supplement requires numerical review")
        v["curves"]["alternative"] = pred["predicted"]
        v["nmse"]["alternative"] = evaluate.one(pred, np.array(actual[k]), v["scale"])[
            "nmse"
        ]
        v["gap"] = max(v["gap"], detail["gap"])
    return trial


def stability(root: Path, full_terms: list[str]) -> dict:
    """What the independently re-estimated graphs keep or change."""
    pin = sealed_read(root / "singles" / "plan.json")["config"]
    receipt = sealed_read(root / "singles" / "training.json")
    details = {}
    for name, keys in pin["assign"].items():
        trial = sealed_read(root / "singles" / name / "broad" / "choice.json")
        if trial["artifact_sha256"] != receipt["results"][name]["broad"]:
            raise ValueError("Unconfirmed equation choice")
        terms = trial["model"]["terms"]
        connections = sorted({a for k in terms for a, _ in partition.added(k)})
        details[keys[0]] = {
            "terms": terms,
            "same": set(full_terms) == set(terms),
            "shared": len(set(full_terms) & set(terms)),
            "new_sources": connections,
        }
    return details


def library(root: Path):
    public = sealed_read(root / "all" / "full" / "parent.json")["parent"]
    parent = public["model"]
    origin = search.export(
        parent, [parent["parameters"][n] for n in search.edits.base.NAMES], []
    )
    models = {"parent": origin}
    work = {}
    for k in search.ARMS:
        case = sealed_read(root / "all" / "full" / k / "choice.json")
        models[k] = case["model"]
        work[k] = case["choice"]["counts"]
    for k in partition.ARMS:
        case = sealed_read(root / "all-partition" / "full" / k / "selected.json")
        models[k] = case["model"]
        work[k] = case["choice"]["counts"]
    for graph in models.values():
        predict.unpack(graph)
    return models, work, public["evaluations"]


def archive(path: Path, packet: str, panels: dict):
    evidence = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["packet"] != packet:
                continue
            key = row["event"]
            name = row["group"].split("-")[0]
            info = panels[name][key]
            if (
                info["part"] != row["group"]
                or abs(info["nmse"]["parent"] - float(row["v4"])) > 1e-5
            ):
                raise ValueError("Historical assignment or parent differs")
            evidence.setdefault(name, {})[key] = {
                k: float(row[k]) for k in ["v3", "v4", "including_segments", "final"]
            }
    if any(set(evidence.get(x, {})) != set(panels[x]) for x in ("group", "fold")):
        raise ValueError("Incomplete earlier graph assessment")
    return evidence


def effects(root: Path):
    def get(inverse: int):
        v = sealed_read(root / f"all-radius-{inverse}" / "radius.json")["results"]
        return {name: row["effects"] for name, row in v.items()}

    fine, coarse = get(8192), get(2048)
    for part, events in fine.items():
        for k, levels in events.items():
            for lref, bounds in levels.items():
                r = coarse[part][k][lref]
                if (
                    max(bounds["low"], r["low"])
                    > min(bounds["high"], r["high"]) + 1e-12
                ):
                    raise ValueError("Incompatible resolution bounds")
    return fine


def summarize(panels: dict) -> dict:
    summaries = {}
    for k, events in panels.items():
        base = [e["nmse"]["parent"] for e in events.values()]
        summaries[k] = {}
        for a in LABELS:
            if not any(a in e["nmse"] for e in events.values()):
                continue
            values = [e["nmse"][a] for e in events.values()]
            summaries[k][a] = {
                "mean": fmean(values),
                "median": median(values),
                "max": max(values),
                "wins": sum(x < y - 1e-8 for x, y in zip(values, base, strict=True)),
            }
    return summaries


def optimization_cost(directory: Path) -> dict:
    """Charge the original fit once per subset, including reused receipts."""
    ledger = sealed_read(directory / "training.json")
    parts = ledger["results"]
    calls = {"parent": 0, **dict.fromkeys(search.ARMS, 0)}
    for segment, result in parts.items():
        folder = directory / segment
        parent = sealed_read(folder / "parent.json")
        if parent["artifact_sha256"] != result["parent"]:
            raise ValueError("Wrong parent in cost accounting")
        calls["parent"] += parent["parent"]["evaluations"]
        for method in search.ARMS:
            choice = sealed_read(folder / method / "choice.json")
            if choice["artifact_sha256"] != result[method]:
                raise ValueError("Wrong revision in cost accounting")
            calls[method] += choice["choice"]["counts"]["calls"]
    return {"parts": len(parts), "counts": calls, "total": sum(calls.values())}


def control(root: Path, name: str):
    path = root / (name + "-new") / "scores.json"
    if not path.exists():
        return None
    result = sealed_read(path)
    bank = sealed_read(root / (name + "-design") / "schedules.json")["schedules"]
    proposals = sealed_read(root / (name + "-fresh") / "plan.json")["config"]["index"]
    waves = sealed_read(root / (name + "-fresh") / "issued.json")["curves"]
    detail = []
    if len(bank) != schedules.COUNT * len(schedules.SHAPES):
        raise ValueError("Unexpected transfer panel")
    for i, record in enumerate(bank):
        k = str(i)
        v = result["records"][k]
        req = record["request"]
        trace = {
            a: waves[proposals[ref]][k]["predicted"]
            for a, ref in result["decisions"].items()
        }
        detail.append(
            {
                "time": req["time"],
                "input": next(iter(req["inputs"].values())),
                "target": v["target"],
                "shape": v["shape"],
                "predictions": trace,
                "nmse": {
                    a: v["loss"][key]["nmse"] for a, key in result["decisions"].items()
                },
            }
        )
    alt = sealed_read(root / (name + "-alternative") / "external.json")
    stamp = sealed_read(root / (name + "-alternative") / "verified.json")
    extra = sealed_read(root / (name + "-alt-prospective") / "issued.json")
    if (
        alt["scoring"] != result["artifact_sha256"]
        or alt["verified"] != stamp["artifact_sha256"]
        or stamp["prospective"] != extra["artifact_sha256"]
    ):
        raise ValueError("Alternative is from another experiment")
    selection = result["decisions"] | {"alternative": "alternative"}
    combined = {}
    for i, row in enumerate(detail):
        k = str(i)
        loss = alt["losses"][k]
        if "failure" in loss or loss["review"]:
            raise ValueError("Review the supplementary integration")
        row["predictions"]["alternative"] = extra["curves"]["request-" + k]["predicted"]
        row["nmse"]["alternative"] = loss["nmse"]
        ref = result["records"][k]
        combined[k] = ref | {"loss": ref["loss"] | {"alternative": loss}}
    summary = generation_check.compare(combined, selection)
    if any(summary[key] != value for key, value in result["summary"].items()):
        raise ValueError("Earlier study re-scored differently")
    return {
        "summary": summary,
        "choices": selection,
        "rows": detail,
        "internal": result["internal_available"],
        "effort": {
            "inner" if suffix else "full": optimization_cost(root / (name + suffix))
            for suffix in ("", "-inner")
        },
        "error": result["generator_sd_gap"],
    }


def compare_support(
    primary: dict, finer: dict, reference: dict, rows: list[dict]
) -> dict:
    """Compare fits only over the same covered events under each resolution rule."""
    from scripts.orion_support.panel import paired

    if (
        primary["truth"] != content_hash(rows)
        or finer["primary"] != primary["artifact_sha256"]
        or finer["sensitivity_only"] is not True
    ):
        raise ValueError("Unrelated support evidence")
    summary = {}
    for label, report in (("original", primary), ("finer", finer)):
        cases = report["cases"]
        selection = report["paired"]
        if set(cases) != set(reference) or selection != paired(cases):
            raise ValueError("Different support coverage or comparison")
        for k, item in cases.items():
            for method in ("parent", "broad"):
                if not np.isclose(
                    item[method]["nmse"],
                    reference[k]["nmse"][method],
                    rtol=1e-13,
                    atol=1e-15,
                ):
                    raise ValueError("Different support reference forecast")
        events = selection["events"]
        if not events:
            raise ValueError("No joint fit comparisons")

        delta = {
            arm: fmean(
                abs(cases[k]["clean"]["nmse"] - cases[k][arm]["nmse"]) for k in events
            )
            for arm in ("broad", "hindsight")
        }

        summary[label] = {
            "events": events,
            "lower": selection["lower"],
            "means": {
                a: fmean(cases[k][a]["nmse"] for k in events)
                for a in ("parent", "broad", "clean", "hindsight")
            },
            "path_change": delta["broad"],
            "term_change": delta["hindsight"],
            "receipt": report["artifact_sha256"],
        }
    return summary


def _brief(
    root: Path,
    packet: Path,
    prior: Path,
    final: bool,
    support: Path | None = None,
    packets: dict[str, Path] | None = None,
) -> dict:
    text, rows = release.packet(packet)
    panels = {}
    for study in EXERCISES:
        if final or (root / (study + "-issued") / "scores.json").exists():
            panels.update(collect(root, packet, study, rows, final))
    sensitivity = None
    if support is not None:
        sensitivity = compare_support(
            sealed_read(support / "panel" / "scores.json"),
            sealed_read(support / "resolution" / "sensitivity.json"),
            panels["single"],
            rows,
        )
    models, work, base = library(root)
    trial = add_alternative(root, panels["full"], packet)
    models["alternative"] = trial["model"]
    predict.unpack(models["alternative"])
    work["alternative"] = trial["choice"]["counts"]
    variability = (
        stability(root, models["broad"]["terms"]) if "single" in panels else {}
    )
    decision = sealed_read(root / "decision" / "decision.json")
    active = sealed_read(root / "all-policy" / "review" / "decision.json")
    if active["choices"]["fixed_budget"] != decision["choices"]["fixed_budget"]:
        raise ValueError("Integrated and research driver disagree")
    summary = summarize(panels)
    training = decision["fit"]["means"]["full"]
    internal = decision["internal"]["means"]
    for name, series in {"full": training, **internal}.items():
        for a in evaluate.ORDER:
            label = "parent" if a == "parent" else f"{a}-{search.ROUNDS}"
            if abs(summary[name][a]["mean"] - series[label]) > 1e-10:
                raise ValueError("Pipeline and direct evaluation disagree")
    observations = {
        e["trajectory_id"]: {
            "time": e["time"],
            "input": next(iter(e["inputs"].values())),
            "target": next(iter(e["targets"].values())),
        }
        for e in rows
    }
    aligned = list(observations.values())
    clock = aligned[0]["time"]
    if any(v["time"] != clock for v in aligned):
        raise ValueError("Need a common clock to exhibit a midpoint")
    shape = envelope.audit(
        clock,
        [v["input"] for v in aligned],
        [v["target"][0] for v in aligned],
        [v["target"] for v in aligned],
    )
    if shape["witness"]:
        shape["witness"]["events"] = [
            list(observations)[i] for i in shape["witness"]["indices"]
        ]
    earlier = archive(prior, packet.name, panels)
    design = sealed_read(root / "basis-a" / "diagnostic.json")["records"]["full"][
        "basis"
    ]
    checks = {}
    for kind in ("all", "omissions"):
        trials = sealed_read(root / (kind + "-high") / "review.json")["parts"]
        details = [
            v for d in trials.values() for w in d.values() for v in w["checks"].values()
        ]
        checks[kind] = {
            "n": len(details),
            "retry": sum(len(v["checks"]) > 1 for v in details),
            "failed": sum("failure" in v["audit"] for v in details),
        }
    domains = sealed_read(root / "all-highbox" / "domain.json")["comparison"]
    broadening = {k: v["independent"]["nmse"] for k, v in domains.items()}
    controls = {k: control(root, k) for k in ("rotation", "control")}
    fresh = root / "clean-device-prediction" / "issued.json"
    if final and (not all(controls.values()) or not fresh.exists()):
        raise ValueError("Need both controls and the fresh end-to-end replay")
    if fresh.exists():
        replay = sealed_read(fresh)
        expected = [panels["full"][e["trajectory_id"]]["curves"]["broad"] for e in rows]
        if [v["predicted"] for v in replay["predictions"]] != expected:
            raise ValueError("Reconstruction from scratch changed")
    forecasts = {
        w: sealed_read(root / (w + "-issued") / "issued.json")["curves"]
        for w in ("all", "anonymous")
    }
    if forecasts["all"] != forecasts["anonymous"]:
        raise ValueError("Second wording changed forecasts")
    return {
        "final": final,
        "titles": LABELS,
        "id": content_hash([text, rows]),
        "observations": observations,
        "summary": summary,
        "panels": panels,
        "archive": earlier,
        "variability": variability,
        "sensitivity": sensitivity,
        "alternatives": trial["choice"]["records"],
        "models": models,
        "work": work,
        "base_calls": base,
        "effort": {
            name: optimization_cost(root / name)
            for name in EXERCISES
            if (root / name / "training.json").exists()
        },
        "midpoints": shape,
        "limits": design["limits"]["bounds"],
        "effects": effects(root),
        "decision": decision["choices"],
        "depth": {"full": training, **internal},
        "checks": checks,
        "wide": broadening,
        "controls": controls,
        "feedback": {
            k: paired_report.panel(root, k, path, k != "all")
            for k, path in (packets or {}).items()
        },
        "fresh": fresh.exists(),
    }


def files(payload: dict) -> dict[str, str]:
    events = []
    for name, series in payload["panels"].items():
        for k, v in sorted(series.items()):
            events.append(
                {
                    "assignment": name,
                    "event": k,
                    "fit": v["part"],
                    "scale": v["scale"],
                    **{a: v["nmse"].get(a, "") for a in LABELS},
                }
            )
    losses = []
    for name, c in payload["controls"].items():
        if c is not None:
            for i, rec in enumerate(c["rows"]):
                losses.append(
                    {"fixture": name, "index": i, "shape": rec["shape"], **rec["nmse"]}
                )
    blob = json.dumps(
        payload, separators=(",", ":"), allow_nan=False, ensure_ascii=True
    ).replace("<", "\\u003c")
    template = Path(__file__).with_name("brief.html").read_text()
    if template.count("%%EVIDENCE%%") != 1:
        raise ValueError("Ambiguous report template")
    value = {
        "index.html": template.replace("%%EVIDENCE%%", blob),
        "event-nmse.csv": csv_text(events),
        "all-training-models.json": json.dumps(payload["models"], indent=2),
        "evidence.json": json.dumps(
            {
                k: v
                for k, v in payload.items()
                if k not in ("observations", "panels", "controls")
            }
            | {
                "controls": {
                    name: {k: v for k, v in c.items() if k != "rows"}
                    for name, c in payload["controls"].items()
                    if c is not None
                }
            },
            indent=2,
        ),
    }
    if losses:
        value["new-command-nmse.csv"] = csv_text(losses)
    pairs = paired_report.csv_records(payload.get("feedback", {}))
    if pairs:
        value["paired-command-nmse.csv"] = csv_text(pairs)
    return value


def write(root: Path, contents: dict[str, str]):
    """Offline companion, exact coefficients and per-event scores."""
    root.mkdir(parents=True, exist_ok=True)
    with ZipFile(root.with_suffix(".zip"), "w") as archive_out:
        for name, entry in sorted(contents.items()):
            (root / name).write_text(entry)
            archive_out.writestr(
                ZipInfo(name), entry.encode(), compress_type=ZIP_DEFLATED
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--prior", type=Path, required=True)
    p.add_argument("--support", type=Path, help="Orion joint term sensitivity study")
    p.add_argument(
        "--rotation", type=Path, help="Public packet for the rotating control"
    )
    p.add_argument(
        "--cascade", type=Path, help="Public packet for the feedback control"
    )
    p.add_argument("packet", type=Path)
    p.add_argument("--draft", action="store_true")
    a = p.parse_args()
    if (a.rotation is None) != (a.cascade is None):
        p.error("Supply both control packets together")
    packets = (
        None
        if a.rotation is None
        else {"all": a.packet, "rotation": a.rotation, "control": a.cascade}
    )
    write(
        a.root,
        files(_brief(a.evidence, a.packet, a.prior, not a.draft, a.support, packets)),
    )


if __name__ == "__main__":
    main()
