"""Join the sealed forecast, independent numerical solution and blinded review.

Output of this module can only reach the development report. All truth data are
joined by opaque event slot after selection, deployment and reversed rerun.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

import numpy as np

from scripts import controlled_recovery
from scripts.feedback_paths import integrate
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.graph_release.release import read_json
from scripts.hypothesis_selection import episodes
from scripts.joint_construction import (
    deploy,
    diagnostics,
    panel,
    report,
    training,
    validation_packet,
)

from . import (
    consequences,
    coordinates_audit,
    optimize,
    reading_audit,
    review,
    selection,
    serve,
    study,
)

POLICIES = ("legacy", *selection.POOL)
VERDICTS = {"represented", "contradicted", "unresolved"}


@dataclass(frozen=True)
class Pins:
    scores: str
    verification: str
    index: str
    statements: str
    verdicts: str
    masked: str
    critique: str
    controls: str


def checked(path, pin):
    if ids.sha(path) != pin:
        raise ValueError("Independent audit changed")
    return read_json(path)


def compare_controls(root, pin):
    index = ids.read(root / "manifest.json", pin)
    fits = ids.read(root / "selection.json", index["selection"])["fits"]
    ids.exact(index["results"], fits.keys())
    panel = []
    for k, ticket in index["results"].items():
        if k in {"", ".", ".."} or Path(k).name != k:
            raise ValueError("Invalid controls path")
        folder = root / k
        selected = ids.read(folder / "selected.json", fits[k])
        data = ids.read(folder / "scores.json", ticket)
        pred = ids.read(folder / "predictions.json", data["predictions"])
        if (
            pred["fitting"] != fits[k]
            or data["events"].keys() != data["summary"].keys()
            or data["summary"].keys() != selected["choices"].keys()
        ):
            raise ValueError("Different control forecasts")
        for name, item in data["summary"].items():
            records = data["events"][name]
            if (
                len(records) != len(pred["responses"])
                or any(
                    item[field] != v for field, v in selected["choices"][name].items()
                )
                or item["fallbacks"] != sum(e["fallback"] for e in records)
            ):
                raise ValueError("Wrong control score or selection")
            diagnostics.close(item["forecast"], fmean(e["loss"] for e in records))
        panel.append({k: data[k] for k in ("claim", "outside", "summary")})
    return panel


def link_catalog(src, other, pins):
    root = src.root
    scores = ids.read(root / "scores/manifest.json", pins.scores)
    book = ids.read(root / "lock.json", scores["lock"])
    qs = ids.read(root / "requests/manifest.json", scores["requests"])
    pred = ids.read(root / "predictions/manifest.json", scores["predictions"])
    replay = {"lock": scores["lock"], "predictions": scores["predictions"]}
    ids.read(root / "predictions/replay.json", ids.content_hash(replay))
    models = serve.decisions(src, book["selection"])
    base = src.original.pilot.parent
    old = deploy.decisions(
        training.Sources.at(base, base / "joint-construction-20261226"), study.SELECTED
    )
    audit = ids.read(root / "independent/manifest.json", pins.verification)
    idx = ids.read(root / "review/index.json", pins.index)
    render = ids.read(root / "review/equations.json", idx["equations"])
    curves = ids.read(root / "review/curves.json", idx["curves"])
    votes = checked(other / "statements.json", pins.statements)
    verdicts = checked(other / "equations.json", pins.verdicts)
    mask = ids.read(root / "masking.json", pins.masked)
    pos = ids.read(root / "selected/manifest.json", book["selection"])
    plan = ids.read(root / "selected/plan.json", pos["plan"])
    original = ids.read(root / "processes.json", plan["public"])
    extra = ids.read(root / "entailment.json", pins.critique)
    for store in (
        scores,
        book,
        qs,
        pred,
        audit,
        idx,
        render,
        curves,
        verdicts,
        mask,
        extra,
    ):
        ids.exact(
            store["tasks"],
            models.keys() if store is not extra else {k.split("/")[0] for k in models},
        )
    if not (
        ids.content_hash(serve.registration(src, book["selection"], models))
        == scores["lock"]
        == qs["lock"]
        == pred["lock"]
        and scores["predictions"] == audit["predictions"]
        and scores["requests"] == pred["request"]
        and idx["equations"] == curves["equations"] == verdicts["source"]
        and idx["selection"] == render["selection"] == book["selection"]
        and idx["curves"] == verdicts["curves"]
        and verdicts["public_reading_sha256"] == pins.statements
        and mask["training"] == plan["training"]
        and extra["prior"] == plan["public"]
    ):
        raise ValueError("Different cohorts")
    return {
        "scores": scores,
        "book": book,
        "qs": qs,
        "pred": pred,
        "models": models,
        "old": old,
        "audit": audit,
        "idx": idx,
        "render": render,
        "curves": curves,
        "votes": votes,
        "verdicts": verdicts,
        "mask": mask,
        "extra": extra,
        "original": original,
        "enrollment": plan["training"],
    }


def revisit(b, rows, curves, key):
    """After all forecasts are committed, inspect return on validation alone."""
    raw = []
    for event in rows:
        raw.append(
            {
                "time": event["clock"],
                "targets": event["measurements"],
                "trajectory_id": event["name"],
                "inputs": event["inputs"],
                "auxiliaries": event["auxiliaries"],
                "covariates": event["covariates"],
            }
        )
    findings = episodes.inspect(b, raw, curves)
    matched = controlled_recovery.assess(b, raw, curves, *key)
    relevant = [
        c for c in findings if (c["source"], c["target"]) == key and c["informative"]
    ]
    return {
        "eligible": len(relevant),
        "absolute": sum(c["returns"] for c in relevant),
        "controlled": matched["counts"],
    }


def render_trials(b, item, fit, labels, documents, verdicts, diagnostic):
    """Reproduce all candidate labels from the original unrounded parameters."""
    trials = {}
    ids.exact(documents["equations"], set(labels.values()))
    ids.exact(verdicts, set(labels.values()))
    for name, label in labels.items():
        doc = documents["equations"][label]
        judgement = verdicts[label]
        if judgement["verdict"] not in VERDICTS or not judgement["reason"]:
            raise ValueError("Missing independent verdict")
        facts = {}
        if name != "parent":
            r = item["records"][name]
            code, actual = review.anonymous(b, item["settings"], r)
            if code != label or doc != actual:
                raise ValueError("Misaligned review")
            facts = consequences.inspect(b, item["settings"], r, fit)
            facts["coordinates"] = coordinates_audit.inspect(
                b, r, item["settings"], fit, clean=True
            )
        model = item["models"][name]
        trials[name] = {
            "label": label,
            "render": doc["render"],
            "parameters": {k: v for k, v in doc.items() if k != "render"},
            "review": judgement,
            "conditions": diagnostic["conditions"][name],
            "loss": model["process"]["loss"],
            "cost": model["process"]["cost"],
            "grades": model["strict"]["findings"],
            "consequences": facts,
        }
    return trials


def assemble(src, cat, key):
    root = src.root
    b, item = cat["models"][key]
    system = cat["book"]["tasks"][key]["system"]
    prior = cat["old"][key][1]
    source = src.original.training(key, b, item["parent"])[2]["rows"]
    q = ids.read(root / "requests" / key / "questions.json", cat["qs"]["tasks"][key])
    pred = ids.read(
        root / "predictions" / key / "curves.json", cat["pred"]["tasks"][key]
    )
    score = ids.read(
        root / "scores" / key / "results.json", cat["scores"]["tasks"][key]
    )
    check = ids.read(
        root / "independent" / key / "verification.json", cat["audit"]["tasks"][key]
    )
    plan = ids.read(root / "training" / key / "plan.json", item["training"])
    ticket = ids.content_hash(
        {name: plan[name] for name in ("options", "trace", "contrasts")}
    )
    if not (
        q["key"] == pred["key"] == score["key"] == check["key"] == key
        and q["lock"] == pred["lock"] == score["lock"] == cat["scores"]["lock"]
        and q[ids.DIGEST] == pred["request"]
        and score["predictions"] == check["predictions"] == cat["scores"]["predictions"]
        and item["previous"] == prior[ids.DIGEST]
        and ticket == cat["mask"]["tasks"][key]["nominations"]
        and len(plan["options"]) == cat["mask"]["tasks"][key]["attempts"]
        and len(plan["options"])
        == sum(v["attempts"] for v in item["attempts"].values())
        and len(plan["contrasts"]) == cat["mask"]["tasks"][key]["contrasts"]
        and cat["render"]["tasks"][key]["settings"] == item["settings"]
        and cat["render"]["tasks"][key]["packet"] == item["packet"]
        and check["events"].keys() == pred["responses"].keys()
        and item["choices"]["legacy/primary"]
        == prior["choices"][panel.MAIN + "/primary"]
    ):
        raise ValueError("Mixed packets or nominations")
    request = q["request"]
    validation_packet.check_answers(request, score["truth"])
    validation_packet.check_predictions(
        request, pred["responses"], sorted(item["choices"])
    )
    events = diagnostics.events(
        system,
        item | {"coverage": item["reading"]["coverage"]},
        source,
        request,
        score,
        pred["responses"],
    )
    for event in events:
        if event["policy"].startswith("legacy/"):
            event["cited_all"] = prior["coverage"]["cited_all_bullets"]
    val = report.traces(request, score["truth"], pred["responses"])
    for r in request["batch"]:
        label = next(
            a["event"] for a in score["truth"]["answers"] if a["slot"] == r["slot"]
        )
        ed = next(ev for ev in val if ev["name"] == label)
        ed.update({name: r["schedule"][name] for name in ("auxiliaries", "covariates")})
    code = key.split("/")[0]
    statements = cat["votes"]["packets"][item["packet"]]
    if statements["public_key"] != code:
        raise ValueError("Different public review")
    diag = reading_audit.tasks(
        b,
        item,
        prior["reading"],
        cat["original"]["readings"][code],
        cat["extra"]["tasks"][code],
        statements["bullets"],
    )
    labels = cat["idx"]["tasks"][key]
    trials = render_trials(
        b,
        item,
        source,
        labels,
        cat["render"]["tasks"][key],
        cat["verdicts"]["tasks"][key],
        diag,
    )
    fitting = []
    tr = cat["curves"]["tasks"][key]
    ids.exact(tr, set(labels.values()))
    if not source or any(len(curves) != len(source) for curves in tr.values()):
        raise ValueError("Training curves have different coverage")
    for i, r in enumerate(source):
        fitting.append(
            {
                "name": r["trajectory_id"],
                "clock": r["time"],
                "measurements": r["targets"],
                "inputs": r["inputs"],
                "models": {n: tr[c][i] for n, c in labels.items()},
            }
        )
    for n, trial in trials.items():
        error = fmean(
            fmean(
                diagnostics.loss(
                    r["measurements"], r["models"][n], item["settings"]["sd"]
                ).values()
            )
            for r in fitting
        )
        if abs(error - trial["loss"]) > max(1.0e-12, 1.0e-8 * trial["loss"]):
            raise ValueError("Changed training predictions")
        trial["held"] = []
        for test in trial["grades"]:
            if test["kind"] == "adaptation":
                trial["held"].append(
                    revisit(
                        b,
                        val,
                        [r["models"][n] for r in val],
                        (test["source"], test["target"]),
                    )
                )
    table = {}
    for name, choice in item["choices"].items():
        sub = [e for e in events if e["policy"] == name]
        independent = [v.get(choice["key"]) for v in check["events"].values()]
        errors = [t["max_sd"] for r in independent if r for t in r.values()]
        if choice["key"] not in trials:
            raise ValueError("Missing independent equation")
        table[name] = choice | {
            "validation": fmean(e["validation_nmse"] for e in sub),
            "fallbacks": sum(r["fallback"] for r in sub),
            "solver_max": max(errors, default=None),
            "solver_count": sum(bool(v) for v in independent),
        }
    return {
        "system": system,
        "key": key,
        "aliases": b.keys,
        "units": {c.name: c.unit for c in b.task.channels},
        "labels": labels,
        "clauses": statements["bullets"],
        "survey": diag["comparisons"],
        "requirements": item["reading"],
        "summary_votes": {
            line: block["tests"] for line, block in cat["extra"]["tasks"][code].items()
        },
        "targets": b.task.names("targets"),
        "training": fitting,
        "validation": val,
        "trials": trials,
        "events": events,
        "table": table,
        "settings": item["settings"],
        "checks": {
            n: {
                "decision": v["decision"],
                "qualified": len(v["qualified"]),
                "passes": len(v["supported"]),
            }
            for n, v in item["groups"].items()
        },
        "order": item["order"],
        "work": item["attempts"],
        "status": {
            name: data["same_equation"] for name, data in item["groups"].items()
        },
        "nominated": {n: v for n, v in plan["trace"].items() if n != "screen"},
    }


def comparison(systems: list[dict], name: str) -> dict:
    """Use the same denominator for numerical, automatic and separate AI checks."""
    choices = [s["table"][name + "/primary"] for s in systems]
    equations = [s["trials"][c["key"]] for s, c in zip(systems, choices, strict=True)]
    counts = Counter(t["review"]["verdict"] for t in equations)
    total = sum(len(s["validation"]) for s in systems)
    if not systems or any(not s["validation"] for s in systems):
        raise ValueError("An empty system is not a forecast")
    return {
        "systems": len(choices),
        "events": total,
        "loss": fmean(c["loss"] for c in choices),
        "validation": fmean(c["validation"] for c in choices),
        "fallbacks": sum(c["fallbacks"] for c in choices),
        "grade": dict(Counter(c["grade"] for c in choices)),
        "strict": sum(s["status"][name]["strict"]["supported"] for s in systems)
        if name != "legacy"
        else None,
        "support": sum(c["supported"] for c in choices),
        "review": dict(counts),
        "conditional": dict(Counter(v["conditions"]["conditional"] for v in equations)),
        "with_alternative": sum(name + "/scientific" in s["table"] for s in systems),
        "forecast_change": sum(
            c["key"] != s["table"][name + "/reference"]["key"]
            for c, s in zip(choices, systems, strict=True)
        ),
        "replicated": sum(c["solver_count"] for c in choices),
        "max_sd": max(
            (c["solver_max"] for c in choices if c["solver_max"] is not None),
            default=None,
        ),
    }


def evidence(systems: list[dict], extra: dict) -> dict:
    """Compare two readings without counting an abstention as a correct negative."""
    panels = {"real": [q for s in systems for q in s["survey"]]}
    samples = []
    for row in extra["controls"]:
        part = row["panel"]
        if part not in ("fresh", "controls"):
            raise ValueError("Unexpected challenge panel")
        panels.setdefault(part, []).append(row)
        samples.append(
            {k: v for k, v in row.items() if k != "record"}
            | {"text": row["record"]["quote"]}
        )
    for part in ("controls", "fresh"):
        if sorted(v["index"] for v in panels.get(part, [])) != list(range(12)):
            raise ValueError("Unpaired language comparison")
    return {
        "examples": samples,
        "panels": {
            name: {
                mode: reading_audit.outcomes(items, mode)
                for mode in ("original", "critique")
            }
            for name, items in panels.items()
        },
    }


def accounting(systems: list[dict]) -> dict:
    counts = Counter()
    work = {}
    for s in systems:
        for label, arm in (("control", "refit"), ("combined", "extend")):
            for obj in (arm, arm + "-c"):
                values = s["work"].get(obj, {})
                work.setdefault(label, Counter()).update(
                    {
                        k: values.get(k, 0)
                        for k in ("attempts", "calls", "eligible", "audits")
                    }
                )
        counts.update(s["nominated"].get("counts", {}))
        for opt in ("", "-c"):
            a, b = (s["work"].get(name + opt, {}) for name in ("refit", "extend"))
            if a.get("attempts", 0) != b.get("attempts", 0):
                raise ValueError("Different budgets")
    if (
        counts["emitted"]
        != counts["accepted"]
        + counts["duplicate"]
        + counts["invalid"]
        + counts["excluded"]
    ):
        raise ValueError("Unaccounted proposal")
    return {"nominations": dict(counts), "fit": {k: dict(v) for k, v in work.items()}}


def stationary_fit(src, cat, systems, location: Path, signature: str) -> None:
    """Join a separate retrospective training experiment without any new issuance."""
    results = ids.read(location / "summary.json", signature)
    plan = ids.read(location / "plan.json", results["plan"])
    method = plan["method"]
    ids.exact(results["tasks"], cat["models"].keys())
    if (
        method["free"] != cat["enrollment"]
        or method["public"] != cat["original"][ids.DIGEST]
        or method["training_only"] is not True
        or method["clean"] is not True
    ):
        raise ValueError("Wrong refit study")
    for s in systems:
        key = s["key"]
        tab = results["tasks"][key]
        name = s["table"][selection.PRIMARY]["key"]
        s["stationary"] = {k: tab[k] for k in ("controls", "readouts", "by_objective")}
        if name not in tab["reviews"]:
            continue
        b, item = cat["models"][key]
        path = location / "slots" / key
        row = ids.read(path / (name + "-review.json"), tab["reviews"][name])
        original = item["records"][name]
        anchor = {
            "case": key,
            "slot": name,
            "plan": results["plan"],
            "original": original[ids.DIGEST],
        }
        if row["anchor"] != anchor:
            raise ValueError("Stationary fit changed primary")
        if row["fixed"] is None or row["fixed"]["issues"]:
            continue
        record = ids.read(path / (name + ".json"), row["fit"])
        fit = record["fit"]
        if record["anchor"] != anchor or fit["option"] != original["option"]:
            raise ValueError("Different equation or start")
        rows = src.original.training(key, b, item["parent"])[2]["rows"]
        d = integrate.Data.prepare(b, rows)
        series = optimize.trajectory(
            b, d, fit["option"], np.array(fit["result"]["theta"])
        )
        value = optimize.score(d, series, [])[0]
        if abs(value - row["fixed"]["nmse"]) > 1e-11:
            raise ValueError("Stationary training replay differs")
        s["stationary"].update(
            {
                "free": row["free"],
                "fixed": row["fixed"],
                "equation": review.anonymous(b, item["settings"], fit)[1],
            }
        )
        curves = d.mesh.outputs(
            series, [integrate.inputs(r) for r in rows], b.task.names("targets")
        )
        for event, curve in zip(s["training"], curves, strict=True):
            event["stationary"] = curve


def collect(
    src: training.Sources,
    other: Path,
    pins: Pins,
    stationary: tuple[Path, str] | None = None,
) -> dict:
    """Rebuild all report facts only after checking each independent input."""
    cat = link_catalog(src, other, pins)
    systems = sorted(
        [assemble(src, cat, k) for k in cat["models"]], key=lambda s: s["system"]
    )
    if len({s["system"] for s in systems}) != len(systems):
        raise ValueError("Repeated system")
    costs = {}
    for arm in ("original", "extra"):
        logged = cat[arm]["receipts"].values()
        costs[arm] = {
            "calls": len(logged),
            "tokens": sum(r["tokens"] for r in logged),
            "seconds": sum(r["seconds"] for r in logged),
        }
    trials = [t for s in systems for t in s["trials"].values()]
    policies = {name: comparison(systems, name) for name in POLICIES}
    if stationary:
        stationary_fit(src, cat, systems, *stationary)
    return locks.plain(
        {
            "protocol": cat["book"]["phase"],
            "stationary": stationary[1] if stationary else None,
            "pins": asdict(pins),
            "lock": cat["scores"]["lock"],
            "policies": policies,
            "systems": systems,
            "work": accounting(systems),
            "training_count": sum(len(s["training"]) for s in systems),
            "score_count": sum(len(s["events"]) for s in systems),
            "verdicts": dict(Counter(t["review"]["verdict"] for t in trials)),
            "reading": evidence(systems, cat["extra"]),
            "costs": costs,
            "controls": compare_controls(src.root / "controls", pins.controls),
        }
    )
