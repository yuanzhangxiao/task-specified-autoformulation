"""Attach the nonlinear-loss follow-up without changing any primary scores."""

from __future__ import annotations

from pathlib import Path

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks, release
from scripts.latent_predictions import forecast, signatures

from . import analysis, balance, balance_trial, catalog, certificate, decide, evidence
from . import rational as ar


def plateau(spec: dict) -> bool:
    """Is the isolated steady contribution bounded as a positive input grows?

    Every map is monotone. A rational map is bounded at infinity exactly
    when its numerator degree does not exceed its denominator degree.
    The loss is either identity or verified unbounded, hence its inverse
    has no finite pole and is itself unbounded. Contributions cannot cancel.
    """

    def bounded(f: ar.Map) -> bool:
        return len(f.num) <= len(f.den)

    if "loss" in spec:
        law = balance.parse(spec)
        return bounded(law.drive) or bounded(law.readout)
    f = certificate.compile_family(spec)
    return bounded(f.direct) and (bounded(f.drive) or bounded(f.readout))


def profile(db: dict, study: dict) -> dict:
    """Pool certified laws and allow predictions to transfer across roles."""
    base = {
        k: certificate.prediction(certificate.compile_family(f))
        for k, f in db["library"].items()
    }
    original = list(evidence.originals(db))
    results = {}
    for arm in next(iter(study["roles"].values())):
        group = catalog.AUTO if arm == "control" else catalog.BOTH
        prior = (
            catalog.choices(db, group)
            if group in next(iter(db["roles"].values()))
            else list(signatures.OPERATORS)
        )
        menu = {k: base[k] for k in prior}
        for offer in study["offers"]:
            name = offer["checks"][arm].get("id")
            if name:
                claim = db["slots"][offer["slot"]]["claim"]
                menu[name] = {k: claim[k] for k in ("onset", "after", "doubling")}
        results[arm] = analysis.profile(
            [evidence.classify(r["pair"], menu) | {"role": r["role"]} for r in original]
        )
    return results


def include(
    root: Path,
    prev: Path,
    pin: str,
    db: dict,
    method: dict,
    links: dict,
    graphs: dict,
) -> dict:
    """Require exact graph, simulation, selection and assessment identities."""
    loc = root / ("relaxation" if db["answers"] else "relaxation_control")
    results = ids.read(loc / "scores.json", pin)
    issued = ids.read(loc / "issued.json", results["issued"])
    dec = ids.read(loc / "decisions.json", issued["choice"])
    study = ids.read(loc / "study.json", dec["study"])
    if balance_trial.source() != study["code"]:
        raise ValueError("Nonlinear trial logic changed")
    setup = ids.read(root / "balance_plan.json", study["plan"])
    first = catalog.read(root / "deterministic", setup["input"])
    if (
        first["mapping"] != db["mapping"]
        or first["plan"] != db["plan"]
        or links.keys() != graphs.keys()
    ):
        raise ValueError("Different original hypotheses")
    _, verified = decide.verify(root / "deterministic", prev, study["control"])
    old = verified[3]
    val, _, schedules, _ = forecast.schedules(method)
    if issued["index"] != val[ids.DIGEST]:
        raise ValueError("Schedule identity changed")
    for g, link in links.items():
        row = dec["rows"][g]
        case = link["case"]
        panel = graphs[g]
        panel["secondary"] = row["selected"]
        for split, scores in (
            ("train", row["metrics"]),
            ("val", results["rows"][g]["validation"]),
        ):
            if any(
                panel[split]["scores"][k]["nmse"] != scores[k]["nmse"]
                for k in signatures.OPERATORS
            ):
                raise ValueError("Unmatched original models")
            training = split == "train"
            if training:
                context = {k: study[k] for k in ("control", "code", "split")}
                text, rows = release.packet(design.ROOT / "compiled" / case)
                if (
                    content_hash([text, rows])
                    != method["tasks"][case]["binding"]["public"]
                ):
                    raise ValueError("Different training observations")
                events = [inputs(r) for r in rows]
                expected = row["fits"]
            else:
                context = {k: issued[k] for k in ("choice", "split", "index")}
                events = schedules[method["tasks"][case]["binding"]["public"]]
                expected = issued["receipts"][g]
            curves = {}
            for name in row["calls"]:
                panel[split]["scores"][name] = scores[name]
                if not training and name not in row["params"]:
                    continue
                params = None if training else row["params"][name]
                key = content_hash(
                    [
                        context,
                        g,
                        link,
                        old[g][0]["calibration"],
                        events,
                        params,
                        name,
                        study["library"][name],
                    ]
                )
                val_entry = locks.sealed_read(
                    root / "balance_cache" / key / "entry.json"
                )
                if val_entry["plan"] != key:
                    raise ValueError("Wrong response cache")
                curves[name] = val_entry["value"]
                fitted = curves[name]["fitted"]["curves"]
                if fitted:
                    for e, y in zip(panel[split]["events"], fitted, strict=True):
                        e["curves"][name] = [
                            float(format(t, ".8g")) for t in y[link["item"]["target"]]
                        ]
            if content_hash(curves) != expected:
                raise ValueError("Changed nonlinear trial")
    answers = (
        ids.read(root / "balance.json", study["answer"])["answers"]
        if study["answer"]
        else {}
    )
    return {
        "offers": study["offers"],
        "library": study["library"],
        "roles": study["roles"],
        "answers": answers,
        "profile": profile(db, study),
    }
