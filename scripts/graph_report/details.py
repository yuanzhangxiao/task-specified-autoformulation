"""Inspect fitted graphs and unresolved input effects only after decisions are fixed."""

from __future__ import annotations

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash


def attach(data, root, base):
    """Package the new graph definitions, training receipts and alternatives."""
    cards = {}
    for name, rows in data["by"].items():
        parts = {q[k]["fold"] for q in rows.values() for k in ("full", "events")}
        for fold in sorted(parts):
            label = name + "/" + fold
            key = next(
                q[k]["methods"]["selected"]
                for q in rows.values()
                for k in ("full", "events")
                if q[k]["fold"] == fold
            )
            if key == "balance":
                r = sealed_read(base / label / "graph/export.json")
                if (
                    r["artifact_sha256"]
                    != sealed_read(base / label / "decision.json")["graph"]
                ):
                    raise ValueError("Changed fitted balance")
                search = r["search"]
                selected = search["roster"][r["models"]["selected"]]
                cards[label] = {
                    "method": key,
                    "scales": search["design"],
                    "graph": selected["graph"],
                    "parameters": selected["p"],
                    "training_nmse": selected["training_nmse"],
                    "converged": selected["converged"],
                }
            elif key in ("compact", "cycle", "oscillator"):
                if key == "oscillator":
                    record = sealed_read(base / label / "feedback.json")["value"]
                    if (
                        content_hash(record)
                        != sealed_read(base / label / "decision.json")["stable"]
                    ):
                        raise ValueError("Changed oscillator")
                    model = record["model"]
                else:
                    model = sealed_read(root / label / "choice.json")["model"]
                if isinstance(model, dict):
                    cards[label] = {
                        "method": key,
                        **{
                            k: model[k]
                            for k in (
                                "input",
                                "target",
                                "coefficients",
                                "parameters",
                                "scales",
                                "orientation",
                                "graph",
                                "equations",
                                "training_nmse",
                                "converged",
                                "constraints",
                            )
                            if k in model
                        },
                    }
    return cards


def alternatives(root, case, view, target, gains):
    """Choose examples to display by coordinates, never by predicted error."""
    signed = sealed_read(root / "forecasts.json")
    label = case + "/" + view["events"]["fold"]
    ref = sealed_read(root / label / "issued.json")["value"]
    fit = sealed_read(root / label / "result.json")["value"]
    frozen = sealed_read(root / "decisions.json")
    if (
        content_hash(ref) != signed["records"][label]
        or signed["proposals"] != frozen["artifact_sha256"]
        or frozen["records"][label] != content_hash(fit)
    ):
        raise ValueError("Changed sensitivity curves")
    if not ref:
        raise ValueError("The public input varies during fitting")
    item = ref[view["id"]]
    options = []
    good = [s for s in item["scenarios"] if s.get("predicted") and not s["domains"]]
    if set(item["reference"]["predicted"]) != set(view["out"]):
        raise ValueError("Wrong sensitivity target")
    expansion = view["events"]["curves"].get("compact")
    for k, signal in item["reference"]["predicted"].items():
        if expansion is None or len(expansion[k]) != len(signal):
            raise ValueError("Incompatible compact response")
        if (
            max(abs(a - b) for a, b in zip(signal, expansion[k], strict=True))
            > 1e-3 * fit["contract"]["scales"][k]
        ):
            raise ValueError("Unrelated sensitivity reference")
    for gain in gains:
        hits = [s for s in good if s["target"] == target and s["gain"] == gain]
        if len(hits) != 1:
            raise ValueError("Unknown or ambiguous illustrative gain")
        q = hits[0]
        options.append(
            {"gain": gain, "path": [q["driver"], target], "prediction": q["predicted"]}
        )
    return {
        "curves": options,
        "eligible": len(good),
        "proposed": len(item["scenarios"]),
        "gap": fit["max_sd"],
        "method": "compact",
        "target": target,
        "fit": frozen["artifact_sha256"],
    }
