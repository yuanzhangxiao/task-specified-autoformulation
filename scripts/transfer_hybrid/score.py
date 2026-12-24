"""Open outer measurements only after all three policies have sealed forecasts."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids

from . import issue, science, train
from . import records as r


def loss(y, p, variance):
    """Mean over all original ticks per event. Average events without rounding."""
    if y.shape != p.shape or y.ndim != 2 or not np.isfinite(variance) or variance <= 0:
        raise ValueError("Invalid score inputs")
    by = np.mean((p - y) ** 2, axis=1) / variance
    if not np.isfinite(by).all():
        raise ValueError("Nonfinite metric")
    return {"mean": float(np.mean(by)), "events": by.tolist()}


def distinguish(item, actual):
    if item is None:
        return None
    observed = float(actual[item["event"], item["tick"]])
    d = abs(item["left"] - observed) - abs(item["right"] - observed)
    return item | {
        "observed": observed,
        "closer": "left" if d < 0 else "right" if d > 0 else "equal",
        "appreciable": item["rms"] > issue.GAP,
    }


def evaluate(row, cmd, meta, values, y, labels, proposals, data):
    """Evaluate every retained method as issued. No action follows a bad score."""
    scale = float(np.var(data.full.y))
    if y.shape != cmd.x[:, cmd.cut :, 0].shape:
        raise ValueError("Wrong forecast length")
    answers = {}
    n = data.split()[0].x.shape[1]
    for ident in train.POLICIES:
        item = row["primary"][ident]
        if item["variance"] != scale:
            raise ValueError("Wrong normalization")
        tags = meta["runs"][ident]
        rival = distinguish(tags["alternative"], y)
        if rival:
            ref, ralt = [
                values[f"{ident}_b{k}"]
                for k in (item["pick"]["branch"], rival["branch"])
            ]
            rival |= {
                "preferred_loss": loss(y, ref, scale)["mean"],
                "alternative_loss": loss(y, ralt, scale)["mean"],
            }
        offered = proposals[ident].states
        answers[ident] = {
            "score": loss(y, values[ident + "_refit"], scale),
            "prefix": loss(y, values[ident + "_prefix"], scale),
            "issues": tags["issues"],
            "prefix_issues": tags["prefix_issues"],
            "distinct_graphs": tags["distinct_graphs"],
            "alternative": rival,
            "alternative_failures": tags["alternative_failures"],
            "any": distinguish(tags["any"], y),
            "near": len(item["near"]),
            "terms": len(item["pick"]["terms"]),
            "states": item["graph"]["dimension"],
            "cost": item["graph"]["cost"],
            "refit_fallback": item["refit_fallback"],
            "charges": item["arms_cost"],
            "profile": science.routes(item),
            "truth": science.controlled(labels, item, offered, n),
            "training": item["training"],
            "selection": item["pick"]["selection"],
            "graph": ids.content_hash(issue.structure(item["pick"])),
            "equations": ids.content_hash([item["pick"]["terms"], item["refit"]]),
        }
    return {
        "group": labels["group"],
        "system": labels["system"],
        "output": labels["output"],
        "law": labels.get("law"),
        "common": row["common"],
        "events": len(y),
        "ticks": y.shape[1],
        "dt": data.dt,
        "train_variance": scale,
        "answers": answers,
        "paired": {k: distinguish(v, y) for k, v in meta["paired"].items()},
    }


def check_independent(root, history, design, solo):
    """Compare with a blind run in reverse order with no names or sample units."""
    receipt = ids.read(root / "standalone.json", solo)
    if receipt["engine"] != history["engine"] or receipt["design"] != design:
        raise ValueError("Other control")
    ids.exact(receipt["proofs"], set(history["results"]))
    for key, pin in history["results"].items():
        saved = ids.read(root / "standalone" / (key + ".json"), receipt["proofs"][key])
        d = ids.read(root / "decisions" / (key + ".json"), pin)
        if (
            saved["hash"] != ids.content_hash(d["primary"]["D"])
            or saved["training"] != d["context"]["training"]
            or saved["engine"] != receipt["engine"]
        ):
            raise ValueError("Mismatched deterministic control")


def score(root: Path, design: str, decisions: str, issued: str, *, solo=None):
    packet, history = train.open_run(root, design, decisions)
    states, forms = train.verified_proposals(
        root, design, history["states"], history["forms"]
    )
    if solo:
        check_independent(root, history, design, solo)
    locked = issue.confirm(root, design, decisions, issued)
    # First access to reserved observations. No scorer takes part in model selection.
    keybook = ids.read(root / "vault" / "key.json", packet["custody"])["labels"]
    ids.exact(keybook, set(packet["cases"]))
    results = {}
    for key, spec in sorted(packet["cases"].items()):
        raw = locked["cases"][key]
        row = ids.read(root / "decisions" / (key + ".json"), history["results"][key])
        fields = issue.names(row)
        vals = r.load(root / "issued" / (key + ".npz"), raw["arrays"], *fields)
        pred = dict(zip(fields, vals, strict=True))
        (y,) = r.load(root / "vault" / (key + ".npz"), spec["answers"], "y")
        results[key] = evaluate(
            row,
            r.request(root, key, spec),
            raw["details"],
            pred,
            y,
            keybook[key],
            train.policies(key, states, forms),
            r.training(root, key, spec),
        )
    payload = {
        "design": design,
        "decisions": decisions,
        "issued": issued,
        "blind_control": solo,
        "sources": r.sources("score", "science", "draws"),
        "cases": results,
    }
    return ids.write(root / "scores.json", payload)[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    for name in ("design", "decisions", "issued"):
        cli.add_argument(name)
    cli.add_argument("--solo")
    args = cli.parse_args()
    print(score(args.root, args.design, args.decisions, args.issued, solo=args.solo))
