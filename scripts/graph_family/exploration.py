"""Use event deletions to propose edits while fitting every candidate on all rows."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release
from scripts.orion_grouped import cold

from . import alternatives, optimize, predict, prefix, search, train


def identity() -> dict:
    return {
        "engine": prefix.identity(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in (Path(__file__), Path(alternatives.__file__))
        },
    }


def revise(folder: Path, pin: str, rows: list[dict], base: dict) -> dict:
    """Generate competing directions, then evaluate the two complete rollouts."""
    data, locked, point = optimize.basis(rows, base)
    panel = optimize.Panel(data)
    initial = locks.stage(folder, "initial", pin, partial(panel.audit, (), point))
    if "failure" in initial:
        raise ValueError("Unverified starting graph")
    best = {"id": "initial", "terms": [], "point": point.tolist(), "audit": initial}
    log, trials = [], []
    excluded = set()
    for j in range(search.ROUNDS):
        terms = tuple(best["terms"])
        point = np.asarray(best["point"])
        _, pool = search.offered("broad", j, set(terms) | excluded, 0)
        if len(pool) < 2:
            break
        tag = content_hash([pin, best, pool])
        step = f"round-{j:02d}"
        proposal = locks.stage(
            folder,
            step + "-rank",
            tag,
            partial(
                alternatives.choose,
                panel.grid,
                panel.y,
                point,
                terms,
                optimize.live(point, locked),
                pool,
            ),
        )
        pair = proposal["chosen"]
        if len(pair) != 2 or len(set(pair)) != 2 or not set(pair) <= set(pool):
            raise ValueError("Invalid competing directions")
        before = best["id"]
        scores = {}
        for i, addition in enumerate(pair):
            name = f"{step}-{i}"
            trial = locks.stage(
                folder,
                name,
                content_hash([tag, addition]),
                partial(panel.fit, (*terms, addition), np.r_[point, 0.0], locked),
            )
            trials.append(trial)
            loss = search._loss(trial)
            scores[name] = {
                "added": addition,
                "loss": loss if np.isfinite(loss) else None,
                "failure": trial["audit"].get("failure"),
            }
            if loss < search._loss(best) - 1e-12 * max(1.0, search._loss(best)):
                best = {
                    "id": name,
                    **{k: trial[k] for k in ("point", "terms", "audit")},
                }
        if best["id"] != before:
            excluded.clear()
        else:
            excluded.update(pair)
        log.append(
            {
                "before": before,
                "after": best["id"],
                "scores": scores,
                "gap": proposal["full_gap"],
                **{k: v for k, v in proposal.items() if k != "scores"},
            }
        )
    return search._summary("alternative", trials, initial, best, log)


def fit(packet: Path, root: Path, reuse: Path | None = None) -> dict:
    """Always recheck the complete public data and the complete parent history."""
    cold.separate(root, [packet, *([reuse] if reuse else [])])
    text, rows = release.packet(packet)
    config = train.configuration(text, rows, "all")
    with _lock(root):
        code = identity()
        plan = locks.pin(root, config, code)
        parent = train.prepare(root / "full", text, rows, reuse)
        base = parent["parent"]["model"]
        key = content_hash([plan, parent["artifact_sha256"]])
        history = revise(root / "path", key, rows, base)
        last = history["selected"]
        graph = search.export(base, last["point"], last["terms"])
        predict.unpack(graph)
        if code != identity():
            raise ValueError("Source changed during training")
        return sealed_write(
            root / "training.json",
            {
                "plan": plan,
                "parent": parent["artifact_sha256"],
                "choice": history,
                "model": graph,
                "assessment": "unresolved",
            },
        )


def locked(packet: Path, fitted: Path) -> tuple[dict, dict, list[dict]]:
    text, rows = release.packet(packet)
    config = train.configuration(text, rows, "all")
    token = cold.check_plan(fitted, config, identity())
    training = sealed_read(fitted / "training.json")
    parent = sealed_read(fitted / "full" / "parent.json")
    if (
        training["plan"] != token
        or training["parent"] != parent["artifact_sha256"]
        or parent["public"] != config["inputs"]
    ):
        raise ValueError("Different training data or starting graph")
    pick = training["choice"]["selected"]
    graph = search.export(parent["parent"]["model"], pick["point"], pick["terms"])
    if graph != training["model"] or "failure" in pick["audit"]:
        raise ValueError("Different fitted model")
    predict.unpack(graph)
    return training, config, rows


def issue(packet: Path, fitted: Path, root: Path, requests: list | None = None) -> dict:
    """Use one all-event fit, either for calibration or for external commands."""
    cold.separate(root, [packet, fitted])
    training, config, rows = locked(packet, fitted)
    bank = predict.requests(config, rows, requests)["full"]
    with _lock(root):
        stamp = {
            "training": training["artifact_sha256"],
            "requests": content_hash(bank),
            "external": requests is not None,
        }
        code = identity()
        plan = locks.pin(root, stamp, code)
        curves = prefix.batch(root / "events", plan, training["model"], bank)
        if code != identity():
            raise ValueError("Source changed during forecasting")
        return sealed_write(
            root / "issued.json", {"plan": plan, **stamp, "curves": curves}
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="action", required=True)
    for action in ("fit", "predict"):
        p = steps.add_parser(action)
        p.add_argument("packet", type=Path)
        p.add_argument("--root", type=Path, required=True)
        if action == "fit":
            p.add_argument(
                "--reuse", type=Path, help="Verified complete starting fit only"
            )
        else:
            p.add_argument("--fit", type=Path, required=True)
            p.add_argument(
                "--requests",
                type=Path,
                help="Input-only requests. Omit for calibration.",
            )
    a = parser.parse_args()
    if a.action == "fit":
        out = fit(a.packet, a.root, a.reuse)
        print(out["choice"]["counts"], out["model"]["terms"])
    else:
        requests = release.read_json(a.requests) if a.requests else None
        if a.requests and not isinstance(requests, list):
            raise ValueError("Supply a list of input-only requests")
        out = issue(a.packet, a.fit, a.root, requests)
    print(out["artifact_sha256"])


if __name__ == "__main__":
    main()
