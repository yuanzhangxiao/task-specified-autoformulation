"""Resolve mesh disagreements while preserving all original checks."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release
from scripts.orion_feedback.data import Event
from scripts.orion_grouped import cold

from . import boxes, edits, flow, optimize, predict, search, train

LEVELS = (2, 4, 8, 16)


class Panel(optimize.Panel):
    """Apply exactly the same pathway, boundary and mesh checks at finer steps."""

    def __init__(self, data: list[Event], factor: int):
        if factor not in LEVELS:
            raise ValueError("Invalid audit resolution")
        self.y = np.concatenate([e.y[1:] for e in data])
        self.fine = flow.Inputs(data, factor)
        self.finer = flow.Inputs(data, 2 * factor)
        self.idle = flow.Inputs(
            [Event(e.t, np.zeros_like(e.t), e.y) for e in data], factor
        )
        self.stress = flow.Inputs(optimize._stress(data), factor)


class Audit:
    def __init__(self, data: list[Event]):
        self.data = data
        self.panels = {}

    def probe(self, terms: tuple[str, ...], point: np.ndarray, factor: int) -> dict:
        """Collect independent failed evaluations as well as successes."""
        try:
            if factor not in self.panels:
                self.panels[factor] = Panel(self.data, factor)
            return self.panels[factor].audit(terms, point)
        except (ArithmeticError, ValueError) as error:
            return {"failure": str(error)}

    def check(
        self, terms: tuple[str, ...], point: np.ndarray, first: dict | None = None
    ) -> dict:
        """Revisit an unresolved mesh. Never retry a converged but inactive pathway."""
        history = []
        for factor in LEVELS:
            info = (
                first
                if first is not None and factor == 2
                else self.probe(terms, point, factor)
            )
            history.append({"factor": factor, "audit": info})
            if "failure" not in info or info.get("grid_difference", np.inf) <= 1e-3:
                break
        return {"audit": info, "factor": history[-1]["factor"], "checks": history}


def _recover(root: Path, plan: str, path: Path, rows: list[dict]) -> dict:
    """Repeat mesh checks of the trials actually fitted, without changing the path."""
    parent = sealed_read(path / "parent.json")["parent"]["model"]
    data, _, p = optimize.basis(rows, parent)
    audit = Audit(data)
    summary = {}
    for arm in search.ARMS:
        choice = sealed_read(path / arm / "choice.json")
        base = choice["choice"]["initial"]
        winner = {
            "terms": [],
            "point": p.tolist(),
            "audit": base,
            "id": "initial",
            "factor": 2,
        }
        log = {}
        for tag in sorted(choice["history"]):
            if not tag.startswith("round-") or tag.endswith("-rank.json"):
                continue
            entry = sealed_read(path / arm / tag)
            if entry["artifact_sha256"] != choice["history"][tag]:
                raise ValueError("Invalid entry")
            trial = entry["value"]
            if trial["point"] is None:
                log[tag] = {"audit": trial["audit"], "factor": None, "checks": []}
                continue
            graph = search.export(parent, trial["point"], trial["terms"])
            terms, point = predict.unpack(graph)
            trial_key = content_hash([plan, entry["artifact_sha256"]])
            info = locks.stage(
                root / arm,
                Path(tag).stem,
                trial_key,
                partial(audit.check, terms, point, trial["audit"]),
            )
            log[tag] = info
            if (
                "failure" not in info["audit"]
                and info["audit"]["training_nmse"] < winner["audit"]["training_nmse"]
            ):
                winner = {
                    "terms": trial["terms"],
                    "point": trial["point"],
                    "id": Path(tag).stem,
                    "factor": info["factor"],
                    "audit": info["audit"],
                }
        if len(log) != choice["choice"]["counts"]["attempted"]:
            raise ValueError("Missing trial")
        summary[arm] = {
            "winner": winner,
            "checks": log,
            "model": search.export(parent, winner["point"], winner["terms"]),
        }
    return summary


def identity():
    return {
        "prediction": predict.identity(),
        "bounds": content_hash(Path(boxes.__file__).read_text()),
        "audit": content_hash(Path(__file__).read_text()),
    }


def replay(root: Path, fit: Path, packet: Path, workers: int) -> dict:
    cold.separate(root, [fit, packet])
    text, rows = release.packet(packet)
    done, conf, _ = train.locked(fit, text, rows)
    with _lock(root):
        code = identity()
        pin = locks.pin(root, {"training": done["artifact_sha256"]}, code)
        todo = {
            part: (root / part, pin, fit / part, train.subset(rows, omit))
            for part, omit in conf["assign"].items()
        }
        result = train.execute(_recover, todo, workers)
        if code != identity():
            raise ValueError("Changed numerical audit")
        return sealed_write(root / "review.json", {"plan": pin, "parts": result})


def wider(root: Path, fit: Path, packet: Path) -> dict:
    """Control for wider effects with adaptive resolution on the original equations."""
    text, rows = release.packet(packet)
    cold.separate(root, [fit, packet])
    tr, conf, _ = train.locked(fit, text, rows)
    if conf["assign"] != {"full": []}:
        raise ValueError("Control requires the complete training set")
    parent = sealed_read(fit / "full" / "parent.json")["parent"]["model"]
    data, fixed, point = optimize.basis(rows, parent)
    panel = optimize.Panel(data)
    check = Audit(data)
    with _lock(root):
        pin = locks.pin(
            root, {"starting_fit": tr["artifact_sha256"], "type": "wider"}, identity()
        )
        results = {}
        for k in boxes.POLICIES:
            p = point.copy()
            lo, hi = edits.bounds(())
            audit = check.check((), p)
            log = []
            for i in range(boxes.STEPS):
                idx = boxes.faces(p, lo, hi, k)
                if not len(idx):
                    break
                lo[idx] *= 2
                hi[idx] *= 2
                key = content_hash([pin, k, p.tolist(), lo.tolist(), hi.tolist()])
                trial = locks.stage(
                    root,
                    f"{k}-{i}",
                    key,
                    partial(boxes.solve, panel, p, fixed, lo, hi, boxes.CAP),
                )
                new = np.array(trial["point"])
                refined = locks.stage(
                    root,
                    f"{k}-{i}-audit",
                    content_hash([key, trial]),
                    partial(check.check, (), new, trial["audit"]),
                )
                keep = search._loss(refined) < search._loss(audit)
                log.append(
                    {
                        "trial": trial,
                        "resolved": refined,
                        "retained": keep,
                        "lower": lo.tolist(),
                        "upper": hi.tolist(),
                    }
                )
                if not keep:
                    break
                p = new
                audit = refined

            def compare(q=p, normalized=data, level=audit["factor"]):
                scores = boxes._inspect(normalized, q)
                scores["mesh"] = 2 * level
                if level > 2:
                    scores["max_gap_fine"] = max(
                        check_curve(e, (), q, level) for e in normalized
                    )
                return scores

            final = locks.stage(
                root, k + "-integration", content_hash([pin, log, k]), compare
            )
            results[k] = {
                "history": log,
                "point": p.tolist(),
                "independent": final,
                "audit": audit,
            }
        return sealed_write(root / "domain.json", {"plan": pin, "comparison": results})


def check_curve(e: Event, terms: tuple[str, ...], p: np.ndarray, factor: int) -> float:
    """Maximum discrepancy in training SD on the final mesh versus DOP853."""
    reference, _ = predict.integrate(e, terms, p)
    high = flow.Flow(flow.Inputs([e], factor * 2), terms, jac=False).evaluate(p)
    return float(np.max(abs(high[:, -1] - reference[1:])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--bounds", action="store_true")
    a = p.parse_args()
    if a.bounds:
        ans = wider(a.root, a.fit, a.packet)
        for k, v in ans["comparison"].items():
            print(k, v["independent"])
    else:
        ans = replay(a.root, a.fit, a.packet, a.workers)
        for part, batch in sorted(ans["parts"].items()):
            print(
                part,
                {
                    arm: (
                        value["winner"]["factor"],
                        value["winner"]["audit"]["training_nmse"],
                    )
                    for arm, value in batch.items()
                },
            )


if __name__ == "__main__":
    main()
