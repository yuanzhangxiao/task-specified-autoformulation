"""Check numerical reproducibility after all requests have been locked."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import study as roster
from scripts.graph_choice import score, study
from scripts.graph_panel import freeze
from scripts.graph_release import locks

from . import replay


def simulators(base, choice):
    def one(key):
        if key == "balance":
            graph = sealed_read(base / "graph/export.json")
            return lambda e: replay.balance(graph, e)
        if key == "protected_response":
            edit = sealed_read(base / "response/guard/export.json")
            return lambda e: replay.split(edit, e)
        if key == "oscillator":
            model = sealed_read(base / "feedback.json")["value"]["model"]
            return lambda e: replay.loop(model, e, inhibitor=False)
        if key == "compact":
            return lambda e: replay.pulse(choice["model"], e)
        if key == "cycle":
            return lambda e: replay.loop(choice["model"], e, inhibitor=True)
        raise ValueError("Missing independent integration method")

    return one


def check_panel(record, other):
    """The two invocations of the panel must issue the same curve."""
    for candidate, key in (("method", "panel"), ("previous", "prior")):
        method = record["methods"][key]
        a = record["attempts"][method]["predicted"]
        b = other["attempts"][other[candidate]]["predicted"]
        if method != other[candidate] or a != b:
            raise ValueError("Changed panel prediction or route")


def _audit(job):
    root, base, panel, previous, subset, events, out, stamp = job
    current = sealed_read(root / "issued" / subset / "curves.json")["value"]
    fixed = sealed_read(panel / subset / "curves.json")["value"]
    older = None
    choice = sealed_read(root / subset / "choice.json")
    decision = sealed_read(base / subset / "decision.json")
    if previous and not subset.endswith("/full"):
        file = previous / "forecasts" / subset / "predictions.json"
        saved = sealed_read(file)["value"]
        older = dict(zip(sorted(events), saved["forecasts"], strict=True))
    key = content_hash([stamp, subset, events, current, fixed, older])
    f = simulators(base / subset, choice)

    def run():
        result = {}
        solvers = {}
        for name, request in sorted(events.items()):
            report = current[name]
            check_panel(report, fixed[name])
            prior = report["methods"]["prior"]
            stats = {}
            sd = decision["scales"]
            if older:
                orig = older[name]
                if orig["design"] != report["design"]:
                    raise ValueError("Prior campaign used another numerical request")
                old = orig["attempts"][orig["method"]]["predicted"]
                new = report["attempts"][prior]["predicted"]
                stats["old"] = {
                    "same": new == old,
                    "same_method": prior == orig["method"],
                    "same_science": saved["scientific_report"]
                    == decision["scientific_report"],
                    "max_sd": max(replay.difference(new, old, sd).values()),
                }
            replayed = {}
            for arm in (
                "balance",
                "protected_response",
                "oscillator",
                "compact",
                "cycle",
            ):
                entry = report["attempts"].get(arm)
                if not entry or entry["status"] != "forecast":
                    continue
                if arm not in solvers:
                    solvers[arm] = f(arm)
                ref = solvers[arm](request)
                replayed[arm] = replay.difference(entry["predicted"], ref, sd)
            stats["errors"] = replayed
            result[name] = stats
        return result

    return subset, locks.stage(out / subset, "gaps", key, run)


def summarize(rows):
    groups = defaultdict(list)
    old = []
    for subset, values in rows.items():
        for name, item in values.items():
            if "old" in item:
                old.append(item["old"])
            for method, channels in item["errors"].items():
                groups[method].append((max(channels.values()), subset, name))
    return {
        "count": sum(map(len, rows.values())),
        "prior": {
            "n": len(old),
            "exact": sum(q["same"] for q in old),
            "method_matches": sum(q["same_method"] for q in old),
            "scientific_report_matches": sum(q["same_science"] for q in old),
            "max_sd": max((q["max_sd"] for q in old), default=None),
        },
        "integrations": {
            arm: {"count": len(loss), "worst": list(max(loss))}
            for arm, loss in sorted(groups.items())
        },
    }


def run(root, base, compact, paths, panel, previous, out, workers):
    for other in (root, base, compact, panel, previous):
        if other:
            freeze._independent(out, other, paths)
    joint = score.verify(root, base, compact, paths)
    stamp = freeze.verify(base, paths, panel)
    with _lock(out):
        config = {
            "issued": joint,
            "base": stamp["artifact_sha256"],
            "prior": bool(previous),
        }
        code = {
            "study": study.identity(),
            "verify": content_hash(Path(__file__).read_text()),
            "equations": content_hash(Path(replay.__file__).read_text()),
        }
        pin = locks.pin(out, config, code)
        results = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            calls = [
                pool.submit(
                    _audit, (root, base, panel, previous, label, requests, out, pin)
                )
                for label, _, _, requests in roster.jobs(paths)
            ]
            for handle in as_completed(calls):
                tag, report = handle.result()
                results[tag] = report
                print(len(results), len(calls), tag, flush=True)
        return sealed_write(
            out / "verification.json",
            {"plan": pin, "results": results, "summary": summarize(results)},
        )


if __name__ == "__main__":
    parser = study.parser()
    parser.add_argument("--forecasts", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    report = run(
        a.root, a.base, a.compact, a.paths, a.forecasts, a.previous, a.out, a.workers
    )
    print(report["artifact_sha256"], report["summary"])
