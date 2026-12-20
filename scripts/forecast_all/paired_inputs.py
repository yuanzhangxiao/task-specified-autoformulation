"""Hold out a unique input change and its controls together, using designs only."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release

from . import fit, issue, prepare


def identity() -> dict:
    return {
        "forecast": issue.identity(),
        "pairs": content_hash(Path(__file__).read_text()),
    }


def _same_design(a: dict, b: dict, driver: str) -> bool:
    return all(a[k] == b[k] for k in ("initial", "time", "covariates")) and all(
        a["inputs"][k] == b["inputs"][k] for k in a["inputs"] if k != driver
    )


def discover(events: dict[str, dict]) -> list[dict]:
    """Require the same start, grid and other external inputs. Flag auxiliaries."""
    if not events:
        raise ValueError("Missing requests")
    schema = {"initial", "inputs", "time", "covariates", "auxiliaries"}
    if any(set(e) != schema for e in events.values()):
        raise ValueError("Only forecast designs are allowed")
    first = next(iter(events.values()))
    if any(
        first[k].keys() != e[k].keys()
        for e in events.values()
        for k in schema - {"time"}
    ):
        raise ValueError("Channel roles changed across events")
    cases = []
    for k in sorted(first["inputs"]):
        ranges = {j: set(e["inputs"][k]) for j, e in events.items()}
        for j, e in sorted(events.items()):
            levels = set().union(*(v for i, v in ranges.items() if i != j))
            if len(levels) != 1 or levels == ranges[j]:
                continue
            controls = {
                i: sorted(
                    a
                    for a, y in e["auxiliaries"].items()
                    if other["auxiliaries"][a] != y
                )
                for i, other in sorted(events.items())
                if i != j and _same_design(e, other, k)
            }
            retain = sorted(events.keys() - controls.keys() - {j})
            status = "ready"
            if not controls:
                status = "no_control"
            elif len(retain) < 2:
                status = "too_few_remaining"
            cases.append(
                {
                    "event": j,
                    "driver": k,
                    "value": next(iter(levels)),
                    "controls": controls,
                    "retain": retain,
                    "status": status,
                }
            )
    return cases


def requests(events: dict[str, dict], case: dict) -> list[dict]:
    """Return changed, artificial reset, then every actual control in ID order."""
    e, k = events[case["event"]], case["driver"]
    reset = e | {"inputs": e["inputs"] | {k: [case["value"]] * len(e["time"])}}
    return [e, reset, *(events[i] for i in sorted(case["controls"]))]


def _designs(rows: list[dict]) -> dict:
    events = {r["trajectory_id"]: inputs(r) for r in rows}
    if len(events) != len(rows):
        raise ValueError("Repeated event")
    return events


def manifest(paths: list[Path], roster: dict) -> dict:
    """Keep the denominator of the screen, including packets without any hits."""
    cases = {}
    for p in sorted(paths):
        text, rows = release.packet(p)
        for case in discover(_designs(rows)):
            train = [r for r in rows if r["trajectory_id"] in case["retain"]]
            cases[f"experiment-{len(cases):03d}"] = case | {
                "packet": p.name,
                "subset": content_hash([text, train]),
                "full": roster["records"][p.name + "/full"],
            }
    return {
        "source": roster["artifact_sha256"],
        "packets": sorted(p.name for p in paths),
        "cases": cases,
    }


def validate(result: dict, digest: str, designs: list[dict]) -> None:
    if result["recommendation"] != digest or [
        r["design"] for r in result["forecasts"]
    ] != [content_hash(e) for e in designs]:
        raise ValueError("Forecast method or event order differs")


def _run(
    root: Path, path: Path, base: Path, numerical: Path, case: dict, plan: str
) -> str:
    text, rows = release.packet(path)
    train = [r for r in rows if r["trajectory_id"] in case["retain"]]
    if content_hash([text, train]) != case["subset"]:
        raise ValueError("Different fitting subset")
    designs = requests(_designs(rows), case)
    with _lock(root):
        work, fitted = root / "base", root / "numerical"
        if (fitted / "recommendation.json").exists():
            digest = sealed_read(fitted / "recommendation.json")["artifact_sha256"]
        else:
            receipt = prepare.fit_one(work, text, train)
            digest = fit.extend(fitted, work, receipt["artifact_sha256"])[
                "artifact_sha256"
            ]
        panel = {}
        for mode, f, w, expected in [
            ("omitted", fitted, work, digest),
            (
                "included",
                numerical / path.name / "full",
                base / path.name / "full",
                case["full"],
            ),
        ]:
            context = issue.context(f, w, expected)
            public = case["subset"] if mode == "omitted" else content_hash([text, rows])
            if context["fit"]["public"] != public:
                raise ValueError("Incorrect training complement")
            result = issue.predict(context, designs)
            validate(result, expected, designs)
            panel[mode] = result
        lock = sealed_write(
            root / "predictions.json", {"plan": plan, "case": case, **panel}
        )
        return lock["artifact_sha256"]


def run(
    root: Path, base: Path, numerical: Path, paths: list[Path], workers: int
) -> dict:
    """Predict on omitted pairs and include a separate in-sample control."""
    if workers < 1 or any(
        p.resolve().is_relative_to(root.resolve())
        or root.resolve().is_relative_to(p.resolve())
        for p in [base, numerical, *paths]
    ):
        raise ValueError("Require positive worker count and separate folders")
    names = {p.name: p for p in paths}
    with _lock(root):
        code = identity()
        config = manifest(paths, fit.verify(numerical, base, paths))
        plan = locks.pin(root, config, code)
        results = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {
                pool.submit(
                    _run, root / k, names[case["packet"]], base, numerical, case, plan
                ): k
                for k, case in config["cases"].items()
                if case["status"] == "ready"
            }
            for job in as_completed(jobs):
                key = jobs[job]
                results[key] = job.result()
                print(f"{len(results)}/{len(jobs)} {key}", flush=True)
        if identity() != code or config != manifest(
            paths, fit.verify(numerical, base, paths)
        ):
            raise ValueError("Changed method or requests")
        return sealed_write(root / "locked.json", {"plan": plan, "results": results})


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--numerical", type=Path, required=True)
    parser.add_argument("public", type=Path, nargs="+")
    return parser


if __name__ == "__main__":
    parser = arguments()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(
        run(args.out, args.base, args.numerical, args.public, args.workers)[
            "artifact_sha256"
        ]
    )
