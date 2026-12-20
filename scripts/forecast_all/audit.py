"""Independently verify denominators, training scales and earlier paired forecasts."""

from __future__ import annotations

import argparse
from collections import Counter
from math import fsum, isclose, sqrt
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release


def _scale(values: list[float]) -> float:
    if min(values) == max(values):
        return 0.0
    mean = fsum(values) / len(values)
    return sqrt(fsum((x - mean) ** 2 for x in values) / len(values))


def _check_metric(stat: dict, actual: dict, predicted: dict, scales: dict) -> float:
    """Recompute without array arithmetic or a call to the scoring implementation."""
    errors = []
    for k, y in actual.items():
        curve = predicted[k]
        delta = [a - b for a, b in zip(y[1:], curve[1:], strict=True)]
        mse = fsum(d * d for d in delta) / len(delta)
        if not isclose(sqrt(mse), stat["rmse"][k], rel_tol=1e-10, abs_tol=1e-14):
            raise ValueError("Different raw RMSE")
        if scales[k] == 0.0:
            if stat["per_target"][k] is not None or stat["nmse"] is not None:
                raise ValueError("Zero scale was scored")
            continue
        error = mse / scales[k] ** 2
        if not isclose(error, stat["per_target"][k], rel_tol=1e-10, abs_tol=1e-14):
            raise ValueError("Different target NMSE")
        errors.append(error)
    if len(errors) != len(actual):
        return 0.0
    diff = abs(fmean(errors) - stat["nmse"])
    if not isclose(fmean(errors), stat["nmse"], rel_tol=1e-10, abs_tol=1e-14):
        raise ValueError("Different event NMSE")
    return diff


def _prior(name: str, prior: Path | None, study: Path | None) -> dict:
    compared = {}
    if prior:
        compared["registered"] = sealed_read(prior / "summary.json")["cases"][name][
            "events"
        ]
    if study:
        for k, folder, arm in (
            ("joint", "scores", "selected"),
            ("exact", "strict-scores", "strict"),
        ):
            s = sealed_read(study / folder / ("scores-" + name + ".json"))
            compared[k] = s["value"][arm]["events"]
    return compared


def _unissued(kind: str, previous: dict, record: dict, attempts: dict) -> str:
    """Distinguish an absent arm from a failed simulation within that arm."""
    name = record["methods"].get(kind)
    if previous["status"] == "abstained" and name is None:
        return "abstained"
    if previous["status"] == "failed" and name is not None:
        actual = attempts[name]
        if (
            actual["status"] == record["scores"][name]["status"] == "failed"
            and previous["reason"]
            == actual["reason"]
            == record["scores"][name]["reason"]
            and record["nmse"][kind] is None
            and "predicted" not in actual
        ):
            return "failed"
    raise ValueError("Changed earlier comparison group or failed simulation")


def run(
    out: Path,
    results: Path,
    forecasts: Path,
    paths: list[Path],
    prior: Path | None = None,
    study: Path | None = None,
) -> dict:
    """Compare against old artifacts only after independently fitting and scoring."""
    ledger = sealed_read(results / "ledger.json")
    summary = sealed_read(results / "summary.json")
    panel = sealed_read(forecasts / "locked.json")
    scoring = sealed_read(results / "plan.json")
    if (
        panel["artifact_sha256"] != scoring["config"]["forecasts"]
        or ledger["artifact_sha256"] != summary["ledger"]
        or ledger["plan"] != scoring["artifact_sha256"]
        or summary["plan"] != ledger["plan"]
    ):
        raise ValueError("Incomparable results")
    parents = {r["key"]: r["parent_export"] for r in ledger["decisions"]}
    if prior:
        original = sealed_read(prior / "locked.json")
        if (
            parents != original["decisions"]
            or sealed_read(prior / "summary.json")["lock"]
            != original["artifact_sha256"]
        ):
            raise ValueError("Original fitting decisions changed")
    by_id = {(r["packet"], r["event"]): r for r in ledger["events"]}
    if len(by_id) != len(ledger["events"]) or len(by_id) != panel["requested"]:
        raise ValueError("Duplicated or missing event")
    seen = set()
    maximum = 0.0
    verified = Counter()
    reported = Counter()
    comparisons = Counter()
    matched_failures = Counter()
    matched_abstentions = Counter()
    changed = Counter()
    for p in sorted(paths):
        prior_rows = _prior(p.name, prior, study)
        text, rows = release.packet(p)
        truths = {r["trajectory_id"]: r for r in rows}
        if any(set(v) != set(truths) for v in prior_rows.values()):
            raise ValueError("Different original design IDs")
        for key in sorted(k for k in parents if k.split("/")[0] == p.name):
            receipt = sealed_read(forecasts / key / "receipt.json")
            omit = receipt["events"]
            if receipt["artifact_sha256"] != panel["records"][key]:
                raise ValueError("Changed prediction roster")
            if not omit:
                continue
            fit = [r for r in rows if r["trajectory_id"] not in omit]
            if prior and sealed_read(prior / key / "export.json")[
                "public"
            ] != content_hash([text, fit]):
                raise ValueError("Changed fitting observations")
            scales = {
                k: _scale([x for r in fit for x in r["targets"][k]])
                for k in fit[0]["targets"]
            }
            predictions = sealed_read(forecasts / key / "predictions.json")["value"]
            if content_hash(predictions) != receipt["outputs"]:
                raise ValueError("Unexpected numerical forecasts")
            for event, output in zip(omit, predictions["forecasts"], strict=True):
                identity = p.name, event
                if identity in seen:
                    raise ValueError("Event scored more than once")
                seen.add(identity)
                record = by_id[identity]
                truth = truths[event]
                design = {
                    "initial": {n: y[0] for n, y in truth["targets"].items()},
                    **{
                        k: truth[k]
                        for k in ("time", "inputs", "covariates", "auxiliaries")
                    },
                }
                if (
                    content_hash(design) != output["design"]
                    or record["source"] != output["method"]
                    or key != p.name + "/" + record["fold"]
                ):
                    raise ValueError("Wrong event or method")
                for method, a in output["attempts"].items():
                    s = record["scores"][method]
                    if a["status"] == "forecast":
                        maximum = max(
                            maximum,
                            _check_metric(s, truth["targets"], a["predicted"], scales),
                        )
                        verified[method] += 1
                    elif s["status"] != "failed":
                        raise ValueError("Lost failed attempt")
                for k, data in prior_rows.items():
                    prev = data[event]
                    if prev["status"] == "forecast":
                        name = record["methods"][k]
                        comparisons[k] += 1
                        now = output["attempts"][name]
                        if prev["predicted"] != now.get("predicted") or not isclose(
                            prev["nmse"],
                            record["nmse"][k],
                            rel_tol=1e-10,
                            abs_tol=1e-14,
                        ):
                            changed[k] += 1
                    elif _unissued(k, prev, record, output["attempts"]) == "failed":
                        matched_failures[k] += 1
                    else:
                        matched_abstentions[k] += 1
                reported[output["method"]] += 1
    if seen != by_id.keys() or dict(reported) != summary["methods"]:
        raise ValueError("Events failed reconstruction")
    with _lock(out):
        pin = locks.pin(
            out,
            {
                "ledger": ledger["artifact_sha256"],
                "summary": summary["artifact_sha256"],
                "locked": panel["artifact_sha256"],
                "compare_registered": prior is not None,
                "compare_repair": study is not None,
            },
            {"code": content_hash(Path(__file__).read_text())},
        )
        return sealed_write(
            out / "verified.json",
            {
                "plan": pin,
                "events": len(seen),
                "old_parent_matches": len(parents) if prior else None,
                "maximum_absolute_nmse_gap": maximum,
                "verified": dict(verified),
                "compared": dict(comparisons),
                "matched_abstentions": dict(matched_abstentions),
                "matched_failures": dict(matched_failures),
                "changed": dict(changed),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "results", "forecasts", "prior", "study"):
        parser.add_argument(
            "--" + name, type=Path, required=name not in ("prior", "study")
        )
    parser.add_argument("public", type=Path, nargs="+")
    a = parser.parse_args()
    print(run(a.out, a.results, a.forecasts, a.public, a.prior, a.study))
