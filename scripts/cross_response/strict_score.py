"""Readout of stricter structural preservation on the identical training omissions."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import integrated_forecast
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release, replay, score_panel

from . import audit, retrospective, score, strict, structure, study

ARMS = ("existing", "restricted", "strict")


def _predict(model, events):
    predictions = integrated_forecast.predict(model, events)
    audit._reported_domain(model, predictions)
    return predictions


def compare_case(
    path: Path,
    base: Path,
    root: Path,
    exact: Path,
    original: dict,
    stamp: dict,
    other: dict,
):
    _, rows = release.packet(path)
    lookup = {x["trajectory_id"]: x for x in rows}
    ledgers = {a: {} for a in ARMS}
    fits = {a: {} for a in ARMS}
    checks = {a: {} for a in ARMS}
    for key, f in stamp["cases"][path.name].items():
        ex, first = score._load(path, root, base, key, stamp)
        second = sealed_read(exact / path.name / key / "isolated.json")
        if second["artifact_sha256"] != other["results"][path.name][key]:
            raise ValueError("Wrong preservation receipt")
        model = ex["payload"]["choice"]["model"] if ex["route"] != "abstain" else None
        winners = strict.compare(model, first, second)
        cache = {}
        for arm, item in winners.items():
            selected = item["id"] if item else "original"
            fits[arm][key] = {
                "route": ex["route"],
                "chosen": selected,
                "decision": first["artifact_sha256"],
                "exact": second["artifact_sha256"],
            }
            if not f["omit"]:
                continue
            if selected not in cache:
                if item is None:
                    forecasts = {k: original["events"][k] for k in f["omit"]}
                else:
                    tr = item["model"]
                    structure.verify(tr)
                    forecasts = {
                        k: replay.score(
                            lookup[k],
                            ex["route"],
                            model["fit"]["scales"],
                            lambda events, tr=tr: _predict(tr, events),
                        )
                        | {"fold": key}
                        for k in f["omit"]
                    }
                    # This comparison diagnoses a failure of the guarantee even
                    # if the error in the protected output is numerically small.
                    y = second["primary"]["target"]
                    for k, forecast in forecasts.items():
                        old = original["events"][k]
                        if forecast["status"] == old["status"] == "forecast":
                            for n in set(model["contract"]["targets"]) - {y}:
                                if forecast["predicted"][n] != old["predicted"][n]:
                                    raise ValueError(
                                        "Protected output changed on new event"
                                    )
                issued = {
                    k: v for k, v in forecasts.items() if v["status"] == "forecast"
                }
                check = (
                    retrospective.check_omitted(
                        rows, issued, model["contract"], model["fit"]["scales"]
                    )
                    if issued
                    else None
                )
                cache[selected] = forecasts, check
            ledger, check = cache[selected]
            ledgers[arm].update(ledger)
            if check:
                checks[arm][key] = check
    if any(ledger.keys() != lookup.keys() for ledger in ledgers.values()):
        raise ValueError("Missing event")
    return {
        arm: score.summarize(ledgers[arm], fits[arm]) | {"checks": checks[arm]}
        for arm in ARMS
    }


def run(out: Path, root: Path, exact: Path, base: Path, paths: list):
    stamp = study.verified(root, paths)
    other = strict.verified(exact, paths, stamp)
    with _lock(out):
        pin = locks.pin(
            out,
            {"main": stamp["artifact_sha256"], "exact": other["artifact_sha256"]},
            {
                "methods": strict.implementation(),
                "scoring": score_panel._code(),
                "driver": {
                    p.name: content_hash(p.read_text())
                    for p in (
                        Path(__file__),
                        Path(score.__file__),
                        Path(retrospective.__file__),
                    )
                },
            },
        )
        results = {arm: {} for arm in (*ARMS, "original")}
        for path in sorted(paths):

            def one(path=path):
                # Replay the baseline independently. No earlier score is required.
                original = score.score_case(path, root, base, stamp)["original"]
                return {"original": original} | compare_case(
                    path, base, root, exact, original, stamp, other
                )

            values = locks.stage(out, "scores-" + path.name, pin, one)
            for k, record in values.items():
                results[k][path.name] = record
        totals = {}
        for arm, table in results.items():
            totals[arm] = {
                "total": score_panel.total(table),
                "features": retrospective.counts(
                    [rec for v in table.values() for rec in v["checks"].values()]
                ),
                "changed": score.changed(results["original"], table),
            }
        return sealed_write(
            out / "summary.json",
            {
                "plan": pin,
                "decisions": stamp["artifact_sha256"],
                "strict": other["artifact_sha256"],
                "results": totals,
                "training_only": True,
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("root", "strict", "out", "parents"):
        p.add_argument("--" + label, type=Path, required=True)
    p.add_argument("paths", type=Path, nargs="+")
    args = p.parse_args()
    print(
        run(args.out, args.root, args.strict, args.parents, args.paths)[
            "artifact_sha256"
        ]
    )
