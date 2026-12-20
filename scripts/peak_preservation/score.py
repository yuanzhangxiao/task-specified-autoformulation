"""Post-lock scoring on all requests and the separate joint omissions."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import batch
from scripts.graph_release import locks, release
from scripts.shape_response import landmarks, measure

from . import study


def _summary(records, *, peaks=True):
    table = measure.summary(records, peaks=peaks)
    return {key: table[key] for key in ("prior", "selected")}


def _detail(result):
    chosen = result.get("solution")
    return {
        "before": result.get("previous"),
        "choice": result["choice"],
        "reason": result["reason"],
        "new_calls": result.get("new_calls", 0),
        "trials": len(result.get("trials", {})),
        "accepted": sum(
            not v["review"]["reasons"]
            for v in result.get("trials", {}).values()
            if "review" in v
        ),
        "restored": result.get("improved_eligibility", False),
        "metrics": chosen["metrics"] if chosen else None,
        "preservation": chosen["review"] if chosen else None,
    }


def run(out, root, initial, prior, paths):
    lock = study.verify(root, initial, prior, paths)
    original = batch.verify(
        prior / "forecasts", prior / "base", prior / "numerical3", paths
    )
    plan = sealed_read(root / "plan.json")["config"]["config"]
    with _lock(out):
        method = {
            "study": study.identity(),
            "score": {
                p.name: content_hash(p.read_text())
                for p in [
                    Path(__file__),
                    Path(measure.__file__),
                    Path(measure.evaluate.__file__),
                    Path(measure.paired_score.__file__),
                ]
            },
        }
        pin = locks.pin(
            out,
            {
                "locked": lock["artifact_sha256"],
                "original": original["artifact_sha256"],
            },
            method,
        )
        ledger = []
        fitted = []
        supplement = []
        by_packet = {}
        choices = {}
        for p in sorted(paths):
            _, rows = release.packet(p)
            drivers = landmarks.support(rows)
            signals = drivers[0]["events"] if len(drivers) == 1 else {}
            refit = []
            held = []
            for fold, meta in plan["cases"][p.name].items():
                key = p.name + "/" + fold
                if not signals and not meta["omit"]:
                    continue
                source = refit if not meta["omit"] else held
                measure._fold(source, prior, root, rows, p.name, fold, meta, signals)
                item = sealed_read(root / key / "record.json")
                if "export" in item:
                    choices[key] = _detail(sealed_read(root / key / "fit/export.json"))
            if sorted(r["event"] for r in held) != sorted(
                r["trajectory_id"] for r in rows
            ):
                raise ValueError("Incomplete forecasts")
            if signals:
                by_packet[p.name] = {
                    "held": _summary(held),
                    "training": _summary(refit),
                }
                for label, c in plan["pairs"].items():
                    if c["packet"] != p.name:
                        continue
                    key = p.name + "/" + label
                    ex, _ = measure.load(root / key)
                    if "choice" in ex:
                        choices[key] = _detail(ex)
                    supplement.extend(measure._paired(prior, root, rows, c, label))
            ledger.extend(held)
            fitted.extend(refit)
        # Do not report comparisons never attempted by this continuation.
        for item in ledger + fitted:
            item["scores"] = {k: item["scores"][k] for k in ("prior", "selected")}
        if len(ledger) != original["requested"]:
            raise ValueError("Missing original falls through")
        return sealed_write(
            out / "scores.json",
            locks.plain(
                {
                    "plan": pin,
                    "events": ledger,
                    "full_events": fitted,
                    "supplement": supplement,
                    "by_packet": by_packet,
                    "choices": choices,
                    "overall": _summary(ledger, peaks=False),
                    "pulse": _summary(
                        [r for r in ledger if r["packet"] in by_packet], peaks=False
                    ),
                }
            ),
        )


if __name__ == "__main__":
    p = study.parser()
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(run(a.out, a.root, a.initial, a.prior, a.paths)["artifact_sha256"])
