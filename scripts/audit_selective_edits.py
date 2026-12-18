"""Compare two fresh terminal replays to the actual lock and both controls."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import selective_admission as gate
from autoformalism.staged_topology import content_hash
from scripts import refit_selective_edits as study
from scripts.run_public_cstr_discovery import checkpoint

screen = study.screen
extra = screen.extra
solver = screen.refit.solver


def _losses(limit, reference: dict, curves: list, metrics: dict, focus: str) -> dict:
    """Evaluate level, waveform, extreme, individual phase and timing-window losses."""
    errors = limit.errors(curves)
    losses = {k: float(v[0]) for k, v in limit.losses(errors).items()}
    extra_losses = extra.measured(
        metrics,
        limit.compare(curves)["window_rmse"],
        limit.engine.names[limit.focus],
        limit.engine.scales,
    )
    return (
        losses
        | extra_losses
        | {
            "objective": metrics["unexposed"][focus]["nmse"],
            "pooled": reference["nmse"],
        }
        | {"pooled/" + k: v for k, v in reference["per_target"].items()}
    )


def _arm(data: dict, review: dict) -> list[gate.Replay]:
    """Use the active search coordinates only when comparing physical starts."""
    packet, old = data["packet"], data["original"]
    evidence = data["evidence"]
    e = solver.refit_feedback.engine_for(packet)
    limit = solver.anchors(e, evidence, old["curves"], packet["curves"])[1]
    pair = extra.study.previous.review.matched(evidence, evidence["selection"])["pair"]
    rows = []
    for i, attempt in enumerate(review["attempts"]):
        shot = attempt["shot"]
        keys = data["choice"]["chosen"]["keys"]
        screen.refit.audit._validate(
            shot, keys, data["budget"], packet["fit"]["parameters"], i
        )
        replay = (
            e.replay({"parameters": shot["parameters"]}) if shot["parameters"] else None
        )
        losses = {}
        same = False
        mechanism = False
        if replay and "report" in attempt:
            fit, pred = replay
            report = screen.refit.audit.release.fit._describe(e, *replay)
            mechanism = not report["reasons"]
            stats = extra.study.previous.coupled_metrics.assess(
                packet["train"], pred["curves"], e.scales, pair
            )
            losses = _losses(
                limit, pred, pred["curves"], stats, data["choice"]["focus"]
            )
            same = (
                fit == attempt["report"]["fit"]
                and stats == attempt["metrics"]
                and losses["objective"] == attempt["score"]
                and pred["nmse"] == attempt["training_nmse"]
            )
        rows.append(
            gate.Replay(
                start=i,
                initial={k: shot["initial"][k] for k in keys},
                losses=losses,
                budget=shot["budget"],
                calls=shot["calls"],
                replayed=same,
                terminal_matches=attempt["terminal_matches"]
                and shot["terminal_matches"],
                mechanism_ok=mechanism,
                guards_ok=not attempt["violations"],
                confirmed=review["agreement"],
            )
        )
    return rows


def compare(data: dict, edit: dict, reviews: dict) -> dict:
    """An expanded parent can itself be worse than the frozen model on a row."""
    current, old = data["packet"], data["original"]
    screen.neutral_edits.verify(current, edit)
    evidence = data["evidence"]
    e = solver.refit_feedback.engine_for(current)
    limit = solver.anchors(e, evidence, old["curves"], current["curves"])[1]
    pair = extra.study.previous.review.matched(evidence, evidence["selection"])["pair"]
    focus = data["choice"]["focus"]

    def baseline(p):
        stats = extra.study.previous.coupled_metrics.assess(
            p["train"], p["curves"], e.scales, pair
        )
        return _losses(limit, p["report"], p["curves"], stats, focus)

    anchor = baseline(current)
    locked = baseline(old)
    if (
        anchor.keys() != locked.keys()
        or old["fit"]["scales"] != current["fit"]["scales"]
        or old["train"] != current["train"]
        or not np.isclose(
            anchor["objective"], data["choice"]["loss"], atol=1e-13, rtol=1e-10
        )
    ):
        raise ValueError("Incompatible comparison")
    control = _arm(data, reviews["control"])
    trial = _arm(screen.extend(data, edit), reviews["challenger"])
    eps = {
        k: (
            extra.EXTRA_EPS
            if k == "window" or k.startswith(("pair/", "late/"))
            else solver.EPS
        )
        for k in anchor
        if k != "objective"
    }

    def decide(reference):
        return gate.decide(
            reference,
            control,
            trial,
            objective="objective",
            allowances=eps,
            minimum_gain=data["choice"]["threshold"],
        )

    against_parent = decide(anchor)
    against_lock = decide(locked)
    status = (
        "challenger_supported"
        if all(
            r["status"] == "challenger_supported"
            for r in (against_parent, against_lock)
        )
        else "keep_incumbent"
    )
    return {
        "status": status,
        "edit": edit["id"],
        "locked": locked,
        "parent": anchor,
        "allowances": eps,
        "control": control,
        "challenger": trial,
        "against_parent": against_parent,
        "against_lock": against_lock,
        "change_locked_decision": False,
    }


def run(source: Path, probes: Path, fits: Path, out: Path) -> dict:
    parents = sealed_read(source / "parents.json")
    menu = sealed_read(probes / "summary.json")
    results = sealed_read(fits / "summary.json")
    if (
        menu["code"] != screen.code()
        or results["screen"] != menu["artifact_sha256"]
        or results["implementation"] != content_hash(Path(study.__file__).read_text())
        or not all(
            t["training_only"] is True and t["changes_decisions"] is False
            for t in (parents, menu, results)
        )
        or parents["artifact_sha256"] != results["parents"]
        or results["parents"] != menu["parents"]
        or parents["records"].keys() != results["results"].keys()
    ):
        raise ValueError("Different fit experiment")
    policy = {
        "training_only": True,
        "changes_decisions": False,
        "fits": results["artifact_sha256"],
        "code": content_hash(Path(__file__).read_text()),
    }
    rows = {}
    with _lock(out):
        sealed_write(out / "plan.json", policy)
        for label, digest in parents["records"].items():
            data = screen.packet_at(source, label, digest)
            entry = results["results"][label]
            edit = study._prepare(data, menu["results"][label], menu["menus"][label])
            if edit != entry["edit"]:
                raise ValueError("Unverified refit")
            if edit is None:
                rows[label] = {"status": "keep_incumbent", "reason": "No nomination"}
                continue
            reviews = {}
            for arm in ("control", "challenger"):
                report = sealed_read(fits / label / arm / "review.json")["result"]
                if content_hash(report) != entry[arm]:
                    raise ValueError("Unverified terminal")
                reviews[arm] = report
            pin = content_hash([policy, label, digest, entry])
            record = checkpoint(
                out / label,
                "comparison",
                pin,
                lambda d=data, e=edit, r=reviews: compare(d, e, r),
            )
            rows[label] = {
                "status": record["status"],
                "digest": content_hash(record),
                "edit": edit["id"],
                "gain_over_control": record["against_lock"]["gain_over_control"],
                "gain_over_lock": record["against_lock"]["gain_over_incumbent"],
                "issues": {
                    k: record[k]["reasons"] for k in ("against_lock", "against_parent")
                },
            }
            print(label, rows[label], flush=True)
        return sealed_write(out / "summary.json", policy | {"results": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "probes", "fits", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    run(a.source, a.probes, a.fits, a.out)
