"""Restore the strict expanded comparison on a single protected training fold.

Read per-fold receipts only. The combined phase summary also contains fits
that saw this fold's omitted events and is deliberately unnecessary here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import audit_compensation_phases as phases

study = phases.study
release = study.protected.release


def _receipt(folder: Path, name: str, pin: str) -> dict:
    """Read a sealed checkpoint without invoking its compute-on-miss fallback."""
    saved = sealed_read(folder / f"{name}.json")
    if saved["upstream"] != pin:
        raise ValueError(f"Wrong upstream identity for {name}")
    return saved["result"]


def _sources(packet: dict, root: Path) -> tuple[dict, Path, str, dict]:
    """Bind the expanded graph and the separate phase study to the input choice."""
    if (
        packet["status"] != "ready"
        or not packet["numerical_agreement"]
        or "expanded_sha256" in packet
    ):
        raise ValueError("Expected an agreed original training fit")
    label = packet["label"]
    panel, strict = root / "verified", root / "phases"
    plan = sealed_read(panel / "plan.json")
    lock = sealed_read(panel / "locked.json")
    binding = sealed_read(strict / "plan.json")
    if (
        label not in lock["choices"]
        or len(label.split("/")) != 2
        or any(not n.replace("-", "_").isidentifier() for n in label.split("/"))
        or lock["plan"] != plan["artifact_sha256"]
        or binding["lock"] != lock["artifact_sha256"]
        or plan["policy"] != study.paths.POLICY
        or binding["policy"] != phases.POLICY
        or any(binding["code"][k] != plan[k] for k in ("source", "scripts", "policy"))
    ):
        raise ValueError("Wrong expanded rehearsal or phase plan")
    chosen = sealed_read(panel / label / "choice.json")
    pin = content_hash([lock["plan"], label, packet["choice_sha256"]])
    selected = _receipt(panel / label, "selection", pin)
    if (
        chosen["artifact_sha256"] != lock["choices"][label]
        or chosen["artifact_sha256"]
        != content_hash(
            selected | {"original": packet["choice_sha256"], "plan": lock["plan"]}
        )
        or chosen["status"] != "revised"
        or chosen["omitted"] != packet["omitted"]
        or chosen["original_nmse"] != packet["report"]["nmse"]
    ):
        raise ValueError("Unbound expanded choice")
    model = chosen["model"]
    arm = chosen["audit"]["selected"]
    ext = chosen["audit"]["arms"][arm]["extension"]
    if (
        not ext
        or model["contract"] != packet["contract"]
        or model["pin"] != content_hash([pin, arm, model["spec"], ext])
        or model["artifact_sha256"]
        != content_hash({k: v for k, v in model.items() if k != "artifact_sha256"})
    ):
        raise ValueError("Unbound expanded model")
    key = content_hash([binding, chosen["artifact_sha256"]])
    result = _receipt(strict / label, "audit", key)
    if (
        result["status"] != "diagnostic"
        or not result["arms"]["all_levels"]["agreement"]
    ):
        raise ValueError("No agreed all-level diagnostic")
    return chosen, strict / label, key, result


def _graph(p: dict, choice: dict) -> tuple:
    """Regenerate the extra edge and embed the restricted reference at zero gain."""
    c, train, steps = p["contract"], p["train"], p["fit"]["rk4_substeps"]
    parent = study.protected._engine(c, p["spec"], train, p["seed"], steps)
    evidence = study.paths.identify(parent, p["report"], p["curves"])
    audit = choice["audit"]
    joint = audit["arms"]["joint"]
    damaged = sorted(
        set.intersection(*(set(r["collateral"]) for r in joint["attempts"]))
    )
    arm = audit["arms"][audit["selected"]]
    spec = choice["model"]["spec"]
    if (
        not joint["agreement"]
        or evidence != choice["evidence"]
        or study.paths.extend(parent, evidence, damaged) != (spec, arm["extension"])
    ):
        raise ValueError("Expanded graph does not follow from the supplied fit")
    windows = phases.feedback_windows.assess(
        p["report"], p["curves"], parent.scales, train=train
    )
    limits = phases.feedback_limits.Limits(parent, windows, p["curves"])
    e = study.protected._engine(c, spec, train, p["seed"], steps)
    restricted = release._check(e, spec["formula"]["parameters"])
    if not restricted or restricted != p["restricted"] | {"fit": restricted["fit"]}:
        raise ValueError("New edge changed the restricted reference at zero gain")
    return e, restricted, limits, windows["selection"]


def coordinate_bounds(
    engine, route: dict, initial: dict
) -> dict[str, tuple[float, float]]:
    """Retain the phase solver bounds on the new comparison."""
    key = route["upstream_gain"]
    lo, hi = sorted((initial[key], 0.0))
    bounds = {key: (lo, hi)}
    if rate := route.get("log_rate"):
        span = np.median([r.time[-1] - r.time[0] for r in engine.rows])
        step = max(max(np.diff(r.time)) for r in engine.rows)
        bounds[rate] = (-np.log(span), -np.log(step))
    return bounds


def _within_bounds(engine, route: dict, initial: dict, params: dict) -> bool:
    """Enforce the sign-preserving gain and filter bounds of the phase solver."""
    return all(
        lo <= params[k] <= hi
        for k, (lo, hi) in coordinate_bounds(engine, route, initial).items()
    )


def _starts(
    folder: Path, pin: str, arm: dict, engine, limits, packet: dict, choice: dict
) -> list[dict]:
    """Recheck both strict terminals against every original protection."""
    refs = [packet[k] for k in ("report", "restricted", "original")]
    selected = choice["audit"]["arms"][choice["audit"]["selected"]]
    trial = selected["attempts"][selected["best"]]["shot"]
    if trial["parameters"] != choice["model"]["fit"]["parameters"]:
        raise ValueError("Changed second initialization")
    route = choice["evidence"]["nomination"]["route"]
    initial = packet["fit"]["parameters"] | {selected["extension"]["key"]: 0.0}
    rows = []
    for i in range(phases.POLICY["starts"]):
        tag = f"all_levels-{i}"
        shot = _receipt(folder, tag, pin)
        expected = trial["parameters"] if i else initial
        if (
            not shot["success"]
            or shot["keys"] != trial["keys"]
            or shot["parameters"].keys() != initial.keys()
            or shot["initial"].keys() != expected.keys()
            or not _within_bounds(engine, route, initial, shot["parameters"])
            or any(
                abs(shot["initial"][k] - v) > 1e-12 * max(1, abs(v))
                for k, v in expected.items()
            )
            or any(
                shot["parameters"][k] != v
                for k, v in initial.items()
                if k not in trial["keys"]
            )
        ):
            raise ValueError("Wrong or unsuccessful all-level start")
        checked = _receipt(folder, tag + "-check", content_hash([pin, shot]))
        row = phases._recheck(
            engine, limits, packet["curves"], refs, choice["evidence"], shot, True, i
        )
        if (
            row["violations"]
            or content_hash(row) != content_hash(checked)
            or {k: v for k, v in row.items() if k not in ("report", "interval")}
            != arm["attempts"][i]
        ):
            raise ValueError("All-level terminal replay failed")
        rows.append(row)
    if not study.verify._agreement(rows):
        raise ValueError("Independent all-level agreement failed")
    return rows


def expanded(packet: dict, root: Path) -> dict:
    """Return a new training packet for the admitted all-level terminal."""
    choice, folder, pin, result = _sources(packet, root)
    e, restricted, limits, selection = _graph(packet, choice)
    if (
        selection != result["selection"]
        or limits.compare(packet["curves"]) != result["baseline"]
    ):
        raise ValueError("Wrong paired training comparison")
    arm = result["arms"]["all_levels"]
    rows = _starts(folder, pin, arm, e, limits, packet, choice)
    proof = study.verify.fit._diagnose(e.contract, e.spec, e.train)
    receipt, model = study.verify._accept(e, rows, proof, pin)
    if proof["mean_excluded"] or not model or receipt != arm["admission"]:
        raise ValueError("All-level admission failed")
    fit = model["fit"]
    report = next(r["report"] for r in rows if r["report"]["fit"] == fit)
    curves = e.replay(dict(fit))[1]["curves"]
    return packet | {
        "expanded_route": choice["evidence"]["nomination"]["route"],
        "expanded_sha256": content_hash([pin, arm, model["artifact_sha256"]]),
        "spec": model["spec"],
        "fit": fit,
        "report": report,
        "curves": curves,
        "restricted": restricted,
        "action": receipt["admission"]["action"],
        "diagnosis": receipt["admission"]["reasons"],
    }
