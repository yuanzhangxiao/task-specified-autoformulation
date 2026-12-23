"""Post-score analysis of a fixed pair of device presentations.

This reader requires the already committed test results. It has no route
back to model construction, fitting, selection, prediction or scoring.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from autoformalism.benchmarks.phase_b_generation import _scalar_input
from autoformalism.benchmarks.phase_c_protocols import phase_c_protocols
from autoformalism.fitting.public_fitting import _lock
from scripts.coupled_revision import numeric
from scripts.formal_evaluation import freeze, requests, score
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.official_test import equations, study
from scripts.official_test.design import design
from scripts.orion_grouped.cold import separate
from scripts.protected_rehearsal import detached, predict
from scripts.validation_review.study import _scores

from . import response, state_audit, windows

SPLITS = {"train": "train", "val": "validation", "test": "test"}


def summarize(time, y, predicted, scale: float, obs: response.Readout) -> dict:
    """Describe the error over thirds of the forecast, plus the input to the output."""
    t, y, p = (np.asarray(x, float) for x in (time, y, predicted))
    if (
        len(t) < 4
        or (len(t) - 1) % 3
        or y.shape != t.shape
        or p.shape != t.shape
        or not np.isfinite(scale)
        or scale <= 0
        or not np.isfinite(p).all()
        or abs(y[0] - p[0]) > 1e-8
        or not np.allclose(np.diff(t), t[1] - t[0], rtol=0, atol=1e-12)
    ):
        raise ValueError("Expected three equal blocks and a matched start")
    dr = response.drive(t, y, obs.decay)
    errors = p - y
    losses = np.square(errors[1:] / scale).reshape(3, -1)
    j = 2 * losses.shape[1]
    a, b = response.retention(obs.decay, t[-1] - t[j])
    earlier = float(a * errors[j])
    return {
        "nmse": float(losses.mean()),
        "max_error": float(np.max(abs(errors))),
        "thirds": losses.mean(1).tolist(),
        "last_share": float(losses[-1].sum() / losses.sum()) if losses.sum() else None,
        "last_observed_sd": float(y[j + 1 :].std()),
        "last_forecast_sd": float(p[j + 1 :].std()),
        "last_observed_drive": float((y[-1] - a * y[j]) / b),
        "last_forecast_drive": float((p[-1] - a * p[j]) / b),
        "final_error_from_past": earlier,
        "final_error_from_last_third": float(errors[-1] - earlier),
        "min_drive": float(dr.min()),
        "max_drive": float(dr.max()),
        **response.envelope(t, y, obs),
    }


def _cases(method: dict, tier: str) -> tuple[str, str]:
    """Resolve the two public names only for this retrospective comparison."""
    (a,) = (k for k in method["tasks"] if f"_functional_{tier}_reset_" in k)
    (b,) = (k for k in method["tasks"] if f"_opaque_{tier}_reset_" in k)
    if method["tasks"][a]["panel"] != method["tasks"][b]["panel"]:
        raise ValueError("Expected the same numerical panel")
    return a, b


def _paired(method, panels, reports, models, tier):
    a, b = _cases(method, tier)
    if (
        panels[a] != panels[b]
        or reports[a]["scales"] != reports[b]["scales"]
        or models[a]["model"] != models[b]["model"]
    ):
        raise ValueError("Presentations differ")
    for r, s in zip(reports[a]["events"], reports[b]["events"], strict=True):
        if (
            r["predicted"] != s["predicted"]
            or r["nmse"] != s["nmse"]
            or any(x["fallback"] or x["model"] != models[a]["model"] for x in (r, s))
        ):
            raise ValueError("Unpaired official forecasts")
    return a


def _event(row, more, forecast, easy, scale, spec, stepper, obs, schedule, parts):
    """Check the physical command, target, model, split and time coordinates."""
    (target,) = row["targets"]
    (signal,) = row["inputs"]
    if (
        any(row[k] != more[k] for k in ("targets", "trajectory_id", "inputs", "time"))
        or row["auxiliaries"]
        or not more["auxiliaries"]
        or row["trajectory_id"] != forecast["event"]
        or easy["event"] != forecast["event"]
    ):
        raise ValueError("Expected identical target and command across difficulties")
    t = np.asarray(row["time"])
    y = np.asarray(row["targets"][target])
    u = np.asarray(row["inputs"][signal])
    p = np.asarray(forecast["predicted"][target])
    q = np.asarray(easy["predicted"][target])
    if not np.allclose([_scalar_input(s, spec) for s in t], u, atol=1e-12, rtol=0):
        raise ValueError("Protocol does not describe the actual samples")
    z = state_audit.trace(stepper, obs, schedule, t, p, parts)
    stats = summarize(t, y, p, scale, obs)
    if (
        max(
            abs(float(((y[1:] - v[1:]) ** 2).mean() / scale**2) - f["nmse"])
            for v, f in ((p, forecast), (q, easy))
        )
        > 1e-10
    ):
        raise ValueError("Event scores differ from committed values")
    record = {
        "event": forecast["event"],
        "specification": spec,
        "time": t.tolist(),
        "input": u.tolist(),
        "measured": y.tolist(),
        "forecast": p.tolist(),
        "other_forecast": q.tolist(),
        "other_nmse": easy["nmse"],
        "auxiliaries": more["auxiliaries"],
        "hidden": z.states[:, :-1].tolist(),
        "stage_replay_error": z.maximum_gap,
        **stats,
    }
    if spec["kind"] == "sine":
        dt = float(t[1] - t[0])
        width = round(spec["period"] / dt)
        if width * 2 < len(t):
            if abs(width * dt - spec["period"]) > 1e-10 or not np.allclose(
                u[width:], u[:-width], rtol=0, atol=1e-12
            ):
                raise ValueError("Input does not repeat on the stated grid")
            record["cycles"] = state_audit.compare(obs, z, y, width, dt, parts)
    return record, z.stages


def _analyze(root, method, models, saved, split, request, score_id, stages):
    plan, summary, reports = _scores(root, method, score_id, split)
    public = ids.read(root / "intake/public/requests.json", request)
    private = ids.read(root / "intake/private/outcomes.json", plan["outcomes"])
    if plan["request"] != request or public["split"] != split:
        raise ValueError("Request mismatch")
    rows = score._restore(method, public, private)
    hard = _paired(method, rows, reports, models, "hard")
    easy = _paired(method, rows, reports, models, "easy")
    if reports[hard]["scales"] != reports[easy]["scales"]:
        raise ValueError("Mismatched scales")
    (scale,) = reports[hard]["scales"].values()
    slots = requests.schedules(method, public)[models[hard]["public"]]
    settings, base, proof = saved
    team, _ = predict.bind(base, settings, proof, slots)
    law = numeric.bundle(team, settings["model"])
    parts = settings["parts"]
    times = np.asarray(slots[0]["time"])
    dt = float(times[1] - times[0])
    clock = float(np.sum(law.schedules[0].dt) / (times[-1] - times[0]))
    if any(
        slot["time"] != slots[0]["time"]
        or not np.allclose(s.dt, clock * dt, atol=1e-12, rtol=0)
        for slot, s in zip(slots, law.schedules, strict=True)
    ):
        raise ValueError("Inconsistent forecast clocks")
    obs, stepper = state_audit.integrator(law, dt / parts, clock)
    protocols = [
        p for p in phase_c_protocols("alien_device") if p.split == SPLITS[split]
    ]
    events = {}
    for ref, row, other, f, g, sch in zip(
        protocols,
        rows[hard],
        rows[easy],
        reports[hard]["events"],
        reports[easy]["events"],
        law.schedules,
        strict=True,
    ):
        events[ref.protocol_id], stages[ref.protocol_id] = _event(
            row, other, f, g, scale, ref.specification, stepper, obs, sch, parts
        )
    return {
        "events": events,
        "readout": asdict(obs),
        "scale": scale,
        "parts": parts,
        "model": models[hard]["model"],
        "official_mean": summary["mean"],
    }


def analyze(train: Path, val: Path, test: Path, out: Path) -> dict:
    """Authenticate the original procedure, scores and commands. Checkpoint by split."""
    separate(out, [train, val, test])
    cert = study.results()
    pins = equations.registered()
    spec = design()
    bindings = {
        "train": (train, spec["training_request"], spec["training_score"]),
        "val": (val, spec["validation_request"], spec["validation_score"]),
        "test": (test, pins["request"], cert["summary"]),
    }
    method = freeze.load(test / "method", pins["method"])
    models = ids.read(test / "equations/equations.json", cert["equations"])["records"]
    hard, _ = _cases(method, "hard")
    binding = method["tasks"][hard]["binding"]
    if (
        binding["selection"] != models[hard]["selection"]
        or binding["public"] != models[hard]["public"]
    ):
        raise ValueError("Wrong deployment")
    with _lock(out), TemporaryDirectory(dir=out) as temp:
        plan = ids.write(
            out / "plan.json",
            {
                "code": {
                    name: ids.sha(Path(__file__).with_name(name + ".py"))
                    for name in ("device", "response", "state_audit", "windows")
                },
                "registered_results": study.ID,
                "method": pins["method"],
                "splits": {s: [q, r] for s, (_, q, r) in bindings.items()},
                "post_score": True,
                "new_predictions": 0,
            },
        )
        detached.unpack(test / "method/MODELS.zip", Path(temp), method["manifest"])
        rec, order, candidates, proof = predict.load(
            Path(temp) / binding["public"], binding["selection"]
        )
        saved = rec["primary"], candidates[order["order"][0]], proof
        stages = {}

        def restore(s: str) -> dict:
            root, request, receipt = bindings[s]
            return _analyze(root, method, models, saved, s, request, receipt, stages)

        data = {
            s: locks.stage(out, s, plan[ids.DIGEST], lambda s=s: restore(s))
            for s in bindings
        }
        ref = data["train"]
        if any(
            d[k] != ref[k]
            for d in data.values()
            for k in ("readout", "scale", "parts", "model")
        ):
            raise ValueError("Different deployment between splits")

        def match() -> dict:
            # On partial resume, recover the numerical stages in memory only.
            for s, block in data.items():
                if (
                    not stages.keys() >= block["events"].keys()
                    and locks.plain(restore(s)) != block
                ):
                    raise ValueError("Changed response on resume")
            events = {
                k: r for block in data.values() for k, r in block["events"].items()
            }
            # Use one test sine period as the diagnostic window for all events.
            t = events["test_fast_frequency"]["time"]
            width = round(
                events["test_fast_frequency"]["cycles"]["period"] / (t[1] - t[0])
            )
            obs = response.Readout(**ref["readout"])
            return {
                "rows": list(
                    windows.comparisons(events, stages, obs, ref["parts"], width)
                )
            }

        locks.stage(out, "matches", plan[ids.DIGEST], match)
        return ids.write(
            out / "device.json",
            {
                "plan": plan[ids.DIGEST],
                "readout": ref["readout"],
                "parts": ref["parts"],
                "scale": ref["scale"],
                "model": ref["model"],
                "names": models[hard]["equations"]["states"][:-1],
                "cases": {s: ids.sha(out / (s + ".json")) for s in (*data, "matches")},
                "alternate_gap_sd": models[hard]["alternate_gap_sd"],
                "easy_model": models[_cases(method, "easy")[0]]["model"],
            },
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "val", "test", "out"):
        ap.add_argument("--" + key, required=True, type=Path)
    print(analyze(**vars(ap.parse_args()))[ids.DIGEST])


if __name__ == "__main__":
    main()
