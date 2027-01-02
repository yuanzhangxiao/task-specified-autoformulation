"""Post-scoring trace export and independent equation replay on changed assignments."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths.integrate import inputs
from scripts.information_revision import comparison as c
from scripts.information_revision import serve, tables, upstream
from scripts.model_discovery import inputs as public_data
from scripts.robust_transfer import backup, models
from scripts.scratch_transfer import registry

from . import effects, issuance, method, reproduce, selector, validate


def _issued(root, group, sid, rep, label, report):
    tag = label + "." + rep
    checked = report["arms"][tag]
    path = root / group / "issued" / sid / tag / "forecasts.json"
    if p.sha(path) != checked["sha256"]:
        raise ValueError("Different stored forecast")
    doc = p.load(path)
    return {i: r["forecast"] for i, r in doc["responses"].items()}


def filter_curve(aliases: dict, fitted: dict, q: dict) -> dict:
    """Independent replay of a numerical substitute, with no statistical claim.

    Evolve (lag, left feature, change over the step) on unit time intervals.
    The forcing is a ramp between transformed knots. The exponential acts
    after projection onto the respective output coefficients, by linearity.
    """
    if set(q) != {"time", "inputs", "auxiliaries", "initial", "covariates"}:
        raise ValueError("Expected only public forcing and known starts")
    time = np.asarray(q["time"], dtype=float)
    x = q["inputs"] | q["auxiliaries"] | q["covariates"] | q["initial"]
    roles = sorted(aliases, key=lambda a: (a[0], int(a[1:])))
    targets = [aliases[a] for a in roles if a.startswith("y")]
    if (
        set(x) != set(aliases.values())
        or set(targets) != set(q["initial"])
        or len(time) < 2
        or not np.all(np.diff(time) > 0)
        or not fitted["duration"] > 0
    ):
        raise ValueError("Mismatched schedule or nonpositive time scale")
    raw = np.stack([np.broadcast_to(x[aliases[a]], time.shape) for a in roles], axis=1)
    spread = np.asarray(fitted["spread"])
    active = spread > 0
    transformed = np.zeros_like(raw, dtype=float)
    transformed[:, active] = np.tanh(
        (raw - fitted["center"])[:, active] / spread[active]
    )
    i, j = np.triu_indices(len(roles))
    features = np.column_stack(
        (np.ones(len(raw)), transformed, transformed[:, i] * transformed[:, j])
    )
    coeff = np.asarray(fitted["theta"])
    if coeff.shape != (4 * features.shape[1], len(targets)):
        raise ValueError("Different filter dimension")
    delta = np.zeros((len(raw), len(targets)))
    for ratio, beta in zip((1 / 32, 1 / 8, 1 / 2, 2), np.split(coeff, 4), strict=True):
        drive = features @ beta
        state = np.zeros(len(targets))
        for k, h in enumerate(np.diff(time) / (ratio * fitted["duration"])):
            a, b, c0 = expm([[-h, h, 0], [0, 0, 1], [0, 0, 0]])[0]
            state = a * state + b * drive[k] + c0 * (drive[k + 1] - drive[k])
            delta[k + 1] += state
    out = {}
    for k, target in enumerate(targets):
        initial = q["initial"][target]
        sd = fitted["sd"][k]
        if fitted["root"][k]:
            result = sd * (np.sqrt(initial / sd) + delta[:, k]) ** 2
        else:
            result = initial + sd * delta[:, k]
        result[0] = initial
        if not np.isfinite(result).all():
            raise ArithmeticError("Nonfinite independent substitute")
        out[target] = result
    return out


def _verification(scales, q, route, prediction, cache):
    """Compare like for like. A substitute is never treated as the original model."""
    selected = route["selected"]
    if selected is None or prediction["selected"] != backup.name(selected):
        raise ValueError("Expected a registered primary")
    if prediction["served"] == route["primary"]:
        point = selected
    else:
        point = next(
            (
                k["value"]
                for k in route["alternatives"]
                if k["id"] == prediction["served"]
            ),
            None,
        )
    aliases, units, var = scales
    if prediction["served"].startswith("invariant-") and point:
        stamp = p.digest([q, aliases, prediction["served"]])
        if stamp not in cache:
            cache[stamp] = filter_curve(aliases, point, q)
        return {
            "state": "checked",
            **validate.discrepancy(prediction["curve"]["targets"], cache[stamp], var),
        }
    if not point or "model" not in point or point.get("addition"):
        return {"state": "outside_flow_scope", "max_sd": None, "rms_sd": None}
    stamp = p.digest([q, aliases, units, backup.identity(point)])
    if stamp not in cache:
        eq = validate.system(aliases, point)
        try:
            other = validate.replay(eq, units, q)
        except (FloatingPointError, ArithmeticError):
            other = None
        cache[stamp] = other
    if (exact := cache[stamp]) is None:
        return {"state": "integration_failed", "max_sd": None, "rms_sd": None}
    return {
        "state": "checked",
        **validate.discrepancy(prediction["curve"]["targets"], exact, var),
    }


def _entry(t, models_by_arm, questions, forecasts, observed, group, job, ledger, cache):
    """No ODE predictions are replaced, even on failed comparisons."""
    n = len(questions)
    source = validate.units(t.rows)
    if source != (t.data.info["scale"], t.data.info["duration"]):
        raise ValueError("Mismatched physical scales")
    var = c.variances(t.rows)
    traces = {}
    for key, route in models_by_arm.items():
        curves = []
        losses = []
        for j in range(n):
            q = questions[str(j)]
            guess = forecasts[key][str(j)]
            if guess["curve"]["time"] != q["time"]:
                raise ValueError("Wrong clock")
            values = guess["curve"]["targets"]
            result = _verification((t.brief.keys, source, var), q, route, guess, cache)
            loss = {}
            for target, scale in var.items():
                y = observed[target][j]
                if values[target][0] != y[0] or len(values[target]) != len(y):
                    raise ValueError("Wrong event")
                loss[target] = (
                    c.mean(
                        (a - b) ** 2
                        for a, b in zip(values[target][1:], y[1:], strict=True)
                    )
                    / scale
                )
            err = c.mean(loss.values())
            losses.append(err)
            curves.append(
                {
                    "targets": values,
                    "loss": loss,
                    "fallback": guess["curve"]["fallback"],
                }
            )
            ledger.append(
                {
                    "job": job,
                    "arm": key,
                    "batch": group,
                    "index": j,
                    "forecast": guess["selected"],
                    "served": guess["served"],
                    "fallback": guess["curve"]["fallback"],
                    "loss": err,
                    **result,
                }
            )
        if group == "training":
            effects.compare(c.mean(losses), route["selected"]["result"]["loss"])
        traces[key] = curves
    return {
        "questions": questions,
        "reference": observed,
        "series": traces,
        "variance": var,
    }


def _source(custody, score, panel, public):
    result = {}
    for name in issuance.BATCHES:
        if name == "original":
            obj = reproduce.locked(
                public / "reference.json", score["original_references"][panel]["sha256"]
            )
        else:
            key = f"{panel}/{name}/reference.json"
            obj = reproduce.locked(custody / key, score["files"][key])
        result[name] = {sid: case["targets"] for sid, case in obj["systems"].items()}
    return result


def run(root, public, custody, panel, audit, digest, dest, *, verify=False):
    summary = p.load(audit / "summary.json", digest)
    reg = p.load(audit / "registration.json", summary["registration"])
    train = p.load(root / "training/lock.json", reg["training"]["artifact"])
    score = reproduce.locked(custody / "scoring-release.json", reg["scoring"])
    if (
        reg["panel"] != panel
        or train["method"] != p.digest(method.version())
        or panel not in issuance.PANELS
    ):
        raise ValueError("Unregistered panel or method")
    truth = _source(custody, score, panel, public)
    current = p.save(
        dest / "registration.json",
        {
            "digest": digest,
            "training": train["method"],
            "panel": panel,
            "code": p.sha(Path(__file__)),
            "check": p.sha(Path(validate.__file__)),
        },
        verify=verify,
    )
    packets = registry.cases(public, train["manifest"])
    reports = {}
    paths = {}
    for name in issuance.BATCHES:
        paths[name] = public if name == "original" else custody / panel / name
        reports[name] = registry.cases(
            paths[name], score["panels"][panel][name]["manifest"]
        )
    cache = {}
    ledger = []
    changed = {}
    for job, row in train["jobs"].items():
        if len(set(row["models"].values())) == 1:
            continue
        sid, rep = job.split("/")
        source = root / "jobs" / job
        meta = p.load(source / "case.json", row["decision"])
        routes = {key: upstream.model(source, meta, key) for key in selector.ARMS}
        t = public_data.load(*registry.public_paths(public, packets[sid])).data
        inputs_only = {str(i): inputs(r) for i, r in enumerate(t.rows)}
        train_values = {k: [r["targets"][k] for r in t.rows] for k in t.data.info["sd"]}
        predicted = {
            k: {s: serve.answer(t, route, q)[0] for s, q in inputs_only.items()}
            for k, route in routes.items()
        }
        layers = {
            "training": _entry(
                t,
                routes,
                inputs_only,
                predicted,
                train_values,
                "training",
                job,
                ledger,
                cache,
            )
        }
        for name in issuance.BATCHES:
            scores = p.load(
                audit / "cases" / name / (sid + ".json"),
                summary["batches"][name]["files"][sid],
            )
            item = reports[name][sid]
            question = reproduce.locked(
                paths[name] / item["schedules"], item["sha256"]["schedules"]
            )
            group = {v["slot"]: v["schedule"] for v in question["batch"]}
            forecasts = {k: _issued(root, name, sid, rep, k, scores) for k in routes}
            layers[name] = _entry(
                t, routes, group, forecasts, truth[name][sid], name, job, ledger, cache
            )
        equations = {
            k: {
                "id": backup.identity(v["selected"]),
                "description": models.equations(t.brief, v["selected"]),
                "graph": v["selected"]["model"],
                "theta": v["selected"]["result"]["theta"],
            }
            for k, v in routes.items()
        }
        folder = dest / "jobs" / job
        changed[job] = p.save(
            folder / "traces.json",
            {
                "plan": current,
                "case": row["decision"],
                "roles": t.brief.keys,
                "scales": t.data.info,
                "equations": equations,
                "groups": layers,
            },
            verify=verify,
        )
    checked = [r for r in ledger if r["state"] == "checked"]
    result = {
        "rows": len(ledger),
        "checked": len(checked),
        "filters_checked": sum(r["served"].startswith("invariant-") for r in checked),
        "unique_integrations": len(cache),
        "largest_difference_sd": max((r["max_sd"] for r in checked), default=None),
    }
    record = {
        "plan": current,
        "jobs": changed,
        "summary": result,
        "integrations": tables._csv(dest / "accuracy.csv", ledger, verify)
        if ledger
        else None,
    }
    return {"pin": p.save(dest / "index.json", record, verify=verify), **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("root", "public", "panel", "custody", "audit", "digest", "dest"):
        parser.add_argument(
            "--" + k, type=str if k in ("panel", "digest") else Path, required=True
        )
    parser.add_argument("--verify", action="store_true")
    print(p.encode(run(**vars(parser.parse_args()))).decode())


if __name__ == "__main__":
    main()
