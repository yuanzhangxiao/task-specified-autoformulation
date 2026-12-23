"""Commit predictions from A, then produce one complete blind response from B."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import assessment, bank, storage


def roster(folder: Path, protocol: str, manifest: str) -> dict[str, str]:
    reg = storage.read(folder / "protocol.json", protocol)
    members = storage.read(folder / "manifest.json", manifest)
    if (
        reg.get("version") != "orion-assessment-1"
        or reg.get("manifest") != manifest
        or reg.get("count") != len(members)
        or not members
        or not isinstance(members, dict)
    ):
        raise ValueError("Inconsistent public roster")
    base = folder / "public"
    if (
        base.is_symlink()
        or not base.is_dir()
        or set(base.glob("*.json")) != {base / (i + ".json") for i in members}
    ):
        raise ValueError("Incomplete public roster")
    for key, digest in members.items():
        if (
            not re.fullmatch("[a-f0-9]{24}", key)
            or ids.sha(base / (key + ".json")) != digest
        ):
            raise ValueError("Invalid public packet or identity")
    return members


def numeric(x) -> np.ndarray:
    """Require plain finite numbers, without string or Boolean coercion."""

    def check(s):
        if isinstance(s, list):
            return all(check(v) for v in s)
        return type(s) in (int, float)

    if not check(x):
        raise ValueError("Non-numeric value")
    data = np.asarray(x, dtype=float)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite value")
    return data


def prep(packet: dict, config: dict) -> tuple:
    """Only pass designs, A outcomes and settings to the issuance step."""
    ids.exact(packet, {"time", "query", "sd", "a", "b"})
    for k in ("a", "b"):
        ids.exact(packet[k], {"x", "y"})
    time, sd = numeric(packet["time"]), numeric(packet["sd"])
    if (
        time.ndim != 1
        or sd.ndim != 0
        or not np.allclose(time, np.linspace(0, 1, len(time)), rtol=0, atol=1e-13)
    ):
        raise ValueError("Invalid unit clock or scale")
    d = bank.Design(
        time,
        packet["query"],
        numeric(packet["a"]["x"]),
        numeric(packet["b"]["x"]),
        float(sd),
        2 * float(sd),
    )
    if d.a.shape[1] != 2:
        raise ValueError("Invalid channel count")
    ya = numeric(packet["a"]["y"])
    a = d.response(ya, fitting=True)
    m = assessment.Review.prepare(d, "broad", config, config["transfer_grid"])
    design = content_hash(
        [storage.array_digest(x) for x in (d.time, d.a, d.b)] + [d.query, d.sd]
    )
    return m, a, float(ya[0, 0]), design


def issue(m: assessment.Review, a: np.ndarray, start: float, design: str):
    pos, w = m.bank.issue(a)
    forecasts = {}
    for fit, x in zip(m.bank.models, pos, strict=True):
        spec = fit.predictor(x)
        forecasts[fit.label] = {
            "mean": storage.array_digest(spec.mu),
            "loadings": storage.array_digest(fit.forecast),
        }
    return {
        "design": design,
        "start": start,
        "position": [x.tolist() for x in pos],
        "log_weights": w.tolist(),
        "predictive": forecasts,
        "dimensions": list(m.geometry.dimensions),
    }


def _work(args):
    path, digest, config, folder, anchor, already = args
    key = path.stem

    def run():
        packet = storage.read(path, digest)
        m, a, start, design = prep(packet, config)
        prediction = issue(m, a, start, design)
        if already is None:
            return prediction
        if prediction != already:
            raise ValueError("Issued predictions differ")
        raw = numeric(packet["b"]["y"])
        b = m.bank.design.response(raw, fitting=False)
        if raw[0, 0] != start:
            raise ValueError("B has different preparation")
        pos = tuple(np.array(x) for x in already["position"])
        w = np.array(already["log_weights"])
        return m.assess(
            a, b, pos, w, storage.stream(config, "transfer", design), details=True
        )

    return key, locks.stage(folder, key, anchor, run)


def run(
    stage: str,
    folder: Path,
    protocol: str,
    manifest: str,
    root: Path,
    workers: int,
    issued: str | None = None,
):
    """Bind every B assessment to a single externally committed A forecast roster."""
    if stage not in ("issue", "assess") or (stage == "issue") != (issued is None):
        raise ValueError("Require --issued exactly for assessment")
    members = roster(folder, protocol, manifest)
    cfg = storage.settings()
    with _lock(root):
        plan = storage.bind(
            root, {"protocol": protocol, "manifest": manifest}, "transfer"
        )
        before = {}
        if issued is not None:
            locked = ids.read(root / "issued.json", issued)
            before = locked["rows"]
            if locked["plan"] != plan or set(before) != set(members):
                raise ValueError("Different issuance")
        jobs = [
            (
                folder / "public" / (key + ".json"),
                members[key],
                cfg,
                root / stage,
                issued or plan,
                before.get(key),
            )
            for key in sorted(members)
        ]
        rows = dict(storage.parallel(_work, jobs, workers))
        if len(rows) != len(members):
            raise ValueError("Missing decisions")
        if issued is None:
            frozen = ids.write(root / "issued.json", {"plan": plan, "rows": rows})
            return {"issued": frozen[ids.DIGEST], "count": len(rows)}
        submission = {k: r["submission"] for k, r in rows.items()}
        raw = storage.export(root / "submission.json", submission)
        details = ids.write(
            root / "assessed.json", {"issued": issued, "submission": raw, "rows": rows}
        )
        return {"submission": raw, "assessed": details[ids.DIGEST], "count": len(rows)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["issue", "assess"])
    p.add_argument("--folder", required=True, type=Path)
    p.add_argument("--protocol", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--issued")
    p.add_argument("--workers", type=int, default=1)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
