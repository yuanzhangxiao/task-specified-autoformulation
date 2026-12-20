"""Measure input response and event accuracy only after the paired study is locked."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release

from . import fit, issue, paired_inputs, report, score


def contrast(time: list, start: int, observed, forecast, reset, control) -> dict:
    """Measure a full paired waveform and separate the change in other supplies."""
    t, obs, a, b, c = [
        np.asarray(s, dtype=float) for s in (time, observed, forecast, reset, control)
    ]
    if not 0 < start < len(t) or any(
        s.shape != (len(t),) or not np.isfinite(s).all() for s in (t, obs, a, b, c)
    ):
        raise ValueError("Misaligned or non-finite waveform")
    pred, direct, other = a - c, a - b, b - c
    if not np.allclose(pred, direct + other, atol=1e-10, rtol=1e-10):
        raise ArithmeticError("Response components do not add up")
    j = start + int(np.argmax(abs(obs[start:])))
    k = start + int(np.argmax(abs(pred[start:])))
    length = np.linalg.norm(obs[start:])
    error = np.linalg.norm((pred - obs)[start:])
    return {
        "start": float(t[start]),
        "time": float(t[j]),
        "observed": float(obs[j]),
        "predicted": float(pred[j]),
        "input_only": float(direct[j]),
        "auxiliary_only": float(other[j]),
        "max_abs_input": float(max(abs(direct[start:]))),
        "predicted_peak": float(pred[k]),
        "predicted_peak_time": float(t[k]) if pred[k] != 0 else None,
        "contrast_rmse": float(error / np.sqrt(len(t) - start)),
        "relative_error": float(error / length) if length else None,
        "curves": {
            "time": t.tolist(),
            "observed": obs.tolist(),
            "predicted": pred.tolist(),
            "input_only": direct.tolist(),
            "auxiliary_only": other.tolist(),
        },
    }


def assess(case: dict, rows: list[dict], run: dict, mode: str) -> list[dict]:
    """Score both issued forecasts even if a method switch prevents attribution."""
    changed, reset, *controls = run["forecasts"]
    record = {r["trajectory_id"]: r for r in rows}
    row = record[case["event"]]
    scales = score._scales([record[k] for k in case["retain"]])
    series = row["inputs"][case["driver"]]
    start = max(1, next(i for i, x in enumerate(series) if x != case["value"]))
    out = []
    for name, control in zip(sorted(case["controls"]), controls, strict=True):
        ctr = record[name]
        a, b, c = [e["attempts"][e["method"]] for e in (changed, reset, control)]
        one = changed["method"] == reset["method"] == control["method"]
        ym = score.error(row, a, scales)
        cm = score.error(ctr, c, scales)
        for y in sorted(row["targets"]):
            stats = {}
            if one:
                obs = np.subtract(row["targets"][y], ctr["targets"][y], dtype=float)
                stats = contrast(
                    row["time"],
                    start,
                    obs,
                    a["predicted"][y],
                    b["predicted"][y],
                    c["predicted"][y],
                )
                if not case["controls"][name] and any(
                    stats["curves"]["auxiliary_only"]
                ):
                    raise ValueError("Identical requests gave different forecasts")
            out.append(
                {
                    "packet": case["packet"],
                    "arm": mode,
                    "driver": case["driver"],
                    "event": case["event"],
                    "control": name,
                    "changed_auxiliaries": case["controls"][name],
                    "target": y,
                    "method": changed["method"],
                    "control_method": control["method"],
                    "reset_method": reset["method"],
                    "event_nmse": ym["nmse"],
                    "control_nmse": cm["nmse"],
                    "target_nmse": ym["per_target"][y],
                    "unvaried": case["driver"]
                    in changed["support"]["unvaried_in_training"],
                    "comparison": "same_model" if one else "changed_method",
                    **stats,
                }
            )
    return out


def verified(root: Path, base: Path, numerical: Path, paths: list[Path]) -> tuple:
    """Bind every experiment to the original panel and replay the three designs."""
    locked = sealed_read(root / "locked.json")
    plan = sealed_read(root / "plan.json")
    roster = fit.verify(numerical, base, paths)
    expected = paired_inputs.manifest(paths, roster)
    jobs = {k for k, v in expected["cases"].items() if v["status"] == "ready"}
    if (
        locked["plan"] != plan["artifact_sha256"]
        or plan["code"] != paired_inputs.identity()
        or plan["config"] != expected
        or set(locked["results"]) != jobs
    ):
        raise ValueError("Incompatible paired run")
    paths_by_name = {p.name: p for p in paths}
    checked = []
    public = {}
    for k, receipt in sorted(locked["results"].items()):
        folder = root / k
        saves = sealed_read(folder / "predictions.json")
        case = expected["cases"][k]
        if (
            saves["artifact_sha256"] != receipt
            or saves["case"] != case
            or saves["plan"] != locked["plan"]
        ):
            raise ValueError("Predictions differ from lock")
        packet = paths_by_name[case["packet"]]
        text, rows = release.packet(packet)
        public[packet.name] = content_hash([text, rows])
        events = paired_inputs.requests(paired_inputs._designs(rows), case)
        for mode, f, w, expected_id, source in [
            (
                "omitted",
                folder / "numerical",
                folder / "base",
                saves["omitted"]["recommendation"],
                case["subset"],
            ),
            (
                "included",
                numerical / packet.name / "full",
                base / packet.name / "full",
                case["full"],
                content_hash([text, rows]),
            ),
        ]:
            paired_inputs.validate(saves[mode], expected_id, events)
            bundle = issue.context(f, w, expected_id)
            if (
                bundle["fit"]["public"] != source
                or issue.predict(bundle, events) != saves[mode]
            ):
                raise ValueError("Different fitting subset or predictions")
            checked.append((case, rows, saves[mode], mode))
    return locked, expected | {"public": public}, checked


def run(out: Path, root: Path, base: Path, numerical: Path, paths: list[Path]) -> dict:
    with _lock(out):
        panel, config, checked = verified(root, base, numerical, paths)
        pin = locks.pin(
            out,
            {"lock": panel["artifact_sha256"]},
            {
                p.name: content_hash(p.read_text())
                for p in (Path(__file__), Path(score.__file__), Path(report.__file__))
            },
        )
        rows = [r for data in checked for r in assess(*data)]
        summary = sealed_write(
            out / "responses.json",
            {
                "plan": pin,
                "cases": config["cases"],
                "packet_count": len(config["packets"]),
                "public": config["public"],
                "forecasts": panel["artifact_sha256"],
                "rows": rows,
            },
        )
        flat = [{k: v for k, v in row.items() if k != "curves"} for row in rows]
        keys = dict.fromkeys(k for row in flat for k in row)
        (out / "responses.csv").write_text(report._csv([keys | row for row in flat]))
        return summary


if __name__ == "__main__":
    parser = paired_inputs.arguments()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(
        run(args.out, args.root, args.base, args.numerical, args.public)[
            "artifact_sha256"
        ]
    )
