"""Export predictions of frozen fits in the public order for an independent reader."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import seal
from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.mechanism_effects import variations

from . import fit_panel, fixed, training, transfer


def tensor(t: training.Training, sys, loss: float) -> np.ndarray:
    """Event by target by knot. Append exact measured starts to free rollouts."""
    x = variations.integrate(sys, sys.fine).predictions
    if not np.isclose(t.loss(x)["loss"], loss, rtol=1e-8, atol=1e-10):
        raise ValueError("Replay did not recover the learned model")
    split = t.data.mesh.batch.sizes.cumsum()[:-1]
    levels = np.stack(np.split(t.data.mesh.unit[:, None] * x, split, axis=1))
    init = np.asarray(
        [[r["targets"][t.brief.keys[k]][0] for k in t.brief.y] for r in t.rows]
    )
    return np.concatenate((init[:, :, None], levels), axis=2)


def save(path: Path, values: np.ndarray):
    """Do not pickle executable objects. Refuse a changed deterministic rerun."""
    buf = io.BytesIO()
    np.save(buf, values, allow_pickle=False)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != buf.getvalue():
            raise ValueError("Changed training curve")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(buf.getvalue())
        tmp.replace(path)


def export(root: Path, base: Path, *, verify=False) -> str:
    """All diagnostic fits allow checking a behavior apart from winner selection."""
    selected = fixed.load(root / "fixed", transfer.PRIMARY)
    entries = fit_panel.design(root)
    paths = {
        ids.sha(root / "packets" / k / "proposer_prompt.txt")[:16]: k
        for k, v in entries.items()
        if v["primary"]
    }
    if paths.keys() != selected.keys():
        raise ValueError("Different primary systems")
    out = root / "curves"
    with _lock(out):
        plan = {
            "fixed": transfer.PRIMARY,
            "code": ids.sha(Path(__file__)),
            "design": fit_panel.DESIGN,
        }
        seal(out / "plan.json", plan)
        table = {}
        for key, _, bundle, _ in fixed.records(base):
            token = paths[key]
            case = bundle.group.case
            t = training.receive(root / "packets" / token)
            if (
                case.rows != t.rows
                or case.brief != t.brief
                or t.noisy
                or not t.measured.all()
            ):
                raise ValueError("Mismatch to original public training data")
            labels = {}
            for n, (slot, model) in enumerate(sorted(selected[key]["models"].items())):
                relative = f"{token}/{n:04}.npy"
                target = out / relative
                witness = ids.content_hash([plan, token, slot, model["witness"]])
                rcpt = target.with_suffix(".json")
                if verify or not rcpt.exists():
                    system, _, _ = bundle.group.build(slot)
                    save(target, tensor(t, system, model["loss"]))
                obj = {"replay": witness, "content": ids.sha(target)}
                ids.write(rcpt, obj)
                labels[slot] = {
                    "path": relative,
                    "sha256": obj["content"],
                    "loss": model["loss"],
                }
            d = selected[key]["selection"]["effects"]["declared"]
            table[token] = {
                "fits": labels,
                "code": key,
                "targets": t.brief.task.names("targets"),
                "events": [r["trajectory_id"] for r in t.rows],
                "original": selected[key]["primary"],
                "forecast": d["primary"]["key"],
                "scientific": d["scientific_first"]["choice"]["key"]
                if d["scientific_first"]["choice"]
                else None,
            }
            print(key, len(labels), "replays", flush=True)
        seal(out / "roster.json", {"plan": plan, "packets": table})
        return ids.sha(out / "roster.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--base", type=Path, default=Path("output"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    print("Replays", export(args.root, args.base, verify=args.verify))
