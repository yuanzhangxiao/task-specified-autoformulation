"""Independent fits after reversing channel names and hiding the task folders."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.formal_task import decode
from autoformalism.staged_topology import content_hash
from scripts.cross_response.order_control import _write
from scripts.graph_release import locks, release
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import replication

from . import neutral, positions


def rebinding(text: str, rows: list[dict], copy: int) -> tuple[str, list]:
    """Keep declaration order while reversing the lexicographic order of names."""
    task = decode(text, rows)
    names = sorted((c.name for c in task.channels), reverse=True)
    prefix = "symbol"
    while any(k.startswith(prefix) for k in names):
        prefix += "x"
    renamed, values = neutral.substitute(
        task, rows, {k: f"{prefix}{i:06d}" for i, k in enumerate(names)}
    )
    for sample in values:
        for role in neutral.ROLES:
            sample[role] = dict(reversed(list(sample[role].items())))
    # Give the control an independent source token as well as new symbols.
    packet = renamed.encode(content_hash(["anonymous", renamed.model_dump()]))
    other, data, _ = positions.number(decode(packet, values), values)
    return positions.encode(other, data, copy)


def prepare(root: Path, control: Path) -> dict:
    """Use only input declarations and training schedules, never saved models."""
    cold.separate(control, [root])
    source, _ = positions.original(root)
    record = sealed_read(root / "review.json")
    if "register" not in record:
        raise ValueError("Expected a positional task register")
    with _lock(control):
        dest = control / "compiled"
        if dest.is_symlink():
            raise ValueError("Unexpected input link")
        dest.mkdir(exist_ok=True)
        pairs = {}
        for k, row in record["tasks"].items():
            packet = rebinding(*release.packet(source / k), row["duplicate_index"])
            digest = content_hash(list(packet))
            folder = "input_" + digest[:20]
            if (
                digest != row["public"]
                or folder in pairs
                or release.packet(root / "compiled" / k) != packet
            ):
                raise ValueError("Different training problem under relabeling")
            _write(dest / folder, *packet)
            pairs[folder] = {"original": k, "public": digest}
        if pairs.keys() != {f.name for f in dest.iterdir()}:
            raise ValueError("Unexpected control entries")
        pin = locks.pin(
            control,
            {"register": record["artifact_sha256"]},
            {
                "control": content_hash(Path(__file__).read_text()),
                "numbering": content_hash(Path(positions.__file__).read_text()),
                "aliases": content_hash(Path(neutral.__file__).read_text()),
            },
        )
        return sealed_write(control / "pairs.json", {"plan": pin, "pairs": pairs})


def differences(a: dict, b: dict, pairs: dict) -> dict:
    """Compare all output histories and the rules that produced them."""
    if (
        not a
        or pairs.keys() != b.keys()
        or len(a) != len(b)
        or {v["original"] for v in pairs.values()} != a.keys()
    ):
        raise ValueError("Non-bijective control")
    details = {}
    for name, pair in pairs.items():
        key = pair["original"]
        x, y = a[key], b[name]
        if (
            x["public"] != pair["public"]
            or x["public"] != y["public"]
            or x["schedules"] != y["schedules"]
            or len(x["curves"]) != len(x["schedules"])
            or not x["curves"]
        ):
            raise ValueError("Changed task or prediction schedules")
        details[key] = {
            "events": len(x["curves"]),
            "matching": sum(
                i == j for i, j in zip(x["curves"], y["curves"], strict=True)
            ),
            **{
                h: x[h] == y[h]
                for h in ("construction", "decision", "scores", "receipts")
            },
        }
    return {
        "variants": len(details),
        **{
            k: sum(d[k] for d in details.values()) for k in next(iter(details.values()))
        },
        "details": details,
    }


def compare(root: Path, control: Path) -> dict:
    """Compare separate archives after verifying both schedules and selections."""
    pairs = prepare(root, control)
    a, b = [d / "run" / "connected" for d in (root, control)]
    checked = differences(
        replication._collect(a), replication._collect(b), pairs["pairs"]
    )
    return sealed_write(
        root / "invariance.json",
        checked
        | {
            "pairs": pairs["artifact_sha256"],
            "primary": sealed_read(a / "verified.json")["artifact_sha256"],
            "control": sealed_read(b / "verified.json")["artifact_sha256"],
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["prepare", "compare"])
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--control", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "prepare":
        print({"rebindings": len(prepare(args.root, args.control)["pairs"])})
    else:
        result = compare(args.root, args.control)
        print({k: v for k, v in result.items() if k != "details"})
