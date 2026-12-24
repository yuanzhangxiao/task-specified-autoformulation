"""Validate an optional cluster-side handoff against the local two-stage run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.hypothesis_expansion import delivery
from scripts.latent_hybrid import worker

from . import nominations as q
from . import records as r
from . import relay


def templates(job, p):
    partial = {}
    for count in range(1, 4):
        tags = [dict.fromkeys(relay.TRANSFER, "") for _ in range(count)]
        req = delivery.request(
            q.make({}, tags).packet(),
            p["rows"][0][1]["seed"],
            "direct",
            "forms",
            cap=1536,
        )
        req["messages"][1]["content"] = ""
        partial[str(count)] = req
    return {"prior": worker.digest(p), "job": job, "templates": partial}


def bundle(job, p):
    data = delivery.files(p)
    run = data["run.sh"]
    marker = b"module load GCCcore/13.2.0 Python/3.11.5\n"
    if run.count(marker) != 1:
        raise ValueError("Different cluster launcher")
    data["run.sh"] = run.replace(
        marker,
        marker + b'export PYTHONDONTWRITEBYTECODE=1\npython3 -B relay.py "$PWD" '
        b'|| { rc=$?; if [[ $rc == 42 ]]; then exit 0; else exit "$rc"; fi; }\n',
    )
    data.pop("plan.json")
    data.pop("SHA256SUMS")
    data["relay.py"] = Path(relay.__file__).read_bytes()
    data["bridge.json"] = json.dumps(templates(job, p), sort_keys=True).encode()
    data["SHA256SUMS"] = "".join(
        hashlib.sha256(raw).hexdigest() + "  " + k + "\n" for k, raw in data.items()
    ).encode()
    return data


def stage(root, pin):
    source = ids.read(root / "states_plan.json", pin)
    proofs = {}
    for seed in r.SEEDS:
        job = f"states-{seed}"
        prev = read_json(root / "jobs" / job / "plan.json")
        if worker.digest(prev) != source["jobs"][job]:
            raise ValueError("Unexpected predecessor")
        target = root / "bridge" / f"forms-{seed}"
        target.mkdir(parents=True, exist_ok=True)
        for name, b in bundle(job, prev).items():
            path = target / name
            if path.is_symlink() or (path.exists() and path.read_bytes() != b):
                raise ValueError("Different job stage")
            if not path.exists():
                with path.open("xb") as writer:
                    writer.write(b)
        proofs[job] = ids.sha(target / "SHA256SUMS")
    return ids.write(root / "bridge.json", {"predecessor": pin, "proofs": proofs})[
        ids.DIGEST
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("plan")
    args = cli.parse_args()
    print(stage(args.root, args.plan))
