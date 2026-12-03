"""Prepare, launch, retrieve, and inspect a from-scratch 20B CSTR discovery test."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from jsonschema import validate
from jsonschema.exceptions import ValidationError

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from scripts import cstr_public_proposal_provider as worker
from scripts.revision_round_provider import digest, save

REPO = Path(__file__).resolve().parents[1]
BENCHMARK = "phase_c_cstr_controlled_reactor_mechanism_canonical_named_easy_reset_v1"
PUBLIC = REPO / "artifacts/phase-c-development-final-v2/public" / BENCHMARK
DEFAULT = REPO / "output/cstr-public-proposals-20b-v1"
HARD_BENCHMARK = BENCHMARK.replace("_easy_", "_hard_")
FITTING_IDS = tuple(f"train_{i:03d}" for i in range(0, 16, 2))
GROUP = "/scratch/group/p.nairr260351.000/u.yx126462"
INSTRUCTION = (
    "Construct one complete model independently. Use the public task and only the "
    "supplied training measurements. Write explicit analytic equations as strings "
    "in the response schema. Include every generated quantity, and identify "
    "conditions that make your model well defined. Include units, roles, input "
    "encoding and checks requested by the public task in your explanation."
)
# This rubric is recorded before calls and excluded from everything sent to the model.
AUDIT_RULE = (
    "Record direct recognition when the response uses feed minus accumulation "
    "of the supplied stock to determine reaction rate and uses it in the heat term, "
    "or gives an algebraically equivalent construction. Separately record a forward "
    "stock ODE and temperature ODE sharing a reaction rate, a stock equation without "
    "coupling, and temperature-only kinetics. Mentions of balances alone do not count. "
    "Record causal usability, parser/transport failures and forecast qualification "
    "separately. Equations require human or symbolic verification."
)


def record(fields: tuple[str, ...]) -> dict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {k: {"type": "string"} for k in fields},
        "required": list(fields),
    }


def reply_schema() -> dict:
    """Describe the equations, allowing an empty optional state/process list."""
    fields = {
        "differential_equations": ("state", "rhs", "initial"),
        "algebraic_equations": ("name", "expression"),
        "target_mappings": ("target", "expression"),
        "parameters": ("name", "restriction"),
    }
    props = {k: {"type": "array", "items": record(v)} for k, v in fields.items()}
    props["explanation"] = {"type": "string"}
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": props,
        "required": list(props),
    }


def measurements(rows: list[dict], ids=FITTING_IDS) -> list[dict]:
    """Sample all channels together at neighboring times in each fitting event."""
    fitting = {r["trajectory_id"]: r for r in rows if r["trajectory_id"] in ids}
    if set(fitting) != set(ids) or not all(k.startswith("train_") for k in ids):
        raise ValueError("Unexpected fitting event roster")
    panels = []
    for name in ids:
        row = fitting[name]
        t = row["time"]
        channels = {"time": t}
        for role in ("targets", "auxiliaries", "external_inputs"):
            channels.update(sorted(row[role].items()))
        if len(t) < 2 or any(len(c) != len(t) for c in channels.values()):
            raise ValueError("Need synchronized public channels")
        starts = {round(q * (len(t) - 2) / 6) for q in range(7)}
        indices = sorted(starts | {i + 1 for i in starts})
        values = [[float(f"{c[i]:.7g}") for c in channels.values()] for i in indices]
        if not all(math.isfinite(v) for sample in values for v in sample):
            raise ValueError("Training packet contains nonfinite evidence")
        panels.append({"event": name, "columns": list(channels), "samples": values})
    return panels


def prepare(root: Path, difficulty: str = "easy") -> dict:
    """Freeze all requests and deployment files before sending or inspecting replies."""
    if difficulty not in {"easy", "hard"}:
        raise ValueError("Expected CSTR easy or hard")
    benchmark = BENCHMARK if difficulty == "easy" else HARD_BENCHMARK
    packet = PUBLIC if difficulty == "easy" else PUBLIC.with_name(benchmark)
    public_task = (packet / "proposer_prompt.txt").read_text()
    train = read_seal(packet / "train.json")
    if train["name"] != "train":
        raise ValueError("Unexpected release split")
    evidence = measurements(train["rows"])
    user = (
        public_task
        + "\nAligned excerpts from eight public training events.\n"
        + json.dumps(evidence, separators=(",", ":"), allow_nan=False)
    )
    body = {
        "model": worker.transport.MODEL,
        "temperature": 0.8,
        "n": 1,
        "max_tokens": worker.MAX_TOKENS,
        "messages": [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": user},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "scientific_model",
                "strict": True,
                "schema": reply_schema(),
            },
        },
    }
    requests = {f"seed-{s}": {**body, "seed": s} for s in worker.SEEDS}
    scripts = REPO / "scripts"
    files = {
        "run_revision_round_20b.sh": scripts / "hpc/run_revision_round_20b.sh",
        "revision_round_provider.py": scripts / "cstr_public_proposal_provider.py",
        "revision_round_io.py": scripts / "revision_round_provider.py",
        "generation_transport.py": scripts / "matched_equation_hybrid_provider.py",
    }
    plan = {
        "protocol": worker.PROTOCOL,
        "benchmark": benchmark,
        "requests": requests,
        "revision": worker.transport.REVISION,
        "sha256": digest(requests),
        "worker_sha256": {
            k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()
        },
        "audit_rule_off_prompt": AUDIT_RULE
        if difficulty == "easy"
        else (
            "Record which latent states and equations were proposed, whether they "
            "are closed under the supplied inputs, and which three public heat "
            "contributions the generated temperature equation implements."
        ),
        "fit_events": FITTING_IDS,
        "evidence_sha256": digest(evidence),
        "public_task_sha256": hashlib.sha256(public_task.encode()).hexdigest(),
    }
    with _lock(root):
        path = root / "generate.json"
        if path.exists() and digest(json.loads(path.read_text())) != digest(plan):
            raise ValueError("A different plan is already present")
        for name, src in files.items():
            dest = root / name
            if dest.exists() and dest.read_bytes() != src.read_bytes():
                raise ValueError("Previously prepared worker differs")
            if not dest.exists():
                shutil.copyfile(src, dest)
        if not path.exists():
            save(path, plan)
        return worker.load_manifest(root)


def summarize(root: Path) -> dict:
    """Retain complete replies; separate delivery, parseability and mechanism review."""
    plan = worker.load_manifest(root)
    output = []
    for label, req in plan["requests"].items():
        path = root / "generate-responses" / f"{label}.json"
        if not path.exists():
            output.append({"label": label, "status": "pending"})
            continue
        item = json.loads(path.read_text())
        if (
            item["request_sha256"] != digest(req)
            or item["manifest_sha256"] != plan["sha256"]
        ):
            raise ValueError("Stored reply belongs to another request")
        row = {"label": label, "status": item["status"]}
        if item["status"] == "responded":
            resp = item["response"]
            if digest(resp) != item["response_sha256"]:
                raise ValueError("Response bytes changed")
            row.update(
                usage=resp.get("usage"), receipt=str(path), mechanism="needs_review"
            )
            try:
                model = json.loads(resp["choices"][0]["message"]["content"])
                validate(model, req["response_format"]["json_schema"]["schema"])
                row["model"] = model
                row["schema_status"] = "passed"
            except (TypeError, KeyError, IndexError, ValueError, ValidationError):
                row["schema_status"] = "failed"
        output.append(row)
    result = {
        "rows": output,
        "statuses": dict(Counter(row["status"] for row in output)),
        "audit_rule": plan["audit_rule_off_prompt"],
        "plan_sha256": plan["sha256"],
    }
    save(root / "summary.json", result)
    return result


def remote(root: Path, action: str) -> None:
    """Submit once per manifest, or retrieve the saved responses."""
    plan = worker.load_manifest(root)
    suffix = digest(plan["worker_sha256"])[:8]
    dest = f"{GROUP}/af-cstr-public-20b-{plan['sha256'][:16]}-{suffix}"
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "aces"]
    if action == "submit":
        subprocess.run([*ssh, f"mkdir -p {dest}"], check=True)
        names = sorted(worker.FILES | {"generate.json"})
        sources = [str(root / name) for name in names]
        subprocess.run(
            [
                "rsync",
                "--ignore-existing",
                "-e",
                "ssh -o BatchMode=yes",
                *sources,
                f"aces:{dest}/",
            ],
            check=True,
        )
        checksums = "\n".join(
            f"{hashlib.sha256((root / name).read_bytes()).hexdigest()}  {name}"
            for name in names
        )
        # A lost scheduler reply retains its exclusive submission intent.
        command = (
            f"cd {dest} && printf '%s\\n' '{checksums}' | sha256sum -c - && "
            "if mkdir submission 2>/dev/null; then "
            f"sbatch --parsable --job-name=af-cstr-public20b --time=00:20:00 "
            f"--export=ALL,AF_WAIT_FOR_RANK=0 --output={dest}/worker-%j.out "
            f"run_revision_round_20b.sh {dest} generate "
            ">submission/reply 2>submission/stderr; "
            "rc=$?; cat submission/reply submission/stderr; "
            'if [ "$rc" -ne 0 ]; then exit "$rc"; fi; '
            "if ! grep -Eq '^[0-9]+(;[^ ]+)?$' submission/reply; then "
            "echo 'Unconfirmed Slurm reply. Use status to reconcile.'; exit 75; fi; "
            "else cat submission/reply submission/stderr 2>/dev/null; "
            "echo 'Existing submission intent. Use status to reconcile.'; fi"
        )
        subprocess.run([*ssh, command], check=True)
    elif action == "fetch":
        subprocess.run(
            [
                "scp",
                "-o",
                "BatchMode=yes",
                "-r",
                f"aces:{dest}/generate-responses",
                str(root),
            ],
            check=True,
        )
    else:
        subprocess.run(
            [
                *ssh,
                f"cd {dest} && cat submission/reply submission/stderr; "
                "squeue -u \"$USER\" -n af-cstr-public20b -o '%i %T %R'; "
                "sacct -X -n -S now-7days --name=af-cstr-public20b "
                "--format=JobID,State,Elapsed",
            ],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("prepare", "submit", "fetch", "status", "summarize")
    )
    parser.add_argument("--difficulty", choices=("easy", "hard"), default="easy")
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    if args.root is None:
        args.root = (
            DEFAULT
            if args.difficulty == "easy"
            else (REPO / "output/cstr-hard-public-proposals-20b-v1")
        )
    if args.action == "summarize":
        result = summarize(args.root)
    else:
        plan = prepare(args.root, args.difficulty)
        result = {
            "five_seeds": list(worker.SEEDS),
            "sha256": plan["sha256"],
            "folder": str(args.root),
        }
        if args.action != "prepare":
            remote(args.root, args.action)
        if args.action == "fetch":
            result = summarize(args.root)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
