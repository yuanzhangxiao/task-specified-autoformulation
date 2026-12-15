"""Stage, submit and verify one resumable ACES GPT-OSS-20B prompt batch."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from autoformalism.fitting.public_fitting import _lock
from scripts import prompt_20b_worker as worker
from scripts.revision_round_provider import digest, save

SCRIPTS = Path(__file__).resolve().parent
GROUP = "/scratch/group/p.nairr260351.000/u.yx126462"
# Previously staged fixed-seed requests must retain their original job identity.
FIXED_SEED_WORKER = "822110a67d1eeb87d13bd1f2e94a5d606af7c642e7db52207f20ddd9c14f3435"
SOURCES = {
    "run_revision_round_20b.sh": SCRIPTS / "hpc/run_revision_round_20b.sh",
    "revision_round_provider.py": SCRIPTS / "prompt_20b_worker.py",
    "revision_round_io.py": SCRIPTS / "revision_round_provider.py",
    "generation_transport.py": SCRIPTS / "matched_equation_hybrid_provider.py",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ordered_hash(value: dict) -> str:
    """Bind the exact field order used by the structured decoder."""
    return hashlib.sha256(json.dumps(value, allow_nan=False).encode()).hexdigest()


def _load(root: Path) -> dict:
    plan = worker.load_manifest(root)
    if "ordered_sha256" in plan and (
        _ordered_hash(plan["requests"]) != plan["ordered_sha256"]
    ):
        raise ValueError("Request property order changed")
    return plan


def prepare(
    root: Path,
    requests: dict[str, dict],
    *,
    keep_order: bool = False,
    sampling: str | None = None,
) -> dict:
    """Bind messages, schemas and executable files to one immutable run directory."""
    if not 1 <= len(requests) <= worker.MAX_CALLS:
        raise ValueError("Empty or oversized public prompt batch")
    calls = {}
    for label, packet in sorted(requests.items()):
        body = worker.request(label, **packet, sampling=sampling)
        Draft202012Validator.check_schema(packet["schema"])
        if keep_order:
            # Keep the historical order everywhere outside the supplied schema.
            body = json.loads(json.dumps(body, sort_keys=True, allow_nan=False))
            body["response_format"]["json_schema"]["schema"] = packet["schema"]
        calls[label] = body
    plan = {
        "protocol": worker.PROTOCOL,
        "revision": worker.transport.REVISION,
        "requests": calls,
        "sha256": digest(calls),
        "worker_sha256": {k: _sha(v) for k, v in SOURCES.items()},
    }
    if sampling is not None:
        plan["sampling"] = sampling
    if keep_order:
        plan["ordered_sha256"] = _ordered_hash(calls)
    with _lock(root):
        manifest = root / "generate.json"
        if manifest.exists() and sampling is None:
            prior = _load(root)
            original = plan["worker_sha256"] | {
                "revision_round_provider.py": FIXED_SEED_WORKER
            }
            if digest(prior) == digest(plan | {"worker_sha256": original}):
                return prior
        if manifest.exists() and digest(json.loads(manifest.read_text())) != digest(
            plan
        ):
            raise ValueError("Different batch already staged. Use a fresh directory.")
        for name, source in SOURCES.items():
            dest = root / name
            if not dest.exists():
                shutil.copyfile(source, dest)
            elif _sha(dest) != plan["worker_sha256"][name]:
                raise ValueError(f"Staged file changed: {name}")
        if not manifest.exists():
            if keep_order:
                with tempfile.NamedTemporaryFile(
                    mode="w", dir=root, delete=False
                ) as stream:
                    json.dump(plan, stream, indent=2, allow_nan=False)
                Path(stream.name).replace(manifest)
            else:
                save(manifest, plan)
        return _load(root)


def _unique(pairs: list[tuple]) -> dict:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return data


def _collect(root: Path) -> tuple[dict, dict]:
    """Bind receipts to requests, separating malformed answers from missing calls."""
    plan = _load(root)
    parsed, log = {}, {}
    for label, body in plan["requests"].items():
        path = root / "generate-responses" / f"{label}.json"
        if not path.exists():
            log[label] = {"status": "pending"}
            continue
        item = json.loads(path.read_text())
        if (
            item["request_sha256"] != digest(body)
            or item["manifest_sha256"] != plan["sha256"]
            or item["revision"] != plan["revision"]
        ):
            raise ValueError(f"Wrong receipt for {label}")
        log[label] = row = {"status": item["status"]}
        if item["status"] != "responded":
            continue
        response = item["response"]
        if digest(response) != item["response_sha256"]:
            raise ValueError(f"Modified reply for {label}")
        try:
            row["usage"] = response.get("usage", {})
            (choice,) = response["choices"]
            if response["model"] != body["model"] or choice["finish_reason"] != "stop":
                raise ValueError("Unexpected model or incomplete generation")
            content = choice["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("Expected JSON text")
            data = json.loads(content, object_pairs_hook=_unique)
            digest(data)  # Reject nonfinite constants, including overflowing floats.
            schema = body["response_format"]["json_schema"]["schema"]
            Draft202012Validator(schema).validate(data)
        except (
            AttributeError,
            KeyError,
            TypeError,
            ValueError,
            RecursionError,
            ValidationError,
        ) as exc:
            row.update(status="invalid", reason=type(exc).__name__)
            continue
        row["status"] = "valid"
        parsed[label] = data
    return parsed, log


def responses(root: Path) -> dict[str, dict]:
    """Return only verified, schema-valid objects. Use audit for all statuses."""
    return _collect(root)[0]


def audit(root: Path) -> dict[str, dict]:
    """Return per-label statuses including pending calls and provider errors."""
    return _collect(root)[1]


def remote(root: Path, action: str) -> None:
    """Use one remote intent per immutable plan, including after a lost Slurm reply."""
    plan = _load(root)
    key = digest(plan)[:24]
    dest = f"{GROUP}/af-public-20b-{key}"
    job = f"af-p20-{key[:8]}"
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "aces"]
    if action == "fetch":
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
        print(json.dumps(audit(root), indent=2))
        return
    if action == "status":
        command = (
            f"cd {dest} && cat submission/reply submission/stderr; "
            f'squeue -u "$USER" -n {job} -o "%i %T %R"; '
            f"sacct -X -n -S now-7days --name={job} --format=JobID,State,Elapsed; "
            "tail -n 8 worker-*.out 2>/dev/null || true"
        )
    elif action == "submit":
        subprocess.run([*ssh, f"mkdir -p {dest}"], check=True)
        files = sorted(worker.FILES | {"generate.json"})
        subprocess.run(
            [
                "rsync",
                "--ignore-existing",
                "-e",
                "ssh -o BatchMode=yes",
                *(str(root / f) for f in files),
                f"aces:{dest}/",
            ],
            check=True,
        )
        sums = "\n".join(f"{_sha(root / f)}  {f}" for f in files)
        command = (
            f"cd {dest} && printf '%s\\n' '{sums}' | sha256sum -c - && "
            "if mkdir submission 2>/dev/null; then "
            f"sbatch --parsable --job-name={job} --export=ALL,AF_WAIT_FOR_RANK=0 "
            f"--output={dest}/worker-%j.out run_revision_round_20b.sh {dest} generate "
            ">submission/reply 2>submission/stderr; "
            "rc=$?; cat submission/reply submission/stderr; "
            'if [ "$rc" -ne 0 ]; then exit "$rc"; fi; '
            "if ! grep -Eq '^[0-9]+(;[^ ]+)?$' submission/reply; then "
            "echo 'Unconfirmed Slurm reply. Use status to reconcile.'; exit 75; fi; "
            "else cat submission/reply submission/stderr 2>/dev/null; "
            "echo 'Existing submission intent. Use status to reconcile.'; fi"
        )
    else:
        raise ValueError("Unknown remote action")
    subprocess.run([*ssh, command], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["submit", "status", "fetch", "audit"])
    cli.add_argument("--root", required=True, type=Path)
    args = cli.parse_args()
    if args.action == "audit":
        print(json.dumps(audit(args.root), indent=2))
    else:
        remote(args.root, args.action)
