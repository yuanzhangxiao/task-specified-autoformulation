"""Run verified public 20B batches through one private Jetstream2 session."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import socket
import subprocess
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from http.client import HTTPConnection, HTTPException
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts import prompt_20b_transport as api
from scripts.jetstream import shelving
from scripts.jetstream_construction_probe import IMAGE

SERVE = Path(__file__).with_name("serve_cached.sh")
SSH = [
    "ssh",
    "-T",
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "UpdateHostKeys=no",
    "-o",
    "ForwardAgent=no",
    "-o",
    "ConnectTimeout=8",
    "-o",
    "ServerAliveInterval=10",
    "-o",
    "ServerAliveCountMax=2",
    "-o",
    "ControlPath=none",
    "-o",
    "ExitOnForwardFailure=yes",
]


def inventory(roots: list[Path]) -> dict:
    """Count only unreserved work, binding it to the frozen worker sources."""
    pending = 0
    seen = set()
    batches = {}
    for root in roots:
        plan = api._load(root)
        if plan["worker_sha256"] != {k: api._sha(v) for k, v in api.SOURCES.items()}:
            raise ValueError("Staged worker differs from this checkout")
        audit = api.audit(root)
        for body in plan["requests"].values():
            key = api.digest(body)
            if key in seen:
                raise ValueError("Repeated request")
            seen.add(key)
        key = api.digest(plan)[:24]
        batches[key] = Counter(v["status"] for v in audit.values())
        pending += batches[key]["pending"]
    if not 1 <= len(seen) <= api.worker.MAX_CALLS:
        raise ValueError("Combined request budget exceeded")
    return {"batches": batches, "pending": pending, "total": len(seen)}


def _env() -> dict:
    """Exclude OpenStack credentials from every SSH subprocess."""
    return {k: v for k, v in os.environ.items() if not k.startswith("OS_")}


def check_held(batches: dict, jobs: list[str]) -> None:
    """Require one user-held backup per manifest and no remote reservations."""
    if len(batches) != len(jobs) or not all(re.fullmatch(r"[0-9]+", j) for j in jobs):
        raise ValueError("Supply one held ACES job ID per experiment")
    checks = ["set -eu"]
    for key, job in zip(batches, jobs, strict=True):
        if not re.fullmatch("[a-f0-9]{24}", key):
            raise ValueError("Invalid batch key")
        root = f"{api.GROUP}/af-public-20b-{key}"
        checks.extend(
            [
                f'test "$(squeue -h -u "$USER" -n af-p20-{key[:8]} '
                f'-o "%i|%j|%T|%r")" = "{job}|af-p20-{key[:8]}|PENDING|JobHeldUser"',
                f"test -s {root}/generate.json",
                f"test ! -e {root}/generate-responses",
            ]
        )
    subprocess.run(
        [*SSH, "aces", " && ".join(checks)], check=True, timeout=40, env=_env()
    )


def _gpu_ssh(config: Path | None) -> list[str]:
    return [*SSH, "-F", str(config)] if config else SSH


def pinned_ssh(host: str, config: Path | None = None) -> None:
    """Reject an unknown host before starting the clock on a paid instance."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", host):
        raise ValueError("Use a configured SSH alias")
    output = subprocess.check_output(
        [*_gpu_ssh(config), "-G", host], text=True, env=_env(), timeout=10
    )
    fields = dict(line.split(" ", 1) for line in output.splitlines() if " " in line)
    key = fields.get("hostkeyalias", fields["hostname"])
    known = fields.get("userknownhostsfile", "").split()
    where = ["-f", str(Path(known[0]).expanduser())] if known else []
    if (
        fields["port"] != "22"
        or subprocess.run(
            ["ssh-keygen", "-F", key, *where],
            capture_output=True,
            env=_env(),
            timeout=10,
        ).returncode
    ):
        raise ValueError("Verify the GPU SSH host key before unshelving")


def _direct(endpoint: str, path: str, body: dict | None = None) -> dict:
    """Keep requests on the SSH tunnel even when the shell defines a proxy."""
    match = re.fullmatch(r"http://127\.0\.0\.1:([0-9]{1,5})", endpoint)
    if not match:
        raise ValueError("Expected a loopback server")
    http = HTTPConnection("127.0.0.1", int(match[1]), timeout=240 if body else 10)
    try:
        if body is None:
            http.request("GET", path)
        else:
            http.request(
                "POST",
                path,
                json.dumps(body, allow_nan=False).encode(),
                {"Content-Type": "application/json"},
            )
        response = http.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Unexpected HTTP status {response.status}")
        return json.load(response)
    finally:
        http.close()


def verify(endpoint: str) -> None:
    """Confirm the private endpoint exposes the pinned server configuration."""
    data = _direct(endpoint, "/v1/models")["data"]
    if (
        _direct(endpoint, "/version")["version"] != "0.27.1"
        or [m["id"] for m in data] != [api.worker.transport.MODEL]
        or data[0]["max_model_len"] != 16384
    ):
        raise ValueError("Wrong model, server version or context length")


def loopback_port() -> str:
    """Check local socket permissions before any request to unshelve."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])


@contextmanager
def tunnel(
    machine: shelving.Machine, host: str, config: Path | None = None
) -> Iterator[str]:
    """One SSH channel owns the server. EOF releases just this container."""
    port = loopback_port()
    ssh = _gpu_ssh(config)
    for _ in range(24):
        if subprocess.run([*ssh, host, "true"], env=_env(), timeout=15).returncode == 0:
            break
        time.sleep(3)
    else:
        raise RuntimeError("GPU VM unreachable")
    command = shlex.join(
        [
            "bash",
            "-c",
            SERVE.read_text(),
            "public-20b",
            machine.uuid,
            port,
            IMAGE,
            api.worker.transport.REVISION,
        ]
    )
    proc = subprocess.Popen(
        [*ssh, "-L", f"127.0.0.1:{port}:127.0.0.1:{port}", host, command],
        env=_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        if proc.stdout.readline().strip() != "ready":
            raise RuntimeError("The cached 20B service did not start")
        endpoint = "http://127.0.0.1:" + port
        verify(endpoint)
        yield endpoint
    finally:
        proc.stdin.close()
        proc.stdout.close()
        try:
            proc.wait(timeout=12)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def configuration(root: Path) -> dict:
    """Bind the batch to its serving environment before spending GPU time."""
    plan = api._load(root)
    record = {
        "platform": "jetstream2-h100x1-docker",
        "image": IMAGE,
        "revision": plan["revision"],
        "plan": api.digest(plan),
        "server": api._sha(SERVE),
        "worker": api._sha(Path(__file__)),
    }
    path = root / "jetstream.json"
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError("Changed Jetstream session configuration")
    if not path.exists() and any(
        r["status"] != "pending" for r in api.audit(root).values()
    ):
        raise ValueError("Cannot mix providers in one batch")
    return record


def generate(root: Path, endpoint: str) -> None:
    """Save receipts locally. A broken tunnel must not consume the next request."""
    api.save(root / "jetstream.json", configuration(root))

    def send(url, body):
        try:
            return _direct(url, "/v1/chat/completions", body)
        except (OSError, HTTPException, ValueError) as exc:
            raise RuntimeError("Unconfirmed call remains reserved") from exc

    api.worker.transport.run(root, endpoint, transport=send, read_manifest=api._load)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", action="append", required=True, type=Path)
    cli.add_argument("--execute", action="store_true", help="Spend GPU credits")
    cli.add_argument("--uuid")
    cli.add_argument("--name")
    cli.add_argument("--host")
    cli.add_argument(
        "--ssh-config", type=Path, help="Local SSH settings for the GPU only"
    )
    cli.add_argument("--minutes", type=int)
    cli.add_argument(
        "--operator-shelves",
        action="store_true",
        help="Use an already running dedicated VM. Its operator MUST shelve it.",
    )
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--held-job", action="append")
    mode.add_argument("--never-submitted", action="store_true")
    args = cli.parse_args()
    plan = inventory(args.root)
    print(json.dumps(plan), flush=True)
    if not args.execute or not plan["pending"]:
        return
    if not all([args.uuid, args.name, args.host, args.minutes]) or not (
        args.never_submitted or args.held_job
    ):
        cli.error("Supply a dedicated VM, time limit, and submission history")
    vm = shelving.Machine(args.uuid, args.name)
    pinned_ssh(args.host, args.ssh_config)
    loopback_port()
    with ExitStack() as stack:
        for root in args.root:
            stack.enter_context(_lock(root))
            configuration(root)
        if inventory(args.root) != plan:
            raise ValueError("Batches changed")
        if args.held_job:
            check_held(plan["batches"], args.held_job)
        lease = (
            shelving.manual(args.minutes)
            if args.operator_shelves
            else shelving.session(vm, args.minutes)
        )
        with lease, tunnel(vm, args.host, args.ssh_config) as endpoint:
            if args.held_job:
                check_held(plan["batches"], args.held_job)
            for root in args.root:
                generate(root, endpoint)
    print(json.dumps(inventory(args.root)))


if __name__ == "__main__":
    main()
