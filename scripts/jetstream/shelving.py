"""Bound one foreground session on an existing, dedicated Jetstream2 H100."""

from __future__ import annotations

import json
import signal
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from uuid import UUID

SHELVED = {"SHELVED_OFFLOADED", "SHELVED"}
INTERRUPTS = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGALRM)


class EndSession(BaseException):
    """An interrupt or deadline must also interrupt a provider call."""


def _interrupt(signum, _frame):
    raise EndSession(signal.Signals(signum).name)


@dataclass(frozen=True)
class Machine:
    """Use the configured OpenStack client. Never transmit it to the VM."""

    uuid: str
    name: str

    def __post_init__(self):
        if str(UUID(self.uuid)) != self.uuid or not self.name.strip():
            raise ValueError("Expected an exact server UUID and name")

    def command(self, action: str) -> str:
        """Request one action without publishing authentication or server details."""
        if action not in ("show", "shelve", "unshelve"):
            raise ValueError("Invalid operation")
        args = ["openstack", "server", action, self.uuid]
        if action == "show":
            args.extend(["-f", "json"])
        try:
            return subprocess.run(
                args, capture_output=True, text=True, timeout=25, check=True
            ).stdout
        except (subprocess.SubprocessError, OSError):
            raise RuntimeError(f"OpenStack {action} unconfirmed") from None

    def state(self) -> str:
        item = json.loads(self.command("show"))
        flavor = item["flavor"]
        if isinstance(flavor, dict):
            flavor = flavor.get("original_name", flavor.get("name"))
        if (
            item["id"] != self.uuid
            or item["name"] != self.name
            or str(flavor).split(" ", 1)[0] != "g5.xl"
            or item.get("locked") in (True, "True", "true")
        ):
            raise ValueError("Expected the specified, unlocked, single-H100 VM")
        if item.get("OS-EXT-STS:task_state") not in (None, "", "None"):
            return "TRANSITION"
        return item["status"]


def restore(machine: Machine, note: Callable[[str], None]) -> None:
    """Reconcile even a lost API reply. Never take a power-off as confirmation."""
    deadline = time.monotonic() + 600
    retry = 0
    previous = None
    while time.monotonic() < deadline:
        try:
            current = machine.state()
            if current == "ERROR" and previous != current:
                note("VM in ERROR. Check its allocation in Jetstream2 immediately.")
            if current in SHELVED and previous in SHELVED:
                note("verified " + current)
                return
            previous = current
            if current in {"ACTIVE", "SHUTOFF"} and time.monotonic() >= retry:
                retry = time.monotonic() + 60
                machine.command("shelve")
        except (RuntimeError, ValueError, KeyError):
            previous = None
        time.sleep(5)
    raise RuntimeError(
        "SHELVING UNCONFIRMED. Check the dedicated VM in Jetstream2 immediately."
    )


def validate_limit(minutes: int) -> None:
    """Refuse an unbounded session before requesting the GPU."""
    if type(minutes) is not int or not 1 <= minutes <= 30:
        raise ValueError("Select a work limit of 1 to 30 minutes")
    if signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise RuntimeError("An existing process timer prevents a bounded run")


@contextmanager
def manual(minutes: int) -> Iterator[None]:
    """Bound inference on a VM whose owner explicitly handles cloud operations."""
    validate_limit(minutes)
    handlers = {s: signal.signal(s, _interrupt) for s in INTERRUPTS}
    try:
        print("MANUAL SHELVING. The operator controls this VM.", flush=True)
        signal.setitimer(signal.ITIMER_REAL, minutes * 60)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for s, handler in handlers.items():
            signal.signal(s, handler)
        print("SHELVE THE VM NOW. No cloud operation was requested.", flush=True)


@contextmanager
def session(
    machine: Machine, minutes: int, note: Callable[[str], None] = print
) -> Iterator[None]:
    """Refuse to borrow a running VM. Always attempt to restore the initial state."""
    validate_limit(minutes)
    if machine.state() not in SHELVED:
        raise ValueError("VM must already be shelved")
    handlers = {s: signal.signal(s, _interrupt) for s in INTERRUPTS}
    try:
        note("requesting unshelve")
        signal.setitimer(signal.ITIMER_REAL, minutes * 60)
        machine.command("unshelve")
        while True:
            state = machine.state()
            if state == "ACTIVE":
                break
            if state not in SHELVED | {"BUILD", "TRANSITION"}:
                raise RuntimeError("VM failed to become active")
            time.sleep(5)
        note("active")
        yield
    finally:
        for s in INTERRUPTS:
            signal.signal(s, signal.SIG_IGN)
        signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            restore(machine, note)
        finally:
            for s, handler in handlers.items():
                signal.signal(s, handler)
