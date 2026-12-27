"""Open a finished run and check that all its parts belong together.

A seal shows that a file has not changed. It does not show that the file lies in the
right place, that the run had these packets and halves, or that this code can repeat
it. Everything that reads a finished run therefore goes through :class:`Run`.

``MODELS`` lists the fits on all 16 training events with their digests. The list was
committed before any study asked them for a forecast, so that nobody can exchange a fit
afterwards.
"""

from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.benchmarks.expansion import folds, release
from scripts.state_space_baseline import run
from scripts.state_space_baseline.training import Events, Settings

EVERY = "all"  # the subset with all 16 training events
MODELS = folds.REGISTERED.with_name("phase_c_expansion_state_space_models.csv")


class Run:
    """A finished run with the packets and the halves that it was made from."""

    def __init__(self, packets: Path, out: Path, halves: Path = folds.REGISTERED):
        self.packets, self.out = packets, out
        self.halves = run._halves(halves)
        self.settings = self._settings(halves)

    def _settings(self, halves: Path) -> Settings:
        """The settings in the sealed plan, if this code would write the same plan."""

        def plain(value):
            return tuple(map(plain, value)) if isinstance(value, list) else value

        found = read_seal(self.out / "plan.json")
        settings = Settings(**{k: plain(v) for k, v in found["settings"].items()})
        known = run.plan(self.packets, halves, settings)
        for part in sorted(found.keys() | known.keys()):
            if found.get(part) != known.get(part):
                raise ValueError(f"{self.out} is another run: its {part} differs")
        return settings

    def events(self, packet: str) -> tuple[Events, dict[str, str]]:
        """Training events of a packet, and the constraints of its outputs."""
        return run._packet(self.packets, packet)

    def fitted(self, packet: str, subset: str) -> list[str]:
        """Names of the fitting events of a subset, in the delivered order."""
        events, _ = self.events(packet)
        chosen = run._members(events, self.halves[packet], subset)
        return [events.names[i] for i in chosen]

    def finals(self, packet: str, subset: str, arm: str) -> list[dict]:
        """Records of all starts of a final fit, with the chosen latent size."""
        choice = self.out / "choices" / packet / subset / f"{arm}.json"
        latent, records = read_seal(choice)["latent"], []
        for start in range(run.REFITS):
            job = run.Job(packet, subset, arm, latent, None, start)
            found = read_seal(self.out / job.path)
            wanted = {"job": asdict(job), "fitting_events": self.fitted(packet, subset)}
            if any(found[k] != v for k, v in wanted.items()):
                raise ValueError(f"{job.path} holds another fit")
            records.append(found)
        return records

    def issued(self, packet: str, subset: str, arm: str) -> tuple[dict, dict | None]:
        """The forecast file, and the fit behind it: the start with the smallest loss.

        The fit is None if no start converged.
        """
        path = Path("forecasts", arm, subset, f"{packet}.json")
        file = read_seal(self.out / path)
        best = run._best(self.finals(packet, subset, arm))
        if file["fit"] != (best and best["job"]):
            raise ValueError(f"{path} was not made with the chosen fit")
        return file, best


def models(done: Run) -> list[dict]:
    """The fit on all training events of every packet, with the digest of its file."""
    rows = []
    for packet, half in done.halves.items():
        for arm in run.ARMS:
            _, best = done.issued(packet, EVERY, arm)
            row = {"system": half["system"], "packet": packet, "method": arm}
            if best is None:
                rows.append(row | {"fit": "none", "latent": "", "sha256": ""})
                continue
            path = run.Job(**best["job"]).path
            digest = release.file_sha256(done.out / path)
            size = str(best["job"]["latent"])
            rows.append(row | {"fit": path, "latent": size, "sha256": digest})
    return rows


def published(path: Path = MODELS) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def exchanged(done: Run, path: Path = MODELS) -> str:
    """The first fit of a run that differs from the published list, or nothing."""
    listed = {(r["packet"], r["method"]): r for r in published(path)}
    for row in models(done):
        if listed.get((row["packet"], row["method"])) != row:
            return f"{row['method']} for {row['system']} ({row['packet']})"
    return ""
