"""Create an additive, target-only measurement condition in a fresh release folder.

The CLI accepts a sealed, clean training split only. Hold out the private plan,
reference values and seed. Give every method the same public files. Conditions
must be evaluated separately, with no access to the clean or sibling versions.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.schemas.public_fitting import PublicSplit
from scripts.formal_evaluation.identity import sha

PROTOCOL = "measured-targets-v1"
LEVELS = (0, 1, 5, 10)


@dataclass(frozen=True)
class Draw:
    """Private identity of one acquisition, independent of method and search seed."""

    system: str
    seed: int
    replicate: int
    percent: int

    def __post_init__(self):
        if not isinstance(self.system, str) or not self.system.strip():
            raise ValueError("Provide a stable system identifier")
        if any(type(k) is not int or k < 0 for k in (self.seed, self.replicate)):
            raise ValueError("Expected nonnegative integer seed and replicate")
        if type(self.percent) is not int or self.percent not in LEVELS:
            raise ValueError("Unsupported measurement level")

    def sd(self, reference_sd: float) -> float:
        """Convert the requested percentage to a fixed scale in channel units."""
        if not math.isfinite(reference_sd) or reference_sd < 0:
            raise ValueError("Invalid reference SD")
        return reference_sd * (self.percent / 100.0)

    def measure(
        self,
        values: np.ndarray,
        *,
        reference_sd: float,
        panel: str,
        event: str,
        channel: str,
    ) -> np.ndarray:
        """Leave the calibrated start exact. Never clip a Gaussian reading."""
        if panel not in ("train", "A", "B") or not event or not channel:
            raise ValueError("Expected training or assessment measurement identities")
        clean = np.asarray(values, dtype=float)
        if clean.ndim != 1 or clean.size < 2 or not np.all(np.isfinite(clean)):
            raise ValueError("Expected one finite measured trajectory")
        measured = clean.copy()
        sigma = self.sd(reference_sd)
        if sigma:
            key = [PROTOCOL, asdict(self), panel, event, channel]
            random = np.random.Generator(np.random.PCG64(int(content_sha256(key), 16)))
            measured[1:] += sigma * random.standard_normal(clean.size - 1)
        if not np.all(np.isfinite(measured)):
            raise ValueError("Nonfinite measured trajectory")
        return measured


def training_condition(clean: PublicSplit, draw: Draw) -> tuple[dict, dict]:
    """Derive channel scales on the full clean training grid before masking."""
    if clean.name != "train":
        raise ValueError("Expected only a clean training split")
    targets = sorted(clean.rows[0].targets)
    if not targets or any(sorted(r.targets) != targets for r in clean.rows):
        raise ValueError("Require the same target inventory in every training run")
    scales = {}
    for name in targets:
        y = np.concatenate(
            [r.targets[name] for r in sorted(clean.rows, key=lambda r: r.trajectory_id)]
        )
        scales[name] = 0.0 if np.ptp(y) == 0 else float(y.std(ddof=0))

    rows = []
    for row in clean.rows:
        measured = row.model_dump(mode="json")
        measured["targets"] = {
            name: draw.measure(
                row.targets[name],
                reference_sd=scales[name],
                panel="train",
                event=row.trajectory_id,
                channel=name,
            ).tolist()
            for name in targets
        }
        rows.append(measured)

    split = PublicSplit(name="train", rows=rows, fingerprint=content_sha256(rows))
    law = {
        "protocol": PROTOCOL,
        "panel": "forecast_training",
        "percent": draw.percent,
        "scale": "population_sd_clean_training_including_starts",
        "target_sd": {name: draw.sd(value) for name, value in scales.items()},
        "constant_targets": [name for name, value in scales.items() if not value],
        "post_start_errors": "independent_centered_gaussian"
        if draw.percent
        else "none",
        "exact": [
            "starts",
            "time",
            "external_inputs",
            "auxiliaries",
            "fixed_covariates",
        ],
        "clipping": False,
    }
    return split.model_dump(mode="json"), law


def generate(training: Path, output: Path, draw: Draw) -> dict:
    """Seal a separate training product. Reusing a path with changed data fails."""
    private, public = output / "private", output / "public"
    if (
        output.resolve() == training.parent.resolve()
        or output.resolve() in training.resolve().parents
    ):
        raise ValueError("Use a new directory separate from the source")
    paths = (
        training,
        output,
        output / ".lock",
        private,
        public,
        private / "plan.json",
        private / "receipt.json",
        public / "train.json",
        public / "observation.json",
    )
    if any(p.is_symlink() for p in paths):
        raise ValueError("Linked source or destination")
    source = sha(training)
    payload = read_seal(training)
    clean = PublicSplit.model_validate(payload)
    if clean.fingerprint != content_sha256(payload["rows"]):
        raise ValueError("Training fingerprint differs from the supplied rows")
    if sha(training) != source:
        raise ValueError("Training changed during read")
    measured, law = training_condition(clean, draw)
    with _lock(output):
        if not (private / "plan.json").exists() and any(
            f.name != ".lock" for f in output.iterdir()
        ):
            raise ValueError("Use a new or previously registered output folder")
        seal(
            private / "plan.json",
            {
                "protocol": PROTOCOL,
                "source": source,
                "draw": asdict(draw),
                "implementation": sha(Path(__file__)),
                "numpy": np.__version__,
            },
        )
        files = {"train.json": measured, "observation.json": law}
        for name, data in files.items():
            seal(public / name, data)
        result = {name: sha(public / name) for name in files}
        seal(private / "receipt.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--system", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--replicate", required=True, type=int)
    parser.add_argument("--percent", required=True, type=int, choices=LEVELS)
    args = parser.parse_args()
    draw = Draw(args.system, args.seed, args.replicate, args.percent)
    print(json.dumps(generate(args.training, args.output, draw), indent=2))


if __name__ == "__main__":
    main()
