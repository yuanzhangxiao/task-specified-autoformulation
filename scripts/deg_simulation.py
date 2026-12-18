"""Reproduce the stochastic transition law of eLife 39950, Supplementary file 1.

The state is a histogram rather than an ordered list of cells. Read the scope and
source caveats in docs/DEGREGORI_REDUCTION.md. No network or model calls here.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit, ndtr

SOURCE_SHA256 = "d684c3432b3106c098d75547065efbd0d8cda2ff2fde1c73270d1f7560f088bd"
ROOT = Path("output/deg-study/d")
WEEKS = 52
HORIZON = 100
FIELDS = (
    "scenario",
    "seed",
    "age",
    "total",
    "ge1",
    "ge2",
    "ge3",
    "ge4",
    "selection",
    "mutation",
    "adult_cycle",
    "capacity",
)


@dataclass(frozen=True)
class Scenario:
    """Selection, mutation, division and capacity settings of one simulated cohort."""

    name: str
    fixed: float | None = None
    center: float = 50.0
    scale: float = 0.01
    bias: float = -0.4
    mutation: float = 0.001
    adult_cycle: float = 40.0
    capacity: int = 10000

    def __post_init__(self) -> None:
        if not (0 <= self.mutation <= 1 and self.capacity >= 100):
            raise ValueError("Invalid mutation or capacity")
        if self.adult_cycle < 3 or not np.all(self.selection(np.array([0, 100])) > -1):
            raise ValueError("Invalid cycle or fitness")

    @property
    def initial(self) -> int:
        """Scale the initial pool to the adult pool as described in Figure 2."""
        return int(0.03 * self.capacity + 0.5)

    def selection(self, age: np.ndarray) -> np.ndarray:
        """Per-driver fitness increment on the daughter's birth week."""
        if self.fixed is not None:
            return np.full_like(age, self.fixed, dtype=float)
        return self.scale * (expit(0.0028 * WEEKS * (age - self.center)) + self.bias)


SHIFT = Scenario("shift50")
FIXED = Scenario("fixed", fixed=0.001)
NEUTRAL = Scenario("neutral", fixed=0.0)
TRAIN = (
    FIXED,
    SHIFT,
    NEUTRAL,
    Scenario("more_hits", mutation=0.002),
    Scenario("larger", capacity=25000),
)
VALIDATION = (Scenario("shift30", center=30), Scenario("fixed_high", fixed=0.0025))
TEST = (
    SHIFT,
    FIXED,
    Scenario("shift70", center=70),
    Scenario("rare", mutation=0.0001),
    Scenario("large", capacity=50000),
    Scenario("slow", adult_cycle=60),
)
PANELS = {"train": TRAIN, "validation": VALIDATION, "test": TEST}


def capacity_curve(model: Scenario, weeks: int) -> np.ndarray:
    """Use the pre-update capacity for weekly retention, including week one."""
    curve = np.empty(weeks, dtype=np.int64)
    current = model.initial
    for i in range(weeks):
        curve[i] = current
        current += int(
            0.007 * current * ((model.capacity - current) / model.capacity) + 0.5
        )
    return curve


def division_probability(clocks: np.ndarray, cycle: float) -> np.ndarray:
    """Redraw normal thresholds every week. The listing also divides clock 1."""
    p = ndtr((clocks - cycle) * (8 / cycle))
    p[0] = 1.0
    return p


def retention(pool: np.ndarray, fitness: np.ndarray, capacity: int) -> np.ndarray:
    """Conditional Bernoulli probabilities. The realized size may exceed capacity."""
    return np.minimum(1.0, capacity * fitness / np.sum(pool * fitness))


def week(
    pool: np.ndarray,
    model: Scenario,
    rng: np.random.Generator,
    capacity: int,
    history: np.ndarray,
) -> np.ndarray:
    """Update driver-by-clock histogram, using fitness at the last division."""
    cycle = 3 + (model.adult_cycle - 3) * abs(int(pool.sum()) - model.initial) / (
        model.capacity - model.initial
    )
    clocks = np.arange(1, pool.shape[1] + 1)
    divisions = rng.binomial(pool, division_probability(clocks, cycle))
    daughters = 2 * divisions.sum(axis=1)
    hits = rng.binomial(daughters, model.mutation)
    candidates = pool - divisions
    if hits[-1]:
        candidates = np.pad(candidates, ((0, 1), (0, 0)))
    candidates[: len(daughters), 0] = daughters - hits
    candidates[1:, 0] += hits[: len(candidates) - 1]

    # Index 0 is for new daughters. Non-dividers retain the fitness at birth.
    effects = history[np.maximum(0, len(history) - clocks)]
    fitness = (1 + effects) ** np.arange(len(candidates))[:, None]
    kept = rng.binomial(candidates, retention(candidates, fitness, capacity))
    active = np.flatnonzero(kept.sum(axis=0))
    if not active.size:
        raise ArithmeticError("Entire stem cell pool lost")
    # Advance clocks, dropping only empty columns. No artificial upper cutoffs.
    advanced = np.zeros((len(kept), active[-1] + 2), dtype=np.int64)
    advanced[:, 1:] = kept[:, : active[-1] + 1]
    return advanced


def simulate(
    model: Scenario,
    seed: int,
    years: int = HORIZON,
    *,
    founder: bool = False,
) -> np.ndarray:
    """Return annual total and nested ≥1,...,≥4 counts, including initialization.

    With founder=True, seed one mutant at birth and turn off new mutations.
    Stop on loss of the founder. Subsequent totals are marked -1, never fitted.
    """
    if years <= 0 or (founder and model.mutation):
        raise ValueError("Positive years required. Founder assay requires zero hits")
    rng = np.random.default_rng(seed)
    pool = np.zeros((1 + int(founder), 3), dtype=np.int64)
    pool[0] = rng.multinomial(model.initial - int(founder), [1 / 3] * 3)
    if founder:
        pool[1, rng.integers(3)] = 1
    weeks = WEEKS * years
    selection = model.selection(np.arange(weeks + 1) / WEEKS)
    counts = np.zeros((years + 1, 5), dtype=np.int64)
    counts[0, :2] = model.initial, int(founder)
    for n, cap in enumerate(capacity_curve(model, weeks), start=1):
        pool = week(pool, model, rng, int(cap), selection[: n + 1])
        if founder and not pool[1].any():
            counts[(n - 1) // WEEKS + 1 :, 0] = -1
            break
        if n % WEEKS == 0:
            nested = np.cumsum(pool.sum(axis=1)[::-1])[::-1][:5]
            counts[n // WEEKS, : len(nested)] = nested
    return counts


def save_json(path: Path, data: dict) -> None:
    """Publish one complete record at a time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False, sort_keys=True, indent=2) + "\n")
    temp.replace(path)


def lock(path: Path, data: dict) -> None:
    """Refuse a different experiment or selection in an existing directory."""
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f"Changed configuration or results at {path}")
    else:
        save_json(path, data)


def panel(
    root: Path,
    split: str,
    settings: tuple[Scenario, ...],
    repeats: int,
    years: int = HORIZON,
    *,
    founder: bool = False,
) -> dict[str, np.ndarray]:
    """Checkpoint by independent replicate and materialize an annual CSV."""
    if repeats < 1 or not settings or len({s.name for s in settings}) != len(settings):
        raise ValueError("Need unique scenarios and positive repeats")
    work = root / "runs" / split
    lock(
        work / "manifest.json",
        {
            "source_docx": SOURCE_SHA256,
            "port": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "settings": [asdict(s) for s in settings],
            "years": years,
            "repeats": repeats,
            "founder": founder,
        },
    )
    arrays = {}
    tmp = root / f"{split}.tmp"
    with tmp.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for model in settings:
            records = []
            effects = model.selection(np.arange(years + 1))
            for i in range(repeats):
                tag = f"39950-{split}-{model.name}-{i}"
                seed = int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)
                record = work / f"{model.name}-{seed}.json"
                if not record.exists():
                    values = simulate(model, seed, years, founder=founder)
                    save_json(record, {"counts": values.tolist()})
                counts = np.array(json.loads(record.read_text())["counts"])
                if counts.shape != (years + 1, 5) or counts.dtype.kind not in "iu":
                    raise ValueError("Invalid checkpoint")
                records.append(counts)
                for age, row in enumerate(counts):
                    writer.writerow(
                        (
                            model.name,
                            seed,
                            age,
                            *row,
                            effects[age],
                            model.mutation,
                            model.adult_cycle,
                            model.capacity,
                        )
                    )
            arrays[model.name] = np.stack(records)
            print(f"{split} {model.name} complete", flush=True)
    tmp.replace(root / f"{split}.csv")
    return arrays
