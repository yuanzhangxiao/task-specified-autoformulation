"""Time one fixed fit, so that processor minutes of different runs can be compared.

    python -m scripts.state_space_baseline.reference_job

Processor time is no fixed amount of work. On a computer with several kinds of cores the
same fit can cost several times as much at another priority, with the same result to the
last bit. Minutes of two runs can therefore be compared only together with the time of
this job, measured at the same priority and beside the same other work as the run.

The job is one fit on an invented system and holds no benchmark content. ``work`` is a
digest of the fitted parameters: equal digests mean that the same work was done.
"""

from __future__ import annotations

import json
import platform
import time
from hashlib import sha256
from statistics import median

import numpy as np

from scripts.state_space_baseline.development import invented
from scripts.state_space_baseline.training import Settings, fit

SYSTEM, LATENT, START = "store", 1, 0


def measure(repeats: int = 3, settings: Settings | None = None) -> dict:
    """Processor seconds of the job: the median and every repeat."""
    events, seconds, marks = invented(SYSTEM), [], set()
    for _ in range(repeats):
        began = time.process_time()
        found = fit(events, LATENT, START, settings or Settings())
        seconds.append(round(time.process_time() - began, 2))
        marks.add(sha256(found.parameters.tobytes()).hexdigest()[:16])
    if len(marks) != 1:
        raise RuntimeError("the same fit gave different parameters")
    return {
        "processor_seconds": median(seconds),
        "repeats": seconds,
        "work": marks.pop(),
        "sensitivity_passes": found.effort.sensitivity_passes,
        "machine": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


if __name__ == "__main__":
    print(json.dumps(measure()))
