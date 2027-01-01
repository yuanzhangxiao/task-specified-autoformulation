"""Searches of the two baselines with hidden states on the expansion packets.

A search trains every model on the list of its method, one after the other, and judges
each on free forecasts of the four held-out training events. They are solved as in a
study. The model with the smallest error is the result. The fitted events alone train a
model, and the held-out ones also say when its training was best, as they did in the
reactor study.

Every judged model is written down with the processor time so far, so a search can be
read at the common budget. It cannot resume. One that was interrupted is put aside and
starts again.
"""

from __future__ import annotations

import json
import platform
import re
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from autoformalism.baselines.core import target_scales
from autoformalism.baselines.latent_ode import Arrays, arrays, channels
from autoformalism.expansion_baselines import forecast, inputs, processor
from autoformalism.expansion_baselines.hidden import (
    AutoencoderSettings,
    LatentOdeSettings,
    Scale,
    equations,
)
from autoformalism.rebuttal.phase_b_nine_case_d3 import NineCaseCell
from autoformalism.rebuttal.phase_c_baselines import load_cell, verify_release
from autoformalism.rebuttal.phase_c_vendored_campaign import (
    exclusive_attempt,
    runtime_source_hash,
)
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write

PROTOCOL = "expansion-hidden-states-1"
NO_MODEL = "no model completed its forecasts of the held-out events"
#: What the public text of a packet says about the values of an output.
CONSTRAINTS = {"always positive": True, "never negative": True, "either sign": False}


class HiddenPlan(BaseModel):
    """Everything that fixes the searches of one method before the first one."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["expansion-hidden-states-plan-1"]
    status: Literal["proposed_pending_review", "frozen_before_training"]
    purpose: str = Field(min_length=1)
    development_only: Literal[True]
    inputs_protocol: Literal["expansion-baseline-inputs-1"]
    release_summary_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    method: Literal["sindy_autoencoder", "latent_ode"]
    cells: tuple[NineCaseCell, ...] = Field(min_length=1)
    repetitions: tuple[int, ...] = Field(min_length=1)
    settings: AutoencoderSettings | LatentOdeSettings
    test_data_opened: Literal[False]
    private_reference_opened: Literal[False]

    @model_validator(mode="after")
    def known_cells_and_the_settings_of_the_method(self) -> HiddenPlan:
        kind = LatentOdeSettings if self.method == "latent_ode" else AutoencoderSettings
        if not isinstance(self.settings, kind):
            raise ValueError(f"these are not the settings of {self.method}")
        names = [cell.benchmark_id for cell in self.cells]
        if len(names) != len(set(names)) or set(names) - inputs.cells():
            raise ValueError("a plan names different cells of the expansion packets")
        if len(self.repetitions) != len(set(self.repetitions)):
            raise ValueError("repetitions must be unique")
        return self


def prepare(config_path: Path, release: Path, root: Path) -> dict:
    """Freeze the plan of one method against the staged inputs."""
    plan = HiddenPlan.model_validate_json(config_path.read_text(encoding="utf-8"))
    names = [cell.benchmark_id for cell in plan.cells]
    if verify_release(release, names) != plan.release_summary_sha256:
        raise ValueError("the release differs from the plan's")
    rows: list[dict] = []
    for cell in plan.cells:
        loaded = load_cell(release, cell.benchmark_id)
        if loaded.identity["prompt"] != cell.public_prompt_sha256:
            raise ValueError(f"public prompt differs: {cell.benchmark_id}")
        rows += [
            {
                "index": len(rows) + i,
                "benchmark_id": cell.benchmark_id,
                "tier": cell.tier,
                "repetition": repetition,
                "public_identity": loaded.identity,
            }
            for i, repetition in enumerate(plan.repetitions)
        ]
    root.mkdir(parents=True, exist_ok=True)
    return sealed_write(
        root / "plan.json",
        {
            "protocol": PROTOCOL,
            "plan": plan.model_dump(mode="json"),
            "release": str(release.resolve()),
            "runtime_source_sha256": runtime_source_hash(),
            "rows": rows,
            "selection": "lowest_error_of_free_forecasts_of_the_held_out_events",
            "test_data_opened": False,
            "private_reference_opened": False,
        },
    )


def positive_outputs(prompt: str, targets: tuple[str, ...]) -> list[bool]:
    """Which outputs cannot be negative, as the public text says."""
    found = []
    for name in targets:
        (line,) = re.findall(rf"^- {re.escape(name)}\(t\): (.*)$", prompt, re.MULTILINE)
        (said,) = (v for k, v in CONSTRAINTS.items() if k in line)
        found.append(said)
    return found


def units(plan: HiddenPlan, fitted: Arrays, prompt: str, targets: tuple) -> Scale:
    """The units of training of a method on one packet."""
    s, event = plan.settings, float(fitted.time[-1] - fitted.time[0])
    if isinstance(s, AutoencoderSettings):
        unit = event / s.time_units_per_event
        return Scale.of(fitted, unit, [False] * len(targets), largest_deviation=True)
    unit = event * s.horizon_fraction_for_tau
    return Scale.of(fitted, unit, positive_outputs(prompt, targets))


def saved_model(
    plan: HiddenPlan,
    weights: dict,
    choice: dict,
    scale: Scale,
    targets: tuple[str, ...],
    supplied: tuple[str, ...],
) -> dict:
    """A trained model as the forecast code reads it."""
    found = {
        "kind": "hidden_states",
        "method": plan.method,
        "targets": list(targets),
        "inputs": list(supplied),
        "scale": scale.save(),
    }
    if isinstance(plan.settings, AutoencoderSettings):
        found["delays"] = choice["delays"]
        found["inputs_in_window"] = plan.settings.inputs_in_window
    for part, value in weights.items():
        if part == "coefficients":
            found[part] = np.asarray(value).tolist()
        else:
            found[part] = [
                {"weight": np.asarray(w).tolist(), "bias": np.asarray(b).tolist()}
                for w, b in value
            ]
    return found


def run(root: Path, index: int) -> dict:
    """Do one search; a finished one is only read."""
    sealed = sealed_read(root / "plan.json")
    if sealed["protocol"] != PROTOCOL:
        raise ValueError(f"{root / 'plan.json'} is not a plan of this campaign")
    if not 0 <= index < len(sealed["rows"]):
        raise ValueError("task index out of range")
    row, folder = sealed["rows"][index], root / "results" / str(index)
    with exclusive_attempt(root, index):
        if (folder / "result.json").is_file():
            return sealed_read(folder / "result.json")
        if sealed["runtime_source_sha256"] != runtime_source_hash():
            raise ValueError("the code changed since this plan was frozen")
        cell = load_cell(Path(sealed["release"]), row["benchmark_id"])
        if cell.identity != row["public_identity"]:
            raise ValueError("the inputs are not those of the plan")
        plan = HiddenPlan.model_validate(sealed["plan"])
        tried = _search(plan, cell, row["repetition"], folder)
        good = [t for t in tried if t["validation_nmse"] is not None]
        best = min(good, key=lambda t: t["validation_nmse"], default=None)
        found = {"status": "no_model", "error": NO_MODEL}
        if best is not None:
            found = {
                "status": "complete",
                "validation_normalized_mse": best["validation_nmse"],
                "choice": best["choice"],
                "model": best["model"],
            }
            if plan.method == "sindy_autoencoder":
                found["equations"] = equations(best["model"])
        return sealed_write(
            folder / "result.json",
            {
                **row,
                **found,
                "protocol": PROTOCOL,
                "plan_sha256": sealed["artifact_sha256"],
                "tried": [{k: v for k, v in t.items() if k != "model"} for t in tried],
                "runtime": {
                    "machine": platform.machine(),
                    **{name: version(name) for name in ("jax", "numpy", "scipy")},
                },
                "test_data_opened": False,
                "private_reference_opened": False,
            },
        )


def _search(plan: HiddenPlan, cell, seed: int, folder: Path) -> list[dict]:
    """Train and judge every model on the list, and write each one down."""
    log = processor.ProcessorLog(folder / "processor.jsonl")
    from autoformalism.expansion_baselines import hidden_training  # needs JAX

    train = getattr(hidden_training, plan.method.removeprefix("sindy_"))
    names, supplied = channels(cell.context)
    fitted, held = (
        arrays(split, names, supplied)
        for split in (cell.dataset.train, cell.dataset.validation)
    )
    scale = units(plan, fitted, cell.prompt, names)
    sd = target_scales(cell.dataset.train, names)
    tried = []
    for number, choice in enumerate(plan.settings.choices(len(names))):
        best, steps = None, []
        for block in train(fitted, held, scale, choice, seed, plan.settings):
            error = None if block.weights is None else block.error
            steps.append([block.step, error, block.note])
            if error is not None and (best is None or error < best.error):
                best = block
            log.mark(stage="training", model=number, step=block.step)
        line = {"number": number, "choice": choice, "validation_nmse": None}
        if best is None:
            line["error"] = "no finite forecast while it was trained"
        else:
            model = saved_model(plan, best.weights, choice, scale, names, supplied)
            runs = cell.dataset.validation.trajectories
            curves = forecast.rollouts(model, runs, plan.settings.rollout_seconds)
            lost = [c for c in curves if isinstance(c, str)]
            line |= {"step": best.step, "error_while_trained": best.error}
            if lost:
                line["error"] = f"{len(lost)} of {len(curves)} failed: {lost[0]}"
            else:
                line["validation_nmse"] = forecast.mean_error(curves, runs, sd)
                line["model"] = model
        line["history"] = steps
        tried.append(line)
        with (folder / "tried.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(line) + "\n")
        log.mark(stage="selection", model=number)
    return tried
