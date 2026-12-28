"""The external baselines on the expansion packets: inputs, budget cuts, forecasts."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from autoformalism.baselines.models import BaselineConfig
from autoformalism.baselines.runner import run_baseline_development
from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.expansion_baselines import (
    forecast,
    inputs,
    picks,
    plans,
    processor,
    work,
)
from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal import llm_ode_campaign, llm_sr_campaign
from autoformalism.rebuttal import phase_c_baselines as pcb
from autoformalism.rebuttal.llm_ode_campaign import SELECTION_METRIC
from autoformalism.rebuttal.llm_sr_upstream import build_specification
from autoformalism.rebuttal.prefit_replay import sealed_write

REPO = Path(__file__).resolve().parents[1]
FULL = REPO / "configs/expansion_baselines/full"
PACKET = "packet_0123456789abcdef"
SPLIT, ALL = f"{PACKET}_split", f"{PACKET}_all"
SELECTION = ("train_02", "train_05", "train_09", "train_14")
PROMPT = (
    "A. Task specification\n\nA tank is filled.\n\nB. Available data\n\nlevel, inflow."
    "\n\nC. Modeling requirements\n\n1. Propose a model.\n"
)
TIME = np.linspace(0.0, 6.0, 61)


def _event(number: int) -> dict:
    """level' = inflow - 0.8 level, with pulses, steps and two shifted starts."""
    size = 0.4 + 0.1 * (number % 7)
    inflow = np.where((TIME > 1.0) & (1.5 + 0.2 * number > TIME), size, 0.2)
    if number == 16:
        inflow = np.full(TIME.shape, 1.2)
    if number == 1:
        inflow = np.full(TIME.shape, 0.1)
    start = {3: 0.6, 7: 1.4}.get(number, 1.0)
    done = solve_ivp(
        lambda t, y: np.interp(t, TIME, inflow) - 0.8 * y,
        (0.0, 6.0),
        [start],
        t_eval=TIME,
        max_step=0.02,
        rtol=1e-9,
        atol=1e-11,
    )
    return {
        "trajectory_id": f"train_{number:02d}",
        "time": TIME.tolist(),
        "targets": {"level": done.y[0].tolist()},
        "auxiliaries": {},
        "external_inputs": {"inflow": inflow.tolist()},
        "fixed_covariates": {},
    }


@pytest.fixture(scope="module")
def packets(tmp_path_factory):
    """One invented packet and the file that registers it."""
    root = tmp_path_factory.mktemp("packets")
    folder = root / PACKET
    folder.mkdir()
    rows = [_event(n) for n in range(1, 17)]
    split = {"name": "train", "fingerprint": content_sha256(rows), "rows": rows}
    seal(folder / "train.json", split)
    channels = [
        {"name": "level", "role": "targets", "domain": "positive"},
        {"name": "inflow", "role": "external_inputs"},
    ]
    seal(folder / "task.json", {"channels": channels})
    seal(folder / "observation.json", {"percent": 0})
    (folder / "proposer_prompt.txt").write_text(PROMPT)
    files = {
        n: hashlib.sha256((folder / n).read_bytes()).hexdigest()
        for n in inputs.PACKET_FILES
    }
    config = root / "inputs.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": inputs.PROTOCOL,
                "purpose": "an invented packet",
                "benchmark_commit": "0" * 40,
                "selection_rule": "by hand",
                "packets": {
                    PACKET: {"system": "T", "files": files, "selection": SELECTION}
                },
            }
        )
    )
    return root


@pytest.fixture
def release(packets, tmp_path, monkeypatch):
    """The staged inputs of the invented packet, registered for one test."""
    monkeypatch.setattr(inputs, "CONFIG", packets / "inputs.json")
    inputs.cells.cache_clear()
    inputs.stage(packets, tmp_path / "release")
    yield tmp_path / "release"
    inputs.cells.cache_clear()


# ------------------------------------------------------------------------------- inputs
def test_a_packet_becomes_a_split_cell_and_a_whole_one(release, packets):
    split, whole = pcb.load_cell(release, SPLIT), pcb.load_cell(release, ALL)
    ids = {t.trajectory_id for t in split.dataset.train.trajectories}
    held = {t.trajectory_id for t in split.dataset.validation.trajectories}
    assert held == set(SELECTION) and len(ids) == 12 and not ids & held
    assert {t.trajectory_id for t in whole.dataset.train.trajectories} == ids | held
    assert split.prompt == PROMPT and split.identity["protocol"] == inputs.PROTOCOL
    assert split.dataset.tier == "fixed" and split.context.targets == ("level",)
    event = whole.dataset.train.trajectories[0]
    assert event.targets["level"].tolist() == _event(1)["targets"]["level"]
    assert inputs.packet_of(SPLIT) == inputs.packet_of(ALL) == PACKET
    again = inputs.stage(packets, release)  # a repeat verifies and changes nothing
    assert again["receipt"] == split.identity["release_summary_sha256"]


def test_another_file_or_a_selection_outside_the_range_is_refused(
    release, packets, tmp_path
):
    registered = json.loads((packets / "inputs.json").read_text())
    registered["packets"][PACKET]["selection"] = ["train_16", *SELECTION[1:]]
    other = tmp_path / "other.json"
    other.write_text(json.dumps(registered))
    with pytest.raises(ValueError, match=r"outside the fitted range: train_16: inflow"):
        inputs.stage(packets, tmp_path / "x", other)
    registered["packets"][PACKET]["files"]["task.json"] = "0" * 64
    other.write_text(json.dumps(registered))
    with pytest.raises(ValueError, match="not the registered file"):
        inputs.stage(packets, tmp_path / "y", other)
    path = release / "public" / SPLIT / "val.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="changed or unlisted"):
        pcb.load_cell(release, SPLIT)


def test_the_registered_selection_is_four_events_of_nine_packets():
    registered = inputs.load_inputs(REPO / "configs/expansion_baseline_inputs_v1.json")
    assert len(registered.packets) == 9
    assert {p.system for p in registered.packets.values()} == {
        *(f"A{i}" for i in range(1, 9)),
        "chemotaxis",
    }
    # The undisturbed run and the runs with a shifted start are fitted.
    kept = {"train_08", "train_09", "train_11"}
    for packet in registered.packets.values():
        if packet.system not in ("A7", "chemotaxis"):
            assert not kept & set(packet.selection)


def test_a_cell_belongs_to_one_release(release):
    assert pcb.protocol_of(SPLIT) == inputs.PROTOCOL
    with pytest.raises(ValueError, match="not a cell of the release"):
        pcb.check_release_protocol(pcb.PROTOCOL, (SPLIT,))
    with pytest.raises(ValueError, match="not a cell of the release"):
        pcb.verify_release(release, sorted(pcb.BASELINE_CELLS)[:1])


# -------------------------------------------------------------------------------- plans
SOURCES = {
    "sindy": "phase_c_public_baseline_jetstream_cpu_v1",
    "pysr": "phase_c_public_baseline_jetstream_cpu_v1",
    "spec_sindy": "phase_b_nine_case_spec_sindy_hosted_120b_v1",
    "d3": "phase_b_nine_case_d3_hosted_120b_v1",
    "hdtwingen": "phase_b_nine_case_hdtwingen_hosted_120b_v1",
    "llm_ode": "phase_c_llm_ode_hosted_120b_v1",
    "llm_ode_published_prompt": "phase_c_llm_ode_published_prompt_hosted_120b_v1",
    "llm_sr": "phase_c_llm_sr_hosted_120b_v1",
    "llm_sr_expression": "phase_c_llm_sr_expression_hosted_120b_v1",
}
#: What the move to the packets changes; everything else is a setting of the method.
MOVED = {
    "cells",
    "full_design_conditions",
    "inputs_protocol",
    "purpose",
    "release_protocol",
    "release_summary_sha256",
    "repetitions",
    "rollout_seconds",
    "scope_note",
    "status",
}


def _load(path: Path) -> dict:
    """A plan with its defaults written out."""
    from autoformalism.rebuttal import phase_b_nine_case_d3 as d3_family
    from autoformalism.rebuttal import phase_b_nine_case_spec_sindy as spec_sindy
    from autoformalism.rebuttal.phase_c_baseline_plan import load_phase_c_baseline_plan
    from autoformalism.rebuttal.phase_c_vendored_campaign import (
        load_phase_c_vendored_plan,
    )

    method = plans.method_of(json.loads(path.read_text()) | {"methods_": 0})
    load = {
        "spec_sindy": spec_sindy.load_plan,
        **dict.fromkeys(picks.D3_FAMILY, d3_family.load_plan),
        **dict.fromkeys(picks.CLASSICAL, load_phase_c_baseline_plan),
    }.get(method, load_phase_c_vendored_plan)
    return load(path).model_dump(mode="json")


@pytest.mark.parametrize("method", picks.METHODS)
def test_a_full_plan_keeps_every_setting_of_its_frozen_source(method):
    plan = _load(FULL / f"{method}.json")
    source = REPO / f"configs/{SOURCES[method]}.json"
    if method in picks.CLASSICAL:
        from autoformalism.rebuttal.phase_c_baseline_plan import (
            load_phase_c_baseline_plan,
        )

        base = load_phase_c_baseline_plan(source).model_dump(mode="json")
        base["methods"] = [m for m in base["methods"] if m["method"] == method]
        changed = {
            k for k, v in plan["methods"][0].items() if v != base["methods"][0][k]
        }
        extra = {"pysr_iterations"} if method == "pysr" else set()
        assert changed == {"cpus_per_task", "wall_timeout_seconds"} | extra
        plan["methods"] = base["methods"]
    else:
        base = _load(source)
    if method == "spec_sindy":
        assert plan.pop("wall_timeout_seconds") > base.pop("wall_timeout_seconds")
    if method in picks.LLM_ODE:  # one process scores the systems instead of eight
        assert plan["system_selection"].pop("workers") == 1
        for p in (plan, base):
            p["system_selection"].pop("workers", None)
            p["system_selection"].pop("rationale")
    if "budget" in plan:
        assert plan["budget"]["declared"] == plan["budget"]["published_default"]
        for p in (plan, base):
            p["budget"].pop("rationale")
    assert {k for k in plan if plan[k] != base.get(k)} <= MOVED
    view = plans.cells_of(method)
    names = [c["benchmark_id"] for c in plan["cells"]]
    registered = inputs.load_inputs(REPO / "configs/expansion_baseline_inputs_v1.json")
    assert sorted(names) == sorted(f"{p}_{view}" for p in registered.packets)
    assert plan["repetitions"] == ([0] if method == "sindy" else [0, 1, 2])
    assert plan["status"] == "proposed_pending_review"


def test_pysr_runs_its_published_number_of_iterations():
    (method,) = json.loads((FULL / "pysr.json").read_text())["methods"]
    assert method["pysr_iterations"] == 100 and method["maximum_expression_size"] == 30


def test_a_plan_that_is_not_frozen_or_has_another_name_does_not_run(tmp_path, release):
    folder = tmp_path / "plans"
    folder.mkdir()
    (folder / "sindy.json").write_text((FULL / "sindy.json").read_text())
    with pytest.raises(ValueError, match="not frozen"):
        plans.prepare(folder, release, tmp_path / "run")
    (folder / "sindy.json").rename(folder / "pysr.json")
    with pytest.raises(ValueError, match="is a plan for sindy"):
        plans.prepare(folder, release, tmp_path / "run")


def test_the_budget_is_converted_by_the_reference_job(tmp_path):
    path = tmp_path / "budget.json"
    job = {"budget_machine": 20.0, "search_machine": 50.0}
    path.write_text(json.dumps({"minutes": 25, "reference_job_seconds": job}))
    assert plans.limit_seconds(path) == pytest.approx(25 * 60 * 2.5)
    real = plans.limit_seconds(REPO / "configs/expansion_baselines/budget.json")
    assert 60 * 65 < real < 60 * 66


# ------------------------------------------------------------------------- the time log
def test_the_log_counts_this_process_and_its_children(tmp_path):
    log = processor.ProcessorLog(tmp_path / "a" / "processor.jsonl")
    sum(i * i for i in range(2_000_000))
    own = log.mark(sample=0)
    import subprocess

    busy = "sum(i * i for i in range(6_000_000))"
    subprocess.run([sys.executable, "-c", busy], check=True)
    child = log.mark(sample=1)
    assert own > 0.01 and child > 0.1
    with log.path.open("a") as stream:
        stream.write('{"sample": 2, "sec')  # a line that is still being written
    lines = processor.read(log.path)
    assert [line["sample"] for line in lines] == [0, 1]
    assert processor.total(log.path) == pytest.approx(own + child, abs=1e-3)
    assert processor.read(tmp_path / "none") == []


# ------------------------------------------------------------------ picks at the budget
def _task(method, run, release, cell, seed=0) -> picks.Task:
    folder = run / method / "results" / "0"
    folder.mkdir(parents=True, exist_ok=True)
    outputs = ("level",)
    return picks.Task(method, run / method, 0, cell, seed, outputs, release, folder)


def _log(path: Path, lines: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def test_sindy_logs_what_it_tried_and_can_be_read_at_a_budget(release, tmp_path):
    cell = pcb.load_cell(release, SPLIT)
    task = _task("sindy", tmp_path, release, SPLIT)
    result = run_baseline_development(
        BaselineConfig(method="sindy", rollout_seconds=60.0),
        cell.dataset,
        cell.context,
        work_directory=task.directory,
    )
    plain = run_baseline_development(
        BaselineConfig(method="sindy"), cell.dataset, cell.context
    )
    assert result.equations == plain.equations  # the limit and the log change nothing
    tried = [
        json.loads(x)
        for x in (task.directory / "tried.jsonl").read_text().split("\n")[:-1]
    ]
    assert [t["threshold"] for t in tried] == list(
        BaselineConfig(method="sindy").sindy_thresholds
    )
    best = min(t["validation_nmse"] for t in tried if t["validation_nmse"] is not None)
    assert best == result.validation_normalized_mse
    (task.directory / "result.json").write_text(result.model_dump_json())
    status = {"status": "complete", "error": None}
    (task.directory / "run_status.json").write_text(json.dumps(status))
    whole = picks.published(task)
    assert whole.status == "ready" and whole.model["equations"] == result.equations
    assert picks.common(task, 1e9) == whole
    lines = [{"stage": "selection", "seconds": 10.0} for _ in tried]
    _log(task.directory / "processor.jsonl", lines)
    early = picks.common(task, 35.0)
    first = [t for t in tried[:3] if t["validation_nmse"] is not None]
    expected = min(first, key=lambda t: (t["validation_nmse"], -t["threshold"]))
    assert early.cut == {"models_judged": 3} and early.seconds == 30.0
    assert early.model["equations"] == expected["equations"]
    lines = [{"stage": "search", "seconds": 50.0}, *lines]
    _log(task.directory / "processor.jsonl", lines)
    with pytest.raises(picks.NeedsRun):
        picks.common(task, 35.0)


def test_only_the_methods_own_failures_are_booked_as_failures(release, tmp_path):
    task = _task("sindy", tmp_path, release, SPLIT)
    assert picks.published(task).status == "unfinished"
    path = task.directory / "run_status.json"
    said = f"ValueError: {picks.NO_SUPPORT[0]}: threshold 1"
    path.write_text(json.dumps({"status": "failed", "error": said}))
    assert picks.published(task).status == "failed"
    for status in ("failed", "timed_out"):
        path.write_text(json.dumps({"status": status, "error": "MemoryError"}))
        with pytest.raises(picks.NeedsAttention):
            picks.published(task)


def test_a_state_is_read_earlier_until_its_last_step_fits():
    import time

    def finish(state):
        end = time.process_time() + 0.05
        while time.process_time() < end:
            pass
        return {"state": state}

    asked = []

    def choose(limit):
        asked.append(limit)
        steps = int(limit / 0.02)
        return steps, steps * 0.02

    state, found, seconds = picks.settle(0.2, choose, finish)
    assert len(asked) == 2 and asked[0] == 0.2 and 0.1 < asked[1] < 0.15
    assert found == {"state": state} and seconds <= 0.2


GENERATIONS = [0.5, None, 0.2, 0.1]


def test_d3_is_read_after_the_generations_inside_the_budget(release, tmp_path):
    task = _task("d3", tmp_path, release, SPLIT)
    sealed_write(task.root / "plan.json", {"plan": {"keep_top_samples": 16}})
    records = [
        {
            "generation": g,
            "fitness": loss,
            "duplicate_of": None,
            "candidate": _increment_candidate(0.1 * g),
            "parameters": {},
            "reply": {"networks": []},
        }
        for g, loss in enumerate(GENERATIONS)
    ]
    checkpoint = task.directory / "d3_checkpoint.json"
    checkpoint.write_text(json.dumps({"records": records}))
    log = [{"generation": g, "seconds": 10.0} for g in range(4)]
    _log(task.directory / "processor.jsonl", log)
    assert picks.common(task, 1e9).status == "unfinished"  # the search still runs
    early = picks.common(task, 35.0)  # it may go on, but the budget is used up
    assert early.cut == {"generations": 3} and early.seconds == 30.0
    assert early.model["candidate"] == records[2]["candidate"]
    assert early.model["step"] == pytest.approx(0.1)
    assert picks.common(task, 5.0).status == "failed"
    curves = forecast.rollouts(early.model, [_run(1.0, 0.2)])[0]
    assert curves["level"][1] == pytest.approx(1.0 + 0.2)


def _increment_candidate(rate: float) -> dict:
    from autoformalism.rebuttal.final_evaluation_adapters import equation_candidate

    context = picks.ValidationContext(targets=("level",), external_inputs=("inflow",))
    return equation_candidate(
        "d3", {"level": f"{rate} + 0 * inflow"}, context
    ).model_dump(mode="json")


def _vendored(method: str, release: Path, root: Path, cell: str, **changes) -> dict:
    """A small frozen plan of LLM-ODE or LLM-SR on the invented packet."""
    plan = json.loads(
        (REPO / f"configs/expansion_baselines/smoke/{method}.json").read_text()
    )
    receipt = hashlib.sha256((release / "summary.json").read_bytes()).hexdigest()
    prompt = hashlib.sha256(PROMPT.encode()).hexdigest()
    cells = [{"benchmark_id": cell, "tier": "fixed", "public_prompt_sha256": prompt}]
    plan |= {"cells": cells, "release_summary_sha256": receipt, **changes}
    config = root.parent / f"{method}-plan.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps(plan))
    campaign = llm_sr_campaign if method in picks.LLM_SR else llm_ode_campaign
    return campaign.prepare_phase_c(config, release, root)


def test_llm_ode_is_read_at_an_iteration_with_its_own_rule(release, tmp_path):
    task = _task("llm_ode", tmp_path, release, SPLIT)
    _vendored("llm_ode", release, task.root, SPLIT)
    (found,) = picks.tasks(tmp_path, "llm_ode", release)
    assert found == task
    good, poor = "1.0*x_1 - 0.8*x_0", "0.5*x_1 - 0.3*x_0"
    fronts = {1: [(3, 0.5, poor)], 2: [(3, 0.5, poor), (5, 0.1, good)]}
    lines = [
        {"iteration": i, "complexity": c, "mse_val": m, "program": {"equation": e}}
        for i, front in fronts.items()
        for c, m, e in front
    ]
    _log(task.directory / "level.complexity_pf.jsonl", lines)
    log = [
        {"stage": "search", "iteration": i, "output": "level", "seconds": 100.0}
        for i in (1, 2)
    ]
    _log(task.directory / "processor.jsonl", log)
    first = picks.common(task, 190.0)
    assert first.cut == {"iterations": 1} and 100.0 < first.seconds < 190.0
    assert first.model["equations"]["level"].replace(" ", "") == "0.5*inflow-0.3*level"
    outage = {"status": "endpoint_unavailable", "error": "x", "equations": None}
    sealed_write(task.directory / "result.json", outage)
    assert picks.published(task).status == "unfinished"
    (task.directory / "result.json").unlink()
    done = {
        "status": "complete",
        "error": None,
        "equations": {"level": "1.0*inflow - 0.8*level"},
        SELECTION_METRIC: 0.0,
    }
    sealed_write(task.directory / "result.json", done)
    log.append({"stage": "selection", "seconds": 1.0})
    _log(task.directory / "processor.jsonl", log)
    whole = picks.common(task, 300.0)
    assert whole.cut is None and whole.model["equations"] == done["equations"]


PROGRAMS = {
    0: "    return params[0] * level + params[1] * inflow + params[2]\n",
    2: "    return params[0] * level\n",
    3: (
        "    out = np.zeros_like(level)\n"
        "    memory = 0.0\n"
        "    for i in range(len(level)):\n"
        "        memory = 0.5 * memory + 0.5 * inflow[i]\n"
        "        out[i] = params[0] * level[i] + params[1] * memory\n"
        "    return out\n"
    ),
    4: "    return params[0] * level + params[1] * np.where(inflow > 9, 0, inflow)\n",
}


def _samples(task: picks.Task, scores: dict[int, float | None]) -> None:
    """Records as their profiler writes them, one program per sample number."""
    folder = task.directory / "llmsr-level" / "samples"
    folder.mkdir(parents=True, exist_ok=True)
    head = "def equation(level, inflow, params):\n"
    for order, score in scores.items():
        record = {
            "sample_order": order,
            "function": head + PROGRAMS[order],
            "score": score,
        }
        (folder / f"samples_{order}.json").write_text(json.dumps(record))


def test_llm_sr_is_read_at_a_sample_and_refitted_as_it_fits(release, tmp_path):
    task = _task("llm_sr", tmp_path, release, ALL)
    plan = _vendored("llm_sr", release, task.root, ALL)
    assert plan["rows"][0]["channels"] == ["level", "inflow"]
    names = build_specification("", ("level", "inflow"), "level")[1]
    assert list(names) == ["level", "inflow"]
    # Sample 1 does not exist: their counter begins at 2 after the first program.
    _samples(task, {0: -0.5, 2: -0.9, 3: -0.2, 4: -0.1})
    log = [{"seconds": s} for s in (5.0, 30.0, 30.0, 30.0)]
    _log(task.directory / "llmsr-level" / "processor.jsonl", log)
    assert picks.common(task, 1e9).status == "unfinished"

    linear = picks.common(task, 50.0)  # samples 0 and 2, and the first scored higher
    assert (
        linear.cut == {"samples": {"level": 2}} and linear.model["kind"] == "equations"
    )
    memory = picks.common(task, 80.0)  # sample 3 reads the rows so far
    assert memory.cut == {"samples": {"level": 3}}
    assert memory.model["kind"] == "programs"
    assert memory.model["reads_only_the_present"] is False
    (task.directory / "llmsr-level" / work.SEARCH_RECORD).write_text("{}")
    present = picks.common(task, 300.0)  # no equation for the reader, but one in fact
    assert present.cut == {"samples": {"level": 4}} and 95 < present.seconds < 300
    assert present.model["kind"] == "programs"
    assert present.model["reads_only_the_present"] is True

    cell = pcb.load_cell(release, ALL)
    runs = cell.dataset.validation.trajectories
    for model in (linear.model, memory.model, present.model):
        for run, curves in zip(runs, forecast.rollouts(model, runs), strict=True):
            assert curves["level"][0] == run.targets["level"][0]
            assert np.max(np.abs(curves["level"] - run.targets["level"])) < 0.2
    exact = forecast.rollouts(linear.model, runs)[0]["level"]
    assert np.max(np.abs(exact - runs[0].targets["level"])) < 0.02


def test_a_program_that_reads_later_rows_is_a_failure_of_the_method(release, tmp_path):
    record = {"look_ahead": {"reads_later_rows": True}}
    context = pcb.load_cell(release, ALL).context
    found = picks._programs({"level": record}, ["level", "inflow"], context, 0.1, None)
    assert found.status == "failed" and "later rows" in found.failure


# ---------------------------------------------------------------------------- forecasts
def _request(starts=(1.0, 0.5), level=0.7) -> dict:
    batch = []
    for i, start in enumerate(starts):
        schedule = {
            "initial": {"level": start},
            "time": TIME.tolist(),
            "inputs": {"inflow": np.where(TIME > 2, level, 0.2).tolist()},
            "auxiliaries": {},
            "covariates": {},
        }
        batch.append({"slot": f"slot{i}", "schedule": schedule})
    return {"packet": PACKET, "batch": batch}


def _run(start: float, level: float):
    return forecast.trajectory("r", _request((start,), level)["batch"][0]["schedule"])


def _record(equations: dict, status="ready", failure=None) -> dict:
    context = picks.ValidationContext(targets=("level",), external_inputs=("inflow",))
    model = picks._equations(equations, context) if status == "ready" else None
    return {
        "packet": PACKET,
        "entry": "sindy.s0.common",
        "status": status,
        "failure": failure,
        "model": model,
    }


def test_a_forecast_answers_every_slot_from_its_declared_start():
    found = forecast.answer(_record({"level": "inflow - 0.8 * level"}), _request())
    assert found["format"] == "expansion-forecast-1" and found["packet"] == PACKET
    assert found["method"] == "sindy.s0.common" and list(found["events"]) == [
        "slot0",
        "slot1",
    ]
    for start, event in zip((1.0, 0.5), found["events"].values(), strict=True):
        assert event["time"] == TIME.tolist() and event["targets"]["level"][0] == start
    exact = 0.25 + 0.75 * np.exp(-0.8 * TIME[:20])
    got = np.array(found["events"]["slot0"]["targets"]["level"][:20])
    assert np.max(np.abs(got - exact)) < 1e-8
    json.dumps(found, allow_nan=False)


def test_a_model_that_diverges_or_is_missing_fails_its_events_with_a_reason():
    found = forecast.answer(_record({"level": "level * level"}), _request())
    assert all(set(e) == {"failed"} and e["failed"] for e in found["events"].values())
    missing = _record({}, "failed", "no SINDy support")
    for event in forecast.answer(missing, _request())["events"].values():
        assert event["failed"] == "the method found no model: no SINDy support"
    with pytest.raises(ValueError, match="another packet"):
        forecast.answer(_record({"level": "0"}) | {"packet": "packet_x"}, _request())


def test_increments_and_programs_refuse_another_grid():
    context = picks.ValidationContext(targets=("level",), external_inputs=("inflow",))
    payload = {"candidate": _increment_candidate(0.1), "parameters": {}}
    model = picks._increments(payload, context, 0.2)
    with pytest.raises(ValueError, match="not on the grid"):
        forecast.rollouts(model, [_run(1.0, 0.2)])


def test_models_are_frozen_once_and_answer_a_handout(release, tmp_path):
    task = _task("spec_sindy", tmp_path / "run", release, SPLIT)
    done = {"status": "complete", "equations": {"level": "inflow - 0.8 * level"}}
    sealed_write(task.directory / "result.json", done)
    _log(task.directory / "processor.jsonl", [{"stage": "selection", "seconds": 90.0}])
    models = tmp_path / "models"
    rows = forecast.freeze(task, models, 3900.0)
    assert [r["entry"] for r in rows] == [
        "spec_sindy.s0.common",
        "spec_sindy.s0.published",
    ]
    assert {r["status"] for r in rows} == {"ready"} and rows[0][
        "processor_minutes"
    ] == "1.5"
    assert rows == forecast.freeze(task, models, 1.0)  # kept, not read again
    assert forecast.as_csv(rows).splitlines()[0] == ",".join(forecast.LISTED)
    seal(tmp_path / "handout/requests" / f"{PACKET}.json", _request())
    answered = forecast.answer_all(models, tmp_path / "handout", tmp_path / "out")
    assert [(r["requested"], r["failed"]) for r in answered] == [(2, 0), (2, 0)]
    path = tmp_path / "out/spec_sindy.s0.common" / f"{PACKET}.json"
    assert json.loads(path.read_text())["method"] == "spec_sindy.s0.common"
    record = read_seal(models / "spec_sindy.s0.common" / f"{PACKET}.json")
    runs = pcb.load_cell(release, SPLIT).dataset.validation.trajectories
    assert forecast.replay_error(record, runs, {"level": 1.0}) < 1e-4


# ---------------------------------------------------------------------------- the queue
def test_workers_are_written_as_processors_and_kinds():
    staff = work.workers(["0-2:programs,short", "3x2:short"])
    assert [w.processor for w in staff] == [0, 1, 2, 3, 3]
    assert staff[0].kinds == ("programs", "short") and staff[4].kinds == ("short",)
    for wrong in ("0-2", "1:other"):
        with pytest.raises(ValueError):
            work.workers([wrong])


def test_a_job_waits_until_it_is_ready_and_is_repeated_after_an_outage(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(work, "PAUSE", 0.0)
    marker, sealed = tmp_path / "searched", tmp_path / "sealed"
    code = (
        "import pathlib, sys; p = pathlib.Path(sys.argv[1]);"
        "n = p.with_suffix('.n');"
        "n.write_text(n.read_text() + 'x' if n.exists() else 'x');"
        "len(n.read_text()) > 1 and p.write_text('done')"
    )
    search = work.Job(
        "search", "programs", (sys.executable, "-c", code, str(marker)), marker.is_file
    )
    copy = f"import shutil; shutil.copy({str(marker)!r}, {str(sealed)!r})"
    seal_ = work.Job(
        "seal",
        "programs",
        (sys.executable, "-c", copy),
        sealed.is_file,
        (),
        marker.is_file,
    )
    queue = work.Queue([seal_, search])
    first = queue.take(("programs",))
    assert first is search and queue.take(("programs",)) is None
    assert queue.waiting(("programs",))
    said = work.do(first, 0, tmp_path, {})
    queue.finish()
    assert (
        said.startswith("done")
        and "after try 1" in (tmp_path / "search.log").read_text()
    )
    assert queue.take(("programs",)) is seal_
    assert work.do(seal_, 0, tmp_path, {}).startswith("done") and sealed.is_file()
    assert work.do(seal_, 0, tmp_path, {}) == "was done"


def test_a_task_that_an_outage_stopped_is_put_aside(release, tmp_path):
    task = _task("llm_ode", tmp_path, release, SPLIT)
    path = task.directory / "result.json"
    path.write_text(json.dumps({"status": "endpoint_unavailable"}))
    assert not work._result(task) and not path.exists()
    assert (task.directory / "result.outage-1.json").is_file()
    path.write_text(json.dumps({"status": "rollout_failed"}))
    assert work._result(task)


def test_the_curves_of_a_finished_search_are_packed(release, tmp_path):
    task = _task("llm_sr", tmp_path, release, ALL)
    folder = task.directory / "llmsr-level"
    (folder / "Total Sample_Evaluate Time_x").mkdir(parents=True)
    (folder / "Total Sample_Evaluate Time_x" / "events.out.1").write_text("a" * 1000)
    (folder / "events.out.tfevents.1").write_text("b" * 1000)
    (folder / "processor.jsonl").write_text("")
    work.pack(task)
    assert (folder / "events.out.tfevents.1").is_file()  # the search has not ended
    (folder / work.SEARCH_RECORD).write_text("{}")
    work.pack(task)
    kept = {p.name for p in folder.iterdir()}
    assert kept == {"processor.jsonl", work.SEARCH_RECORD, "tensorboard.tar.gz"}


def test_two_workers_never_take_the_same_job():
    done = threading.Event()
    queue = work.Queue([work.Job(str(i), "short", (), done.is_set) for i in range(200)])
    taken: list[str] = []

    def take():
        while job := queue.take(("short",)):
            taken.append(job.name)
            queue.finish()

    threads = [threading.Thread(target=take) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(taken, key=int) == [str(i) for i in range(200)]
