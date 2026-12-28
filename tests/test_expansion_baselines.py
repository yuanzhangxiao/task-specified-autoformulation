"""The external baselines on the expansion packets: inputs, budget cuts, forecasts."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from dataclasses import replace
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
    samples,
    work,
)
from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal import llm_ode_campaign, llm_sr_campaign, llm_sr_programs
from autoformalism.rebuttal import phase_c_baselines as pcb
from autoformalism.rebuttal.llm_ode_campaign import SELECTION_METRIC
from autoformalism.rebuttal.llm_sr_programs import (
    CloseLook,
    ProgramRefused,
    check_program,
    close_look,
)
from autoformalism.rebuttal.llm_sr_upstream import best_sample, build_specification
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
        assert (plan.pop("design_attempts"), base.pop("design_attempts")) == (5, 1)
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
    assert plan["status"].startswith("frozen_before_")


def test_pysr_runs_its_published_number_of_iterations():
    (method,) = json.loads((FULL / "pysr.json").read_text())["methods"]
    assert method["pysr_iterations"] == 100 and method["maximum_expression_size"] == 30


def test_a_plan_that_is_not_frozen_or_has_another_name_does_not_run(tmp_path, release):
    folder = tmp_path / "plans"
    folder.mkdir()
    plan = json.loads((FULL / "sindy.json").read_text())
    plan["status"] = "proposed_pending_review"
    (folder / "sindy.json").write_text(json.dumps(plan))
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


def test_llm_srs_copies_of_its_programs_are_left_out_and_its_record_stays(capsys):
    from autoformalism.rebuttal.llm_sr_driver import _leave_out_copies

    class Profiler:
        seen, drawn = [], []

        def _write_tensorboard(self):
            self.drawn.append(1)

        def _record_and_verbose(self, order):
            print("the whole program")
            self.seen.append(order)

    _leave_out_copies(Profiler)
    _leave_out_copies(Profiler)  # every search of a process does this
    Profiler()._record_and_verbose(7)
    Profiler()._write_tensorboard()
    assert Profiler.seen == [7] and Profiler.drawn == []
    print("later output is still seen")
    assert capsys.readouterr().out == "later output is still seen\n"


def test_pysr_has_the_limit_in_every_rollout(release, monkeypatch):
    from autoformalism.baselines import runner

    cell, asked = pcb.load_cell(release, SPLIT), []
    front = {"level": ("inflow", "inflow - 0.8 * level")}
    monkeypatch.setattr(runner, "fit_pysr", lambda *a, **k: (front, {}))
    real = runner.evaluate_equations

    def evaluate(*arguments, **options):
        asked.append(options["rollout_seconds"])
        return real(*arguments, **options)

    monkeypatch.setattr(runner, "evaluate_equations", evaluate)
    config = BaselineConfig(method="pysr", rollout_seconds=7.0)
    found = run_baseline_development(config, cell.dataset, cell.context)
    assert asked == [7.0] * 4  # two candidates, then the choice on both sets of runs
    assert found.equations["level"] == "inflow - 0.8 * level"


# ------------------------------------------------------------------ picks at the budget
def _task(method, run, release, cell, seed=0, outputs=("level",)) -> picks.Task:
    folder = run / method / "results" / "0"
    folder.mkdir(parents=True, exist_ok=True)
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


def _outcome(task: picks.Task, **result) -> None:
    """A sealed result as the campaigns write it, in place of an earlier one."""
    path = task.directory / "result.json"
    path.unlink(missing_ok=True)
    sealed_write(path, {"error": None, "equations": None} | result)


@pytest.mark.parametrize("status", ["failed", "timed_out"])
def test_an_error_around_sindy_or_pysr_is_not_their_failure(release, tmp_path, status):
    for method, said in zip(picks.CLASSICAL, picks.NO_SUPPORT, strict=True):
        task = _task(method, tmp_path, release, SPLIT)
        assert picks.published(task).status == "unfinished"
        path = task.directory / "run_status.json"
        error = f"ValueError: {said}: threshold 1"
        path.write_text(json.dumps({"status": "failed", "error": error}))
        assert picks.published(task).status == "failed" and work.has_result(task)
        path.write_text(json.dumps({"status": status, "error": "MemoryError"}))
        with pytest.raises(picks.NeedsAttention):
            picks.published(task)
        # A crash is repeated; a run that reached its time limit would do so again.
        assert work.has_result(task) == (status == "timed_out")


def test_a_design_that_could_not_be_read_is_said_beside_the_model(release, tmp_path):
    task = _task("spec_sindy", tmp_path, release, SPLIT)
    _log(task.directory / "processor.jsonl", [{"stage": "selection", "seconds": 1.0}])
    done = {"status": "complete", "equations": {"level": "inflow - level"}}
    _outcome(task, **done, design_reply_error=None)
    assert picks.published(task).remark == ""
    _outcome(task, **done, design_reply_error="JSONDecodeError: blanks")
    found = picks.published(task)
    assert found.status == "ready" and "plain SINDy" in found.remark
    rows = forecast.freeze(task, tmp_path / "models", 3900.0)
    assert all("plain SINDy" in row["remark"] for row in rows)
    _outcome(task, status="rollout_failed", error="no support", design_reply_error=None)
    assert picks.published(task).status == "failed" and work.has_result(task)
    _outcome(task, status="failed", error="exited with 1", design_reply_error=None)
    with pytest.raises(picks.NeedsAttention):
        picks.published(task)
    assert not work.has_result(task)


def test_d3s_failures_are_its_own_unless_the_service_failed(release, tmp_path):
    task = _task("d3", tmp_path, release, SPLIT)
    own = "D3AdapterError: D3 produced no valid fitted candidates. generation 0: "
    _outcome(task, status="discovery_failed", error=f"{own}NativeD3Error: nan")
    assert picks.published(task).status == "failed"
    for error in (
        f"{own}LLMProviderError: vLLM HTTP 404: Not Found",
        f"{own}LLMResponseError: vLLM returned invalid JSON: x",
        "RuntimeError: out of memory",
    ):
        _outcome(task, status="discovery_failed", error=error)
        with pytest.raises(picks.NeedsAttention):
            picks.published(task)
    _outcome(task, status="native_check_failed")
    with pytest.raises(picks.NeedsAttention):
        picks.published(task)


def test_a_search_of_llm_ode_that_a_fault_stopped_is_repeated(release, tmp_path):
    task = _task("llm_ode", tmp_path, release, SPLIT)
    done = {"status": "complete", "equations": {"level": "inflow - level"}}
    _outcome(task, **done, accounting={"search_error": None})
    assert picks.published(task).status == "ready" and work.has_result(task)
    empty = picks.EMPTY_FRONTIER
    _outcome(task, status="no_candidates", error=empty, accounting={})
    assert picks.published(task).status == "failed" and work.has_result(task)
    for result in (
        {**done, "accounting": {"search_error": "OSError: No space left on device"}},
        {"status": "no_candidates", "error": "JSONDecodeError: x", "accounting": {}},
    ):
        _outcome(task, **result)
        with pytest.raises(picks.NeedsAttention, match="stopped by"):
            picks.published(task)
        assert not work.has_result(task)
        assert not (task.directory / "result.json").exists()
    assert len(list(task.directory.glob("result.fault-*.json"))) == 2


def test_the_latest_state_that_fits_is_found():
    """The last step costs a known time per size; the best answer is found by force."""
    rng = np.random.default_rng(3)
    for case in range(60):
        spent = np.cumsum(rng.uniform(1, 30, 200))
        size = np.maximum(np.linspace(1, 150, 200) + rng.normal(0, 8, 200), 1)
        price = float(rng.choice([0.001, 1.0, 10.0, 25.0]))
        states = [
            picks.State(i, float(s), float(z))
            for i, (s, z) in enumerate(zip(spent, size, strict=True))
        ]
        limit, tries = 2500.0, []

        def finish(i, size=size, price=price, tries=tries):
            tries.append(i)
            return {"state": i}, price * size[i]

        guess = price * float(rng.uniform(0.3, 3))
        done, found, seconds = picks.settle(limit, states, finish, guess)
        whole = spent + price * size
        fits = np.flatnonzero(whole <= limit)
        assert len(tries) <= 8, case
        if len(fits) == 0:
            assert done is None and found.status == "failed"
            continue
        assert found == {"state": done} and seconds == pytest.approx(whole[done])
        assert whole[done] <= limit and fits[-1] - done <= 3, (case, fits[-1], done)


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
    _log(task.directory / "processor.jsonl", [log[0], log[2], log[3]])
    assert picks.common(task, 25.0).cut == {"generations": 3}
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


def test_two_outputs_of_llm_ode_make_one_iteration(release, tmp_path, monkeypatch):
    names = ("level", "other")
    task = _task("llm_ode", tmp_path, release, SPLIT, outputs=names)
    _vendored("llm_ode", release, task.root, SPLIT)
    for name in names:
        lines = [
            {
                "iteration": i,
                "complexity": 1,
                "mse_val": 1,
                "program": {"equation": f"{i}"},
            }
            for i in (1, 2, 3)
        ]
        _log(task.directory / f"{name}.complexity_pf.jsonl", lines)
    log = [
        {"stage": "search", "iteration": i, "output": name, "seconds": 10.0}
        for i in (1, 2, 3)
        for name in names
    ]
    _log(task.directory / "processor.jsonl", log)
    asked = []

    def rank(fronts, development, context, channels, *, seconds):
        asked.append(fronts)
        return [], [picks.llm_ode_driver.SystemScore("scored", {"level": "1"}, 0.5)]

    monkeypatch.setattr(picks.llm_ode_driver, "rank_systems", rank)
    found = picks.common(task, 55.0)  # two whole iterations and one half
    assert found.cut == {"iterations": 2} and asked == [(("2",), ("2",))]
    assert found.seconds == pytest.approx(40.0, abs=0.5)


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


def test_two_outputs_of_llm_sr_share_the_budget(release, tmp_path, monkeypatch):
    names = ("level", "other")
    task = _task("llm_sr", tmp_path, release, ALL, outputs=names)
    for name in names:
        folder = task.directory / f"llmsr-{name}"
        _log(folder / "processor.jsonl", [{"seconds": 10.0}] * 9)
    assert picks.common(task, 200.0).status == "unfinished"  # 90 s each, below 100 s
    asked = []

    def best(task, last):
        asked.append(dict(last))
        return {"kind": "x"}, 25.0

    monkeypatch.setattr(picks, "_best_programs", best)
    found = picks.common(task, 100.0)  # 50 s each without the last step's 25 s
    assert asked[0] == {"level": 5, "other": 5}
    assert found.cut == {"samples": {"level": 3, "other": 3}} and found.seconds == 85.0


def _table() -> samples.Table:
    """The runs of the invented packet, as LLM-SR gets them."""
    events = [_event(n) for n in range(1, 17)]
    level = [np.array(e["targets"]["level"]) for e in events]
    inflow = [np.array(e["external_inputs"]["inflow"]) for e in events]
    return samples.Table(
        channels=("level", "inflow"),
        targets=("level",),
        description="A tank is filled.",
        values=np.column_stack([np.concatenate(level), np.concatenate(inflow)]),
        labels=np.concatenate([np.gradient(y, TIME) for y in level])[:, None],
        rows=(len(TIME),) * 16,
    )


HEAD = "def equation(level, inflow, params):\n"
AHEAD = {
    "a central difference": "    return params[0] * np.gradient(level) + inflow\n",
    "the next input, which is constant nearly everywhere": (
        "    after = np.append(inflow[1:], inflow[-1])\n"
        "    return params[0] * level + params[1] * after\n"
    ),
    "a guard for short runs hides nothing": (
        "    if len(level) < 3:\n        return params[0] * level\n"
        "    return params[0] * np.gradient(level, edge_order=2)\n"
    ),
    "a mean of everything": "    return params[0] * (level - level.mean())\n",
    "smoothing with a window around the row": (
        "    window = np.ones(5) / 5\n"
        "    smooth = np.convolve(np.pad(level, 2, mode='edge'), window, 'valid')\n"
        "    return params[0] * smooth\n"
    ),
}
STOPS = {
    "a row that a single run does not have": "    return level + inflow[700]\n",
    "nothing without the whole table": (
        "    if len(level) < 900:\n        raise ValueError('too short')\n"
        "    return params[0] * level\n"
    ),
}
FINE = {
    "the present row": "    return params[0] * level + params[1] * inflow\n",
    "a memory": (
        "    out, memory = np.zeros_like(level), 0.0\n"
        "    for i in range(len(level)):\n"
        "        memory += params[2] * (inflow[i] - memory) / 10\n"
        "        out[i] = params[0] * level[i] + params[1] * memory\n"
        "    return out\n"
    ),
    "the row before": (
        "    old = np.concatenate([level[:1], level[:-1]])\n"
        "    return params[0] * level + params[1] * old\n"
    ),
    "differences and sums of the past": (
        "    change = np.diff(inflow, prepend=inflow[0])\n"
        "    return params[0] * change + params[1] * np.cumsum(inflow) / 1000\n"
    ),
    "a delay that stops on few rows": (
        "    old = np.concatenate([np.zeros(5), level[:-5]])\n"
        "    return params[0] * level + params[1] * old\n"
    ),
    "a second row that is always there": (
        "    return params[0] * level + 0 * level[1]\n"
    ),
    "values without end before the fit": (
        "    return params[0] * level + np.exp(9999 * params[1] * level)\n"
    ),
    "a causal filter": (
        "    kernel = np.exp(-np.arange(20) / 5)\n"
        "    return params[0] * np.convolve(inflow, kernel)[: len(inflow)]\n"
    ),
}


def _first_look(table: samples.Table, *programs, seconds=30.0) -> list[str | None]:
    found, spent = samples.screen_programs(
        programs, table.values, table.rows, table.look_at(), seconds=seconds
    )
    assert spent >= 0
    return found


def _close_look(table: samples.Table, program, parameters=(1.0,) * 10) -> str | None:
    rows = table.look_at(closely=True)
    found = close_look(program, table.values, table.rows, rows, parameters=parameters)
    assert found.parameters == tuple(parameters) and found.look_seconds > 0
    return found.obstacle


@pytest.mark.parametrize("name", [*AHEAD, *STOPS, *FINE])
def test_both_looks_know_what_can_be_computed_in_a_forecast(name):
    """The quick look before the fit, and the look at every row with coefficients."""
    table, body = _table(), {**AHEAD, **STOPS, **FINE}[name]
    program = check_program(HEAD + body, ("level", "inflow"))
    parameters = (0.2, -0.3, *(0.4 + 0.1 * i for i in range(8)))
    (first,) = _first_look(table, program)
    full = _close_look(table, program, parameters)
    if name in FINE:
        assert first is None and full is None
    elif name in STOPS:
        assert "does not run on a single run" in first and "does not run" in full
    else:
        assert "reads later rows" in first and "reads later rows" in full


def test_the_close_look_finds_what_the_first_look_cannot():
    """A look ahead at one row only, and a run that starts at an infinite value."""
    table = _table()
    once = (
        "    after = np.append(level[1:], level[-1])\n"
        "    return params[0] * np.where(np.arange(len(level)) == 40, after, level)\n"
    )
    infinite = "    return params[0] * level / (level[0] - 0.6)\n"
    for body, reason in ((once, "reads later rows"), (infinite, "not finite")):
        program = check_program(HEAD + body, ("level", "inflow"))
        assert _first_look(table, program) == [None]
        assert reason in _close_look(table, program)


def test_a_look_ahead_that_a_coefficient_switches_is_left_to_the_fit():
    table = _table()
    switch = SWITCH.format(limit=1)
    vanishes = "    return level + (params[0] - params[1]) * np.roll(level, -1)\n"
    grows = "    return np.gradient(level) + 0 * np.exp(300 * params[3] * level)\n"
    for body, first in ((switch, None), (vanishes, None), (grows, "later rows")):
        program = check_program(HEAD + body, ("level", "inflow"))
        (said,) = _first_look(table, program)
        assert said is None if first is None else first in said
    program = check_program(HEAD + switch, ("level", "inflow"))
    assert _close_look(table, program, (1.0, 1.0, 2.0, *(1.0,) * 7)) is None
    ahead = _close_look(table, program, (1.0, 1.0, 0.5, *(1.0,) * 7))
    assert "later rows" in ahead


def test_the_looks_try_the_rows_before_an_input_changes():
    table = _table()
    first, close = table.look_at(), table.look_at(closely=True)
    inflow = table.values[:, 1].reshape(16, -1)
    assert table.padding == 61 and len(first) == len(close) == 16
    for run, some, many in zip(inflow, first, close, strict=True):
        assert {0, 1, 2, 30} <= set(some) <= set(many) | {30}
        assert {0, 1, 2, 3, 4, 10, 20, 60} <= set(many) and max(many) == 60
        steps = np.flatnonzero(np.abs(np.diff(run)) > 1e-9)
        assert set(steps[:1]) <= set(some) and set(steps) <= set(many)


def test_a_delay_starts_its_forecast_with_the_rows_that_there_are():
    """Without the copies of the present row it stops at once."""
    body = FINE["a delay that stops on few rows"]
    parameters = (-0.5, -0.2, *(1.0,) * 8)
    model = _program(body, present=False, parameters=parameters)
    run = _run(1.0, 0.2)
    level = forecast.rollouts(model, [run])[0]["level"]
    slope = np.diff(level[:4]) / 0.1  # nothing has arrived from five rows ago
    assert np.allclose(slope, -0.5 * (level[:3] + level[1:4]) / 2, rtol=2e-2)
    assert "row 0: ValueError" in forecast.rollouts(model | {"padding": 0}, [run])[0]


def test_a_name_that_only_we_do_not_offer_is_not_the_programs_fault():
    """LLM-SR's own evaluator offers ``type`` to a program, and our process does not."""
    table = _table()
    body = "    kind = type(level)\n    return params[0] * np.gradient(level)\n"
    program = check_program(HEAD + body, ("level", "inflow"))
    assert _first_look(table, program) == [None]
    with pytest.raises(ProgramRefused, match="NameError"):
        _close_look(table, program)
    with pytest.raises(ValueError, match="either a label"):
        close_look(program, table.values, table.rows, table.look_at())


def test_a_slow_or_a_huge_program_leaves_the_others_their_first_look():
    table = _table()
    huge = "    return level + np.zeros(10**17)[: len(level)]\n"  # refused at once
    slow = "    while True:\n        pass\n"
    bodies = [AHEAD["a mean of everything"], slow, huge, FINE["a memory"]]
    bodies.append(AHEAD["a central difference"])
    programs = [check_program(HEAD + b, ("level", "inflow")) for b in bodies]
    later = "it reads later rows"  # the fit and the close look tell about the others
    found = _first_look(table, *programs, seconds=1.0)
    assert found == [later, None, None, None, later]


def test_programs_are_looked_at_alone_if_one_ends_their_process(monkeypatch):
    table, asked = _table(), []
    real = llm_sr_programs.run_worker

    def worker(request, *, seconds):
        asked.append(len(request["sources"]))
        if len(request["sources"]) > 1:
            raise ProgramRefused("the program's process ended without a reply")
        return real(request, seconds=seconds)

    monkeypatch.setattr(llm_sr_programs, "run_worker", worker)
    bodies = [AHEAD["a mean of everything"], FINE["a memory"], FINE["the row before"]]
    programs = [check_program(HEAD + b, ("level", "inflow")) for b in bodies]
    assert _first_look(table, *programs) == ["it reads later rows", None, None]
    assert asked == [3, 1, 1, 1]


def _search(folder: Path, programs: list[tuple[float | None, str]]) -> samples.Search:
    """A finished search with these scores and programs, numbered from 0."""
    (folder / "samples").mkdir(parents=True)
    for number, (score, body) in enumerate(programs):
        record = {"sample_order": number, "score": score, "function": HEAD + body}
        path = folder / "samples" / f"samples_{number}.json"
        path.write_text(json.dumps(record))
    return samples.Search(folder, "level", _table())


def test_llm_sr_keeps_its_best_program_that_can_be_computed_in_a_forecast(tmp_path):
    bodies = [
        (-0.9, FINE["the present row"]),
        (-0.1, AHEAD["a central difference"]),
        (None, FINE["a memory"]),
        (-0.3, FINE["a memory"]),
        (-0.2, STOPS["a row that a single run does not have"]),
        (-0.05, AHEAD["the next input, which is constant nearly everywhere"]),
        (-0.3, FINE["the row before"]),
    ]
    search = _search(tmp_path / "s", bodies)
    assert [s["sample_order"] for s in search.ranked()] == [5, 1, 4, 3, 6, 0]
    assert search.ranked()[0]["sample_order"] == best_sample(tmp_path / "s")[
        "sample_order"
    ]
    kept = search.best()
    assert (kept.sample, kept.ahead, kept.stops) == (3, 2, 1)
    assert (kept.score, kept.best_score) == (-0.3, -0.05)
    assert kept.equation is None and kept.record["name"] == "equation"
    assert 0.1 < kept.seconds < 60
    assert search.best() == kept  # looked at once, and charged again in full
    early = search.best(last=2)
    assert (early.sample, early.passed_over, early.best_score) == (0, 1, -0.1)
    assert early.equation is not None and early.seconds > 0
    assert _search(tmp_path / "none", [(None, FINE["a memory"])]).best() is None


SWITCH = (  # found in a real search: a short delay takes a central difference
    "    if 0 < params[2] < {limit}:\n"
    "        return params[0] * level - params[2] * np.gradient(level)\n"
    "    return params[0] * level + params[1] * inflow\n"
)


@pytest.mark.parametrize("jobs", [1, 4])
def test_the_fit_of_a_program_that_is_passed_over_does_not_count_twice(
    tmp_path, monkeypatch, jobs
):
    """The charge is the same whether the programs are fitted one by one or at once."""
    monkeypatch.setattr(samples, "JOBS", jobs)
    bodies = [(-0.5, FINE["a memory"]), (-0.6, FINE["the row before"])]
    bodies += [(-0.1 * i, SWITCH.format(limit=3)) for i in (1, 2)]
    search, asked = _search(tmp_path / "s", bodies), []

    def screen(programs, *_):
        return [None] * len(programs), 1.0 * len(programs)

    def close(program, values, rows, look_at, *, label):
        fitted = close_look(program, values, rows, look_at, label=label)
        asked.append(program.source)
        assert len(look_at[0]) > 5 and label.shape == (len(values),)
        return CloseLook(fitted.parameters, fitted.obstacle, 1000.0, 10.0)

    monkeypatch.setattr(samples, "screen_programs", screen)
    monkeypatch.setattr(samples, "close_look", close)
    kept = search.best()
    assert (kept.sample, kept.ahead, kept.stops) == (0, 2, 0)
    assert kept.seconds == 3 * 1.0 + 3 * 10.0 + 1000.0
    assert len(asked) == (3 if jobs == 1 else 4)  # the last one ahead of time


def test_the_kept_program_has_the_coefficients_that_were_looked_at(
    tmp_path, monkeypatch
):
    search = _search(tmp_path / "s", [(-0.5, FINE["a memory"])])
    kept = search.best()
    assert tuple(kept.record["parameters"]) == search._close[0].parameters

    def other(*arguments, **named):
        return replace(close_look(*arguments, **named), parameters=(1.0,) * 10)

    monkeypatch.setattr(samples, "close_look", other)
    with pytest.raises(samples.RefusedHere, match="two fits of it differ"):
        _search(tmp_path / "t", [(-0.5, FINE["a memory"])]).best()


def test_the_audit_finds_a_usable_program_that_the_first_look_rejected(
    tmp_path, monkeypatch
):
    bodies = [
        (-0.9, FINE["the present row"]),
        (-0.1, AHEAD["a central difference"]),
        (-0.2, FINE["a memory"]),
        (-0.3, AHEAD["a mean of everything"]),
    ]
    found = _search(tmp_path / "s", bodies).audit(50)
    assert found == {
        "kept": 2,
        "rejected_without_a_fit": 1,
        "fitted_now": 1,
        "usable_after_all": [],
        "do_not_run_here": [],
    }
    # A first look that rejects everything but the first program is found out.
    monkeypatch.setattr(
        samples,
        "screen_programs",
        lambda programs, *_: (
            [
                None if FINE["the present row"] in p.source else "it reads later rows"
                for p in programs
            ],
            0.1,
        ),
    )
    found = _search(tmp_path / "t", bodies).audit(50)
    assert found["kept"] == 0 and found["rejected_without_a_fit"] == 3
    assert found["usable_after_all"] == [2]
    assert _search(tmp_path / "u", bodies).audit(2)["fitted_now"] == 2


def test_a_better_program_that_our_list_refuses_is_read_by_a_person(
    tmp_path, monkeypatch
):
    class_ = "    class Filter:\n        pass\n" + AHEAD["a central difference"]
    bodies = [(-0.9, FINE["the present row"]), (-0.1, class_), (-1.0, class_ + "\n")]
    search = _search(tmp_path / "s", bodies)
    said = r"1 programs that are better than sample 0 do not run here.*ClassDef"
    with pytest.raises(samples.RefusedHere, match=said) as no:
        search.best()
    known = {"programs": {samples.digest(search.ranked()[0]): {"obstacle": "later"}}}
    assert next(iter(known["programs"])) in str(no.value)
    (tmp_path / "read.json").write_text(json.dumps(known))
    monkeypatch.setattr(samples, "READ_BY_HAND", tmp_path / "read.json")
    kept = _search(tmp_path / "again", bodies).best()
    assert (kept.sample, kept.passed_over) == (0, 1)  # the worst one needs no reader


def test_a_program_that_fails_in_our_process_matters_only_if_it_is_better(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(samples, "JOBS", 3)
    ours = "    kind = type(level)\n    return params[0] * level\n"
    fine, memory = FINE["the present row"], FINE["a memory"]
    kept = _search(tmp_path / "s", [(-0.1, memory), (-0.2, ours), (-0.3, fine)]).best()
    assert (kept.sample, kept.passed_over) == (0, 0)  # the others were fitted with it
    search = _search(tmp_path / "t", [(-0.3, memory), (-0.1, ours), (-0.2, ours + " ")])
    with pytest.raises(samples.RefusedHere, match=r"2 programs .*type.*type"):
        search.best()
    known = {samples.digest(s): {"obstacle": "read"} for s in search.ranked()[:2]}
    (tmp_path / "read.json").write_text(json.dumps({"programs": known}))
    monkeypatch.setattr(samples, "READ_BY_HAND", tmp_path / "read.json")
    kept = _search(tmp_path / "u", [(-0.3, memory), (-0.1, ours)]).best()
    assert (kept.sample, kept.passed_over) == (0, 1)


def test_the_programs_read_by_hand_are_listed_with_a_reason():
    known = json.loads(samples.READ_BY_HAND.read_text())["programs"]
    assert all(len(k) == 64 and v["obstacle"].strip() for k, v in known.items())
    assert samples.read_by_hand().keys() == known.keys()


def test_a_model_of_llm_sr_says_what_was_passed_over(release, tmp_path):
    task = _task("llm_sr", tmp_path, release, ALL)
    _vendored("llm_sr", release, task.root, ALL)
    folder = task.directory / "llmsr-level"
    bodies = {
        0: (-0.5, FINE["the present row"]),
        2: (-0.4, FINE["a memory"]),
        3: (-0.1, AHEAD["a central difference"]),
    }
    (folder / "samples").mkdir(parents=True)
    for number, (score, body) in bodies.items():
        record = {"sample_order": number, "score": score, "function": HEAD + body}
        (folder / f"samples/samples_{number}.json").write_text(json.dumps(record))
    _log(folder / "processor.jsonl", [{"seconds": s} for s in (5.0, 30.0, 40.0)])
    (folder / work.SEARCH_RECORD).write_text("{}")
    assert picks.published(task).status == "unfinished"  # not sealed yet
    chosen = {"level": {"sample_order": 3}}
    _outcome(task, status="rollout_failed", error="row 0", selected_samples=chosen)
    whole = picks.published(task)
    assert whole.status == "ready" and whole.model["samples"] == {"level": 2}
    assert "passed over 1 better programs that cannot be computed" in whole.remark
    assert "1 read later rows, 0 do not run on a single run" in whole.remark
    assert "best score -0.1, kept -0.4" in whole.remark
    assert whole.cut is None and 75.0 < whole.seconds < 200.0
    same = picks.common(task, 1e4)
    assert same.model == whole.model and same.cut is None
    assert same.seconds == pytest.approx(whole.seconds, abs=0.5)
    early = picks.common(task, 70.0)  # before the program that looks ahead was found
    assert early.model["samples"] == {"level": 2} and early.remark == ""
    assert early.cut == {"samples": {"level": 2}} and 35.0 < early.seconds < 70.0
    forecast.freeze(task, tmp_path / "models", 1e4)
    status = forecast.compare(task, tmp_path / "models")["status"]
    assert status == "another program than in the campaign"


def test_llm_srs_failure_is_a_search_without_a_scored_sample(release, tmp_path):
    task = _task("llm_sr", tmp_path, release, ALL)
    _vendored("llm_sr", release, task.root, ALL)
    (task.directory / "llmsr-level" / "samples").mkdir(parents=True)
    _outcome(task, status="no_candidates", error="no sample scored for target level")
    found = picks.published(task)
    assert found.status == "failed" and "no sample scored" in found.failure
    outage = _task("llm_sr", tmp_path / "other", release, ALL)
    _outcome(outage, status="endpoint_unavailable", error="x")
    assert picks.published(outage).status == "unfinished"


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


def _program(body: str, present: bool, step=0.1, parameters=(1.0,) * 10) -> dict:
    """A frozen program of LLM-SR for the invented packet."""
    context = picks.ValidationContext(targets=("level",), external_inputs=("inflow",))
    source = f"def equation(level, inflow, params):\n{body}"
    program = {"function": source, "variables": ["level", "inflow"]}
    return {
        "kind": "programs",
        "programs": {"level": program | {"parameters": list(parameters)}},
        "channels": ["level", "inflow"],
        "step": step,
        "padding": 61,
        "reads_only_the_present": present,
        "context": context.model_dump(mode="json"),
    }


def test_increments_and_programs_refuse_another_grid():
    context = picks.ValidationContext(targets=("level",), external_inputs=("inflow",))
    payload = {"candidate": _increment_candidate(0.1), "parameters": {}}
    program = "    return 0 * level\n"
    for model in (
        picks._increments(payload, context, 0.2),
        _program(program, present=False, step=0.2),
    ):
        with pytest.raises(ValueError, match="not on the grid"):
            forecast.rollouts(model, [_run(1.0, 0.2)])
    # A program of the present row is an equation and does not care.
    solved = forecast.rollouts(_program(program, True, step=0.2), [_run(1.0, 0.2)])
    assert np.all(solved[0]["level"] == 1.0)


def test_a_program_that_refuses_some_starts_fails_only_those_runs():
    guard = (
        "    if np.any(level <= 0):\n"
        "        raise ValueError('level must be positive')\n"
        "    return inflow - 0.8 * level\n"
    )
    model = _program(guard, present=True)
    good, bad = forecast.rollouts(model, [_run(1.0, 0.2), _run(-1.0, 0.2)])
    assert isinstance(good, dict) and good["level"][0] == 1.0
    assert "must be positive" in bad


def test_a_steep_switch_does_not_overflow():
    switch = "inflow - 0.8 * level / (1 + exp(5000 * (level - 0.9)))"
    found = forecast.rollouts(_record({"level": switch})["model"], [_run(1.0, 0.2)])
    assert isinstance(found[0], dict) and found[0]["level"][-1] > 1.0
    program = f"    return {switch.replace('exp', 'np.exp')}\n"
    same = forecast.rollouts(_program(program, present=True), [_run(1.0, 0.2)])
    assert np.max(np.abs(same[0]["level"] - found[0]["level"])) < 1e-6
    endless = forecast.rollouts(
        _record({"level": "exp(5000 * level)"})["model"], [_run(1.0, 0.2)]
    )
    assert isinstance(endless[0], str)


def test_a_forecast_reads_no_output_after_the_start():
    run = _run(1.0, 0.2)
    assert run.targets["level"][0] == 1.0 and np.isnan(run.targets["level"][1:]).all()


def test_models_are_frozen_once_and_answer_a_handout(release, tmp_path):
    task = _task("spec_sindy", tmp_path / "run", release, SPLIT)
    done = {"status": "complete", "equations": {"level": "inflow - 0.8 * level"}}
    _outcome(task, **done, design_reply_error=None)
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
    error = forecast.replay_error(record, runs, {"level": 1.0})
    assert error < 1e-4


@pytest.mark.parametrize(
    ("equation", "wrote", "status"),
    [
        ("inflow - 0.8 * level", "right", "same"),
        ("inflow - 0.8 * level", 0.5, "DIFFERENT"),
        ("inflow - 0.8 * level", None, "DIFFERENT"),
        ("100 * level * level", None, "same"),
        ("100 * level * level", 0.5, "DIFFERENT"),
    ],
)
def test_a_final_model_is_compared_with_its_campaign(
    release, tmp_path, equation, wrote, status
):
    task = _task("spec_sindy", tmp_path / "run", release, SPLIT)
    data = pcb.load_cell(release, SPLIT).dataset
    scales = forecast.target_scales(data.train, ("level",))
    if wrote == "right":
        record = _record({"level": equation})
        wrote = forecast.replay_error(record, data.validation.trajectories, scales)
    done = {"status": "complete", "equations": {"level": equation}}
    _outcome(task, **done, design_reply_error=None, validation_normalized_mse=wrote)
    _log(task.directory / "processor.jsonl", [{"stage": "selection", "seconds": 1.0}])
    assert forecast.compare(task, tmp_path / "models")["status"] == "unfinished"
    forecast.freeze(task, tmp_path / "models", 3900.0)
    assert forecast.compare(task, tmp_path / "models")["status"] == status


# ---------------------------------------------------------------------------- the queue
def test_workers_are_written_as_processors_and_kinds():
    staff = work.workers(["0-2:programs,short", "3x2:short"])
    assert [w.processor for w in staff] == [0, 1, 2, 3, 3]
    assert staff[0].kinds == ("programs", "short") and staff[4].kinds == ("short",)
    for wrong in ("0-2", "1:other"):
        with pytest.raises(ValueError):
            work.workers([wrong])


def _script(code: str, *arguments) -> tuple[str, ...]:
    return (sys.executable, "-c", f"import pathlib, sys; {code}", *map(str, arguments))


def _makes(path: Path) -> tuple[str, ...]:
    return _script("pathlib.Path(sys.argv[1]).write_text('x')", path)


def test_a_job_without_a_result_is_tried_again_and_its_successor_waits(tmp_path):
    marker, sealed = tmp_path / "searched", tmp_path / "sealed"
    count = tmp_path / "count"
    third = _script(
        "n = pathlib.Path(sys.argv[2]);"
        "n.write_text((n.read_text() if n.exists() else '') + 'x');"
        "len(n.read_text()) > 2 and pathlib.Path(sys.argv[1]).write_text('x')",
        marker,
        count,
    )
    model = tmp_path / "model"
    jobs = [
        work.Job(
            "seal",
            "programs",
            _makes(sealed),
            sealed.is_file,
            _makes(model),
            ("search",),
        ),
        work.Job("search", "programs", third, marker.is_file),
    ]
    staff = work.workers(["0x3:short,programs"])
    assert work.work(tmp_path, jobs, staff, {}, pauses=(0.01, 0.01, 0.01), room=0) == []
    assert count.read_text() == "xxx" and sealed.is_file() and model.is_file()
    assert sealed.stat().st_mtime_ns > marker.stat().st_mtime_ns
    log = (tmp_path / "logs" / "search.log").read_text()
    assert log.count("no result, exit status 0") == 2


def test_a_lost_job_takes_only_what_needs_it_along(tmp_path, capsys):
    never, other = tmp_path / "never", tmp_path / "other"
    jobs = [
        work.Job("search", "programs", _script("sys.exit(3)"), never.is_file),
        work.Job("seal", "programs", _makes(never), never.is_file, (), ("search",)),
        work.Job("other", "short", _makes(other), other.is_file),
    ]
    staff = work.workers(["0:programs", "0:short"])
    lost = work.work(tmp_path, jobs, staff, {}, pauses=(0.01,), room=0)
    assert lost == ["seal", "search"] and other.is_file() and not never.exists()
    said = capsys.readouterr().out
    assert "LOST after 2 tries: seal, search" in said and "finished, LOST" in said


def test_a_worker_survives_an_error_and_a_model_that_needs_a_look_is_said(
    tmp_path, capsys, monkeypatch
):
    done = tmp_path / "done"
    look = _script(f"sys.exit({work.ATTENTION})")
    jobs = [work.Job("a", "short", _makes(done), done.is_file, look)]
    real, calls = work.do, []

    def breaks_once(*arguments):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("No space left on device")
        return real(*arguments)

    monkeypatch.setattr(work, "do", breaks_once)
    staff = work.workers(["0:short"])
    assert work.work(tmp_path, jobs, staff, {}, pauses=(0.01,), room=0) == []
    said = capsys.readouterr().out
    assert "No space left" in said and "SOMEBODY HAS TO LOOK AT IT" in said


def test_nothing_starts_on_a_full_disk(tmp_path, capsys, monkeypatch):
    done, free = tmp_path / "done", iter([10, 10, 5000])
    usage = type("Usage", (), {"free": property(lambda self: next(free, 5000))})
    monkeypatch.setattr(work.shutil, "disk_usage", lambda path: usage())
    jobs = [work.Job("a", "short", _makes(done), done.is_file)]
    staff = work.workers(["0:short"])
    assert work.work(tmp_path, jobs, staff, {}, pauses=(0.01,), room=1000) == []
    said = capsys.readouterr().out
    assert done.is_file() and said.count("WAITS, only") == 1


def test_a_kind_without_a_worker_is_refused_before_anything_starts(tmp_path):
    jobs = [work.Job("a", "expressions", _script("pass"), lambda: False)]
    with pytest.raises(ValueError, match="no worker takes expressions"):
        work.work(tmp_path, jobs, work.workers(["0:programs,short"]), {})


def test_the_jobs_of_a_run_hold_one_seal_per_llm_sr_task(release, tmp_path):
    task = _task("llm_sr", tmp_path, release, ALL)
    _vendored("llm_sr", release, task.root, ALL)
    places = work.Places(release, tmp_path / "models", *[Path("/x")] * 5)
    search, whole = work.jobs(tmp_path, places, ["llm_sr"])
    assert (search.name, whole.name) == ("llm_sr-0-level", "llm_sr-0")
    assert search.kind == whole.kind == "programs" and whole.needs == (search.name,)
    assert search.command[-2:] == ("--target", "level") and not search.after
    assert "--target" not in whole.command and "freeze" in whole.after
    assert not search.done() and not whole.done()
    (task.directory / "llmsr-level").mkdir()
    (task.directory / "llmsr-level" / work.SEARCH_RECORD).write_text("{}")
    assert search.done() and not whole.done()


def test_two_workers_never_take_the_same_job():
    queue = work.Queue(
        [work.Job(str(i), "short", (), lambda: False) for i in range(200)]
    )
    taken: list[str] = []

    def take():
        while job := queue.take(("short",)):
            taken.append(job.name)
            queue.finish(job)

    threads = [threading.Thread(target=take) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(taken, key=int) == [str(i) for i in range(200)]
    assert not queue.more(("short",))
