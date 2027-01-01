"""The external baselines on the expansion packets: inputs, budget cuts, forecasts."""

from __future__ import annotations

import hashlib
import json
import os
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
from autoformalism.rebuttal import llm_ode_campaign, llm_sr_campaign
from autoformalism.rebuttal import phase_c_baselines as pcb
from autoformalism.rebuttal.hosted_models import HOSTED_MODELS
from autoformalism.rebuttal.llm_ode_campaign import SELECTION_METRIC
from autoformalism.rebuttal.llm_sr_programs import (
    ProgramRefused,
    check_program,
    refit,
)
from autoformalism.rebuttal.llm_sr_upstream import best_sample, build_specification
from autoformalism.rebuttal.prefit_replay import sealed_write

REPO = Path(__file__).resolve().parents[1]
FULL = REPO / "configs/expansion_baselines/full"
PACKET = "packet_0123456789abcdef"
SPLIT, ALL = f"{PACKET}_split", f"{PACKET}_all"
SELECTION = ("train_02", "train_05", "train_09", "train_14")
PROMPT = (
    "A. Task specification\n\nA tank is filled.\n\nB. Available data\n\n"
    "- level(t): level of the tank, always positive [unit: m]\n- inflow(t): inflow"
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


@pytest.mark.parametrize("method", SOURCES)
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


@pytest.mark.parametrize("model", ["gemma-4-31b-it", "qwen4-35b-a3b"])
def test_the_plans_of_another_model_differ_in_the_model_only(model):
    folder = FULL.parent / model
    asked = {p.stem for p in FULL.glob("*.json")} - set(picks.CLASSICAL)
    assert {p.stem for p in folder.glob("*.json")} == asked and len(asked) == 7
    assert plans.language_model(folder) == model
    effort = HOSTED_MODELS[model].reasoning_effort
    for method in asked:
        plan = json.loads((folder / f"{method}.json").read_text())
        full = json.loads((FULL / f"{method}.json").read_text())
        assert plans.method_of(plan) == method
        changed = {k for k in plan | full if plan.get(k) != full.get(k)}
        texts = {"purpose", "scope_note"} & changed
        assert changed - texts == {"model"} | (
            {"reasoning_effort"} if effort else set()
        )
        assert plan["model"] == model and plan.get("reasoning_effort") == effort
        assert all(model.split("-")[0] in plan[text].lower() for text in texts)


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
    for name, model in (("d3", "gpt-oss-120b"), ("llm_sr", "gemma-4-31b-it")):
        (folder / f"{name}.json").write_text(json.dumps({"model": model}))
    with pytest.raises(ValueError, match="several models: gemma-4-31b-it, gpt-oss"):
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


def _planned(task: picks.Task) -> picks.Task:
    """The task with a frozen plan beside it, which identifies its search."""
    sealed_write(task.root / "plan.json", {"plan": {"model": "gpt-oss-120b"}})
    return replace(task, model="gpt-oss-120b")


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
    task = _planned(task)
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
    """Also if an earlier state needs a longer last step; the answer is counted out."""
    rng = np.random.default_rng(3)
    cases = [([1.0, 2.0, 3.0, 4.0], [0.5, 3.0, 0.5, 4.0], 4.0)]  # Orion's example
    for _ in range(200):
        spent = np.cumsum(rng.uniform(0, 3, 30))
        cases.append((spent.tolist(), rng.uniform(0, 40, 30).tolist(), 35.0))
    for spent, last, limit in cases:
        states, tried = [picks.State(i, s) for i, s in enumerate(spent)], []

        def finish(i, tried=tried, last=last):
            tried.append(i)
            return picks.Pick("ready", last[i], {"state": i})

        done, found = picks.latest(limit, states, finish)
        fits = [i for i, s in enumerate(spent) if s + last[i] <= limit]
        assert tried == sorted(tried, reverse=True)
        if fits:
            assert done == max(fits) and found.model == {"state": done}
            assert found.seconds == last[done]
        else:
            assert done is None and found.status == "failed" and found.seconds == 0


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
    assert found == replace(task, model="gpt-oss-120b")
    assert found.entry("common") == "llm_ode.gpt-oss-120b.s0.common"
    assert task.entry("common") == "llm_ode.s0.common"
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


def _two_searches(task, monkeypatch, first, second, last_step) -> list[dict]:
    """Two searches with these times per line; the lines that a reading asks for."""
    for name, seconds in (("level", first), ("other", second)):
        lines = [{"seconds": s} for s in seconds]
        _log(task.directory / f"llmsr-{name}" / "processor.jsonl", lines)
    asked = []

    def best(task, lines):
        asked.append(dict(lines))
        return picks.Pick("ready", last_step, {"kind": "x"}, costs={"looks": {}})

    monkeypatch.setattr(picks, "_best_programs", best)
    return asked


def test_two_outputs_of_llm_sr_share_the_budget(release, tmp_path, monkeypatch):
    task = _task("llm_sr", tmp_path, release, ALL, outputs=("level", "other"))
    asked = _two_searches(task, monkeypatch, [10.0] * 9, [10.0] * 9, 25.0)
    assert picks.common(task, 200.0).status == "unfinished"  # 90 s each, below 100 s
    found = picks.common(task, 100.0)  # 50 s each without the last step's 25 s
    assert asked[0] == {"level": 5, "other": 5}
    assert found.cut == {"samples": {"level": 3, "other": 3}} and found.seconds == 85.0
    assert found.costs["search"] == {"level": 30.0, "other": 30.0}


def test_a_finished_search_cannot_use_the_share_of_the_other(
    release, tmp_path, monkeypatch
):
    """Orion's example: 80 and 10 seconds and a last step of 2, with a limit of 100."""
    task = _task("llm_sr", tmp_path, release, ALL, outputs=("level", "other"))
    asked = _two_searches(task, monkeypatch, [10.0] * 8, [5.0] * 2, 2.0)
    _outcome(task, status="complete")
    found = picks.common(task, 100.0)
    assert found.cut == {"samples": {"level": 5, "other": 2}}
    assert found.seconds == 50.0 + 10.0 + 2.0
    asked.clear()
    assert picks.common(task, 160.0).cut is None  # 80 seconds are half of the limit
    assert asked == [{"level": None, "other": None}]


def test_without_a_paid_line_there_is_no_sample(release, tmp_path, monkeypatch):
    """Orion's example: a first line of 10 seconds and a limit of 1."""
    search = _search(tmp_path / "s", [(-0.5, FINE["the present row"])])
    assert search.groups(0) == [] and len(search.groups(1)) == 1
    assert search.walk(0).sample is None and search.walk(0).scored == 0
    task = _task("llm_sr", tmp_path, release, ALL)
    _log(task.directory / "llmsr-level" / "processor.jsonl", [{"seconds": 10.0}])
    monkeypatch.setattr(picks, "_searches", lambda task: {"level": search})
    found = picks.common(task, 1.0)
    assert found.status == "failed" and found.failure == "no sample scored for level"
    assert found.seconds == 0.0 and found.cut == {"samples": {"level": 0}}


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
    "a fixed later row": "    return params[0] * level + inflow[40]\n",
    "smoothing with a window around the row": (
        "    window = np.ones(5) / 5\n"
        "    smooth = np.convolve(np.pad(level, 2, mode='edge'), window, 'valid')\n"
        "    return params[0] * smooth\n"
    ),
    "the next row at one row only": (
        "    after = np.append(level[1:], level[-1])\n"
        "    return params[0] * np.where(np.arange(len(level)) == 40, after, level)\n"
    ),
    "something kept from the first call": (
        "    if not hasattr(equation, 'resolution'):\n"
        "        equation.resolution = np.mean(level)\n"
        "    return params[0] * (level - equation.resolution)\n"
    ),
}
STOPS = {
    "a value that is infinite in one run": (
        "    return params[0] * level / (level[0] - 0.6)\n"
    ),
    "a variable that only a change of the input sets": (
        "    for i in range(1, len(inflow)):\n"
        "        if inflow[i] != inflow[i - 1]:\n            start = i\n"
        "    return params[0] * level + 0 * start\n"
    ),
    "a question to None": (
        "    found = None if np.ptp(inflow) == 0 else inflow\n"
        "    return params[0] * level + 0 * found.size\n"
    ),
    "a name that exists nowhere": (
        "    return params[0] * level + (0 if np.ptp(inflow) else dt)\n"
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
    "a forward difference in the first row only": (
        "    change = np.empty_like(level)\n"
        "    change[0] = level[1] - level[0]\n"
        "    change[1:] = level[1:] - level[:-1]\n"
        "    return params[0] * level + params[1] * change\n"
    ),
    "a delay that stops on few rows": (
        "    old = np.concatenate([np.zeros(5), level[:-5]])\n"
        "    return params[0] * level + params[1] * old\n"
    ),
    "a delay that is longer than a run": (
        "    old = np.concatenate([np.zeros(80), level[:-80]])\n"
        "    return params[0] * level + params[1] * old\n"
    ),
    "a filter with weights for every row of the table": (
        "    weights = np.exp(-np.arange(len(inflow)) / (90 * abs(params[2]) + 1))\n"
        "    past = np.convolve(inflow, weights / weights.sum())[: len(inflow)]\n"
        "    return params[0] * level + params[1] * past\n"
    ),
    "a row vector": ("    return params[:2][None, :] @ np.vstack([level, inflow])\n"),
    "rounding in a run at rest": (
        "    noise = 1e-13 * np.gradient(level)\n"
        "    return np.where(inflow == inflow[0], noise, params[0] * inflow)\n"
    ),
}


@pytest.fixture(autouse=True)
def _any_score(monkeypatch):
    """The invented programs below have invented scores, not those of their fits."""
    monkeypatch.setattr(samples, "SAME_LOSS", np.inf)


def _look(table: samples.Table, body: str, parameters=None) -> samples.Look:
    """A look at a program with given coefficients."""
    parameters = parameters or (0.2, -0.3, *(0.4 + 0.1 * i for i in range(8)))
    program = check_program(HEAD + body, ("level", "inflow"))
    look = samples.look_at_program(
        program, table.values, table.rows, table.look_at(), parameters=parameters
    )
    assert look.parameters == tuple(parameters) and look.look_seconds > 0
    return look


@pytest.mark.parametrize("name", [*AHEAD, *STOPS, *FINE])
def test_a_look_knows_what_can_be_computed_in_a_forecast(name):
    said = _look(_table(), {**AHEAD, **STOPS, **FINE}[name]).obstacle
    if name in FINE:
        assert said is None
    else:
        assert ("reads later rows" if name in AHEAD else "does not run") in said


SWITCH = (  # found in a real search: a short delay takes a central difference
    "    if 0 < params[2] < {limit}:\n"
    "        return params[0] * level - params[2] * np.gradient(level)\n"
    "    return params[0] * level + params[1] * inflow\n"
)


def test_coefficients_can_switch_a_look_ahead_on_and_off():
    body, ones = SWITCH.format(limit=1), (1.0,) * 7
    assert _look(_table(), body, (1.0, 1.0, 2.0, *ones)).obstacle is None
    assert "later rows" in _look(_table(), body, (1.0, 1.0, 0.5, *ones)).obstacle


def test_a_builtin_that_only_we_do_not_offer_is_not_the_programs_fault():
    """LLM-SR's own evaluator offers ``type`` to a program, and our process does not."""
    with pytest.raises(ProgramRefused, match="NameError"):
        _look(_table(), "    kind = type(level)\n    return params[0] * level\n")
    with pytest.raises(ProgramRefused, match="MemoryError"):
        _look(_table(), "    return level + np.zeros(10**17)[: len(level)]\n")


def test_a_look_needs_a_label_or_coefficients():
    table = _table()
    program = check_program(HEAD + FINE["a memory"], ("level", "inflow"))
    given = program, table.values, table.rows, table.look_at()
    with pytest.raises(ValueError, match="either a label"):
        samples.look_at_program(*given)
    with pytest.raises(ValueError, match="do not add up"):
        samples.look_at_program(program, table.values, (61,), [[0]], parameters=(1.0,))
    fitted = samples.look_at_program(*given, label=table.labels[:, 0])
    again = refit(program, table.values, table.labels[:, 0])
    assert (fitted.parameters, fitted.loss) == (again.parameters, again.loss)
    assert fitted.obstacle is None and fitted.fit_seconds > 0


def test_a_look_tries_the_rows_before_an_input_changes():
    table = _table()
    tried, inflow = table.look_at(), table.values[:, 1].reshape(16, -1)
    assert len(tried) == 16
    for run, rows in zip(inflow, tried, strict=True):
        assert {0, 1, 2, 3, 4, 10, 20, 60} <= set(rows) and max(rows) == 60
        assert set(np.flatnonzero(np.abs(np.diff(run)) > 1e-9)) <= set(rows)


def test_a_delay_starts_its_forecast_with_the_rows_that_there_are():
    """Without the copies of the present row it stops at once."""
    body = FINE["a delay that stops on few rows"]
    parameters = (-0.5, -0.2, *(1.0,) * 8)
    model = _program(body, present=False, parameters=parameters)
    run = _run(1.0, 0.2)
    level = forecast.rollouts(model, [run])[0]["level"]
    slope = np.diff(level[:4]) / 0.1  # nothing has arrived from five rows ago
    assert np.allclose(slope, -0.5 * (level[:3] + level[1:4]) / 2, rtol=2e-2)
    short = forecast.rollouts(model | {"table_rows": 0}, [run])[0]
    assert "row 0: ValueError" in short


def test_a_forecast_does_not_depend_on_the_one_before_it():
    model = _program(AHEAD["something kept from the first call"], present=False)
    first, second = _run(1.0, 0.7), _run(0.5, 0.2)
    both = forecast.rollouts(model, [first, second])
    alone = forecast.rollouts(model, [second])
    assert np.array_equal(both[1]["level"], alone[0]["level"])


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
        (None, FINE["a memory"]),  # their counter leaves out sample 1
        (-0.1, AHEAD["a central difference"]),
        (-0.3, FINE["a memory"]),
        (-0.2, STOPS["a question to None"]),
        (-0.05, AHEAD["the next input, which is constant nearly everywhere"]),
        (-0.3, FINE["the row before"]),
    ]
    search = _search(tmp_path / "s", bodies)
    groups = [[s["sample_order"] for s in group] for group in search.groups()]
    assert groups == [[5], [2], [4], [3, 6], [0]]
    own = best_sample(tmp_path / "s")  # LLM-SR's own choice
    walk = search.walk()
    assert (walk.sample, walk.ahead, walk.stops, walk.scored) == (3, 2, 1, 6)
    assert walk.first["sample"] == own["sample_order"] and walk.score == -0.3
    assert walk.first["obstacle"] == "it reads later rows"
    assert walk.equation is None and walk.record["name"] == "equation"
    assert tuple(walk.record["parameters"]) == search._looks[3].parameters
    assert 0.1 < walk.seconds < 60 and walk.repeated_seconds > 0
    assert search.walk() == walk  # looked at once, and charged again in full
    early = search.walk(2)
    assert (early.sample, early.passed_over, early.first["sample"]) == (0, 1, 2)
    assert early.equation is not None and early.scored == 2
    nothing = _search(tmp_path / "none", [(None, FINE["a memory"])]).walk()
    assert (nothing.sample, nothing.scored, nothing.seconds) == (None, 0, 0.0)


def test_a_search_without_a_usable_program_says_so_and_is_charged(
    release, tmp_path, monkeypatch
):
    """Orion's example: rejected programs cost seconds and can be audited."""
    ahead = AHEAD["a central difference"]
    bodies = [(-0.1, ahead), (None, ahead), (-0.1, ahead + "\n"), (-0.2, ahead + " ")]
    search = _search(tmp_path / "s", bodies)
    walk = search.walk()
    assert walk.sample is None and walk.seconds > 0 and walk.passed_over == 3
    audit = search.audit(5)
    assert (audit["kept"], audit["judged_by_another"]) == (None, 1)
    assert audit["fitted_now"] == [2] and audit["usable_after_all"] == []
    task = _task("llm_sr", tmp_path, release, ALL)
    monkeypatch.setattr(picks, "_searches", lambda task: {"level": search})
    found = picks._best_programs(task, {"level": None})
    assert found.status == "failed" and found.seconds == walk.seconds
    assert found.failure.startswith("none of the 3 programs of level can be computed")
    assert "passed over 3 better programs" in found.remark and "none" in found.remark


def _counted(monkeypatch, **changes) -> list[str]:
    """The programs that are fitted, with changes to what their looks say."""
    asked, real = [], samples.look_at_program

    def look(program, *arguments, **named):
        asked.append(program.source)
        return replace(real(program, *arguments, **named), **changes)

    monkeypatch.setattr(samples, "look_at_program", look)
    return asked


@pytest.mark.parametrize(("jobs", "fits"), [(1, 3), (4, 4)])
def test_only_the_looks_and_the_kept_fit_are_charged(tmp_path, monkeypatch, jobs, fits):
    """The charge is the same whether the programs are fitted one by one or at once."""
    monkeypatch.setattr(samples, "JOBS", jobs)
    bodies = [(-0.5, FINE["a memory"]), (-0.6, FINE["the row before"])]
    bodies += [(-0.1 * i, SWITCH.format(limit=3)) for i in (1, 2)]
    asked = _counted(monkeypatch, fit_seconds=1000.0, look_seconds=10.0)
    walk = _search(tmp_path / "s", bodies).walk()
    assert (walk.sample, walk.ahead, walk.stops) == (0, 2, 0)
    assert walk.seconds == 3 * 10.0 + 1000.0 and walk.repeated_seconds == 2 * 1000.0
    assert len(asked) == fits  # the last one ahead of time


@pytest.mark.parametrize(("jobs", "fits"), [(1, 2), (3, 3)])
def test_one_program_stands_for_all_with_the_same_score(
    tmp_path, monkeypatch, jobs, fits
):
    monkeypatch.setattr(samples, "JOBS", jobs)
    ahead = AHEAD["a central difference"]
    refused = "    class A: pass\n    return level\n"
    bodies = [(-0.9, FINE["the present row"]), (-0.1, refused)]
    bodies += [(-0.1, ahead + "\n" * i) for i in range(5)]
    bodies += [(-0.5, refused), (-0.5, FINE["a memory"])]
    asked = _counted(monkeypatch)
    search = _search(tmp_path / "s", bodies)
    walk = search.walk()  # the refused ones have a sibling that runs
    assert (walk.sample, walk.ahead, walk.stops) == (8, 6, 0)
    assert len(asked) == fits
    found = search.audit(3)
    assert found["judged_by_another"] == 4 and len(found["fitted_now"]) == 3
    assert found["usable_after_all"] == [] and found["do_not_run_here"] == []
    # If the siblings were not the same program, the audit would find out.
    bodies = [(-0.9, FINE["the present row"]), (-0.1, ahead), (-0.1, FINE["a memory"])]
    assert _search(tmp_path / "t", bodies).audit(5)["usable_after_all"] == [2]


def test_a_fit_has_to_give_llm_srs_own_score(tmp_path, monkeypatch):
    monkeypatch.setattr(samples, "SAME_LOSS", 1e-6)
    body, table = FINE["a memory"], _table()
    program = check_program(HEAD + body, ("level", "inflow"))
    loss = refit(program, table.values, table.labels[:, 0]).loss
    assert _search(tmp_path / "s", [(-loss, body)]).walk().sample == 0
    with pytest.raises(samples.RefusedHere, match="its fit ends elsewhere here"):
        _search(tmp_path / "t", [(-loss * 1.001, body)]).walk()
    _counted(monkeypatch, parameters=(1.0,) * 10)
    with pytest.raises(samples.RefusedHere, match="two fits of it differ"):
        _search(tmp_path / "u", [(-loss, body)]).walk()


def test_a_better_program_that_does_not_run_here_is_read_by_a_person(
    tmp_path, monkeypatch
):
    refused = "    class Filter: pass\n" + AHEAD["a central difference"]
    ours = "    kind = type(level)\n    return params[0] * level\n"
    fine, memory = FINE["the present row"], FINE["a memory"]
    search = _search(tmp_path / "s", [(-0.3, fine), (-0.1, refused), (-0.2, ours)])
    with pytest.raises(samples.RefusedHere, match=r"2 programs .*ClassDef.*type") as no:
        search.walk()
    known = {samples.digest(g[0]): {"obstacle": "read"} for g in search.groups()[:2]}
    assert all(digest in str(no.value) for digest in known)
    (tmp_path / "read.json").write_text(json.dumps({"programs": known}))
    monkeypatch.setattr(samples, "READ_BY_HAND", tmp_path / "read.json")
    again = _search(tmp_path / "t", [(-0.3, fine), (-0.1, refused), (-0.2, ours)])
    assert (again.walk().sample, again.walk().stops) == (0, 2)
    monkeypatch.setattr(samples, "JOBS", 3)  # a worse one that fails does not matter
    walk = _search(tmp_path / "u", [(-0.1, memory), (-0.4, ours + " ")]).walk()
    assert (walk.sample, walk.passed_over) == (0, 0)


def test_the_programs_read_by_hand_are_listed_with_a_reason():
    known = json.loads(samples.READ_BY_HAND.read_text())["programs"]
    assert all(len(k) == 64 and v["obstacle"].strip() for k, v in known.items())
    assert samples.read_by_hand().keys() == known.keys()


def test_an_exception_of_numpys_solvers_may_be_caught():
    body = (
        "    try:\n        slope = np.linalg.solve(np.eye(2), params[:2])[0]\n"
        "    except np.linalg.LinAlgError:\n        slope = params[0]\n"
        "    return slope * level\n"
    )
    assert _look(_table(), body).obstacle is None


def test_evaluations_that_a_busy_processor_cut_short_are_found(tmp_path, monkeypatch):
    """Two of them would have had a score, and one of these is better than the best."""
    good = "    return params[0] * level + params[1] * inflow + params[2]\n"
    poor, fails = "    return params[0] * inflow\n", "    return level[:, 9]\n"
    table = _table()
    program = check_program(HEAD + good, ("level", "inflow"))
    best = -refit(program, table.values, table.labels[:, 0]).loss
    history = [  # score, program, seconds since the one before, processor seconds
        (best * 1.5, poor, 0.0, 0.2),
        (None, good, 30.1, 2.0),  # cut short
        (None, poor, 30.1, 0.5),  # cut short
        (None, fails, 45.0, 0.4),  # it fails on its own, after a slow request
        (None, good, 30.1, 30.0),  # it had its 30 seconds
        (None, good, 45.0, 0.01),  # refused before it ran, after a slow request
        (None, good, 3.0, 2.0),
        (best * 2, good, 31.0, 2.0),
    ]
    search = _search(tmp_path / "s", [(score, body) for score, body, _, _ in history])
    _log(search.folder / "processor.jsonl", [{"seconds": s} for *_, s in history])
    now = 1_800_000_000.0
    for number, (_, _, wall, _) in enumerate(history):
        now += wall
        os.utime(search.folder / "samples" / f"samples_{number}.json", (now, now))
    assert search.stopped_early() == {
        "evaluations": 8, "suspected": 3, "lost": 2, "better_than_the_best": [1],
    }
    monkeypatch.setattr(samples, "CLOCK", 1e-9)  # they would not end in time anyway
    assert search.stopped_early()["lost"] == 0
    empty = _search(tmp_path / "e", [(None, fails)])
    assert empty.stopped_early()["suspected"] == 0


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
    assert whole.costs["search"] == {"level": 75.0}
    charged = [*whole.costs["looks"].values()]
    charged += whole.costs["fit of the kept program"].values()
    charged += [75.0, whole.costs["form of the model"]]
    assert whole.seconds == pytest.approx(sum(charged))
    assert whole.costs["not charged"]["repeated fits"]["level"] > 0
    choice = whole.choice["level"]
    assert choice["first choice"]["sample"] == 3 and choice["kept"]["rank"] == 2
    assert choice["passed over"] == {"read later rows": 1, "do not run": 0}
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
        "training_sd": {"level": 0.3},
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
        "table_rows": 976,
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
    task = _planned(_task("spec_sindy", tmp_path / "run", release, SPLIT))
    done = {"status": "complete", "equations": {"level": "inflow - 0.8 * level"}}
    _outcome(task, **done, design_reply_error=None)
    log = [{"stage": "selection", "seconds": 90.0}]
    _log(task.directory / "processor.jsonl", log)
    models, name = tmp_path / "models", "spec_sindy.gpt-oss-120b.s0"
    rows = forecast.freeze(task, models, 3900.0, commit="a")
    assert [r["entry"] for r in rows] == [f"{name}.common", f"{name}.published"]
    assert {r["status"] for r in rows} == {"ready"}
    assert rows[0]["processor_minutes"] == "1.5"
    assert rows[0]["program"].startswith("commit a: python scripts/expansion_")
    assert rows == forecast.freeze(task, models, 3900.0, commit="a")  # read once
    for changes, what in (
        ({"limit": 1.0, "commit": "a"}, "budget_seconds"),
        ({"limit": 3900.0, "commit": "b"}, "reader"),
    ):
        with pytest.raises(ValueError, match=f"another {what}; freeze into a new"):
            forecast.freeze(task, models, **changes)
    _log(task.directory / "processor.jsonl", log * 2)
    with pytest.raises(ValueError, match="another search; freeze into a new folder"):
        forecast.freeze(task, models, 3900.0, commit="a")
    assert forecast.as_csv(rows).splitlines()[0] == ",".join(forecast.LISTED)
    seal(tmp_path / "handout/requests" / f"{PACKET}.json", _request())
    answered = forecast.answer_all(models, tmp_path / "handout", tmp_path / "out")
    assert [(r["requested"], r["failed"]) for r in answered] == [(2, 0), (2, 0)]
    path = tmp_path / f"out/{name}.common" / f"{PACKET}.json"
    assert json.loads(path.read_text())["method"] == f"{name}.common"
    record = read_seal(models / f"{name}.common" / f"{PACKET}.json")
    assert record["costs"] == {"selection": 90.0}
    whole = pcb.load_cell(release, ALL).dataset.train.trajectories
    level = np.concatenate([t.targets["level"] for t in whole])
    assert len(whole) == 16 and record["training_sd"]["level"] == np.std(level)
    runs = pcb.load_cell(release, SPLIT).dataset.validation.trajectories
    error = forecast.replay_error(record, runs, {"level": 1.0})
    assert error < 1e-4


def _solutions(*curves):
    """A solver that returns these curves one after the other, a second for each."""
    left, asked = list(curves), []

    def solve(settings, deadline):
        asked.append((settings.integration_method, settings.relative_tolerance))
        deadline.spend(1.0)
        if deadline.passed():
            raise TimeoutError
        found = left.pop(0)
        return found if isinstance(found, str) else {"level": np.full(3, found)}

    return solve, asked


def test_a_solution_needs_a_second_one_close_to_it():
    sd = {"level": 2.0}
    solve, asked = _solutions(1.0, 1.0019)
    assert forecast._checked(solve, sd, 50.0)["level"][0] == 1.0
    assert asked == [("RK45", 1e-9), ("RK45", pytest.approx(1e-7))]
    solve, asked = _solutions(1.0, 1.01, 1.001)  # the narrow tolerance agrees
    assert forecast._checked(solve, sd, 50.0)["level"][0] == 1.0
    solve, asked = _solutions(1.0, 1.01, 1.01, 1.5, 1.5)  # the other solver agrees
    assert forecast._checked(solve, sd, 50.0)["level"][0] == 1.5
    assert [name for name, _ in asked] == ["RK45"] * 3 + ["Radau"] * 2
    said = forecast._checked(_solutions(1.0, 1.01, "stiff", "x")[0], sd, 50.0)
    assert "RK45 at 100 times the tolerance: 0.005 SD away" in said
    assert "RK45 at 0.01 times the tolerance: stiff" in said and "Radau: x" in said
    assert forecast._checked(_solutions(1.0)[0], None, 50.0)["level"][0] == 1.0


def test_one_allowance_covers_both_solvers():
    solve, asked = _solutions("stiff", 1.0, 1.0)
    assert forecast._checked(solve, None, 1.5) == "RK45: stiff; over 1.5 s in all"
    assert len(asked) == 2


def test_models_on_a_fixed_grid_are_repeated(monkeypatch):
    model = _program(FINE["a memory"], present=False)
    run, sd = _run(1.0, 0.2), {"level": 0.3}
    first = forecast.rollouts(model, [run], sd=sd)[0]
    assert np.array_equal(first["level"], forecast.rollouts(model, [run])[0]["level"])
    count = iter(range(9))
    changing = lambda *_: [{"level": np.full(61, float(next(count)))}]  # noqa: E731
    monkeypatch.setattr(forecast, "_ran", changing)
    assert forecast.rollouts(model, [run], sd=sd) == ["a repeat gives other numbers"]


def test_the_effort_beside_processor_time_is_counted(release, tmp_path):
    task = _planned(_task("d3", tmp_path, release, SPLIT))
    waiting = forecast.effort(task)  # a search that has not begun
    assert waiting["requests"] == waiting["hours_between_files"] == 0
    answer = {"event": "llm_response", "usage": {"total_tokens": 70}}
    four = answer | {"finish_reasons": ["stop", "length", "stop", "max_output_tokens"]}
    calls = [four, answer | {"cache_hit": True}, {"event": "llm_failure"}]
    _log(task.directory / "llm_calls.jsonl", calls)
    _log(task.directory / "llmsr-x.interrupted-1" / "llm_calls.jsonl", calls)
    found = forecast.effort(task)
    assert (found["requests"], found["failed_requests"], found["tokens"]) == (2, 1, 140)
    assert (found["answers"], found["cut_off"]) == (5, 2)
    assert found["from_cache"] == 1 and found["language_model"] == "gpt-oss-120b"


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
    task = _planned(_task("spec_sindy", tmp_path / "run", release, SPLIT))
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
            "expressions",
            _makes(sealed),
            sealed.is_file,
            _makes(model),
            ("search",),
        ),
        work.Job("search", "expressions", third, marker.is_file),
    ]
    staff = work.workers(["0x3:short,expressions"])
    assert work.work(tmp_path, jobs, staff, {}, pauses=(0.01, 0.01, 0.01), room=0) == []
    assert count.read_text() == "xxx" and sealed.is_file() and model.is_file()
    assert sealed.stat().st_mtime_ns > marker.stat().st_mtime_ns
    log = (tmp_path / "logs" / "search.log").read_text()
    assert log.count("no result, exit status 0") == 2


def test_a_lost_job_takes_only_what_needs_it_along(tmp_path, capsys):
    never, other = tmp_path / "never", tmp_path / "other"
    jobs = [
        work.Job("search", "expressions", _script("sys.exit(3)"), never.is_file),
        work.Job("seal", "expressions", _makes(never), never.is_file, (), ("search",)),
        work.Job("other", "short", _makes(other), other.is_file),
    ]
    staff = work.workers(["0:expressions", "0:short"])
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


def test_a_crowded_processor_is_refused_before_anything_starts(tmp_path):
    """LLM-SR stops an evaluation after 30 seconds of wall time."""
    jobs = [work.Job("a", "expressions", _script("pass"), lambda: False)]
    for crowded in ("0x5:expressions", "0x2:programs,expressions"):
        with pytest.raises(ValueError, match="processor 0"):
            work.work(tmp_path, jobs, work.workers([crowded]), {})
    with pytest.raises(ValueError, match="processor 0 takes programs"):
        staff = work.workers(["0:programs", "0:expressions"])
        work.check_staff(jobs, staff)
    work.check_staff(jobs, work.workers(["0x4:expressions,short", "0x9:short"]))


def test_llm_ode_only_gets_the_processor_time_that_is_left(
    release, tmp_path, monkeypatch
):
    for method, cell in (("llm_ode", SPLIT), ("llm_sr", ALL)):
        _vendored(method, release, _task(method, tmp_path, release, cell).root, cell)
    places = work.Places(release, tmp_path / "models", *[Path("/x")] * 6)
    jobs = work.jobs(tmp_path, places, ["llm_ode", "llm_sr"])
    assert {j.name: j.yields for j in jobs} == {
        "llm_ode-0": True, "llm_sr-0-level": False, "llm_sr-0": False,
    }
    started = []

    def run(command, **_):
        started.append(command[: command.index("true")])
        return type("Ended", (), {"returncode": 0})()

    monkeypatch.setattr(work.subprocess, "run", run)
    monkeypatch.setattr(work.sys, "platform", "linux")
    for yields in (True, False):
        work.do(
            work.Job("a", "short", ("true",), lambda: False, yields=yields),
            3,
            tmp_path,
            {},
        )
    bound = ["taskset", "-c", "3"]
    assert started == [[*bound, "chrt", "--idle", "0"], bound]


def test_the_jobs_of_a_run_hold_one_seal_per_llm_sr_task(release, tmp_path):
    task = _task("llm_sr", tmp_path, release, ALL)
    _vendored("llm_sr", release, task.root, ALL)
    places = work.Places(release, tmp_path / "models", *[Path("/x")] * 6)
    search, whole = work.jobs(tmp_path, places, ["llm_sr"])
    assert (search.name, whole.name) == ("llm_sr-0-level", "llm_sr-0")
    assert search.kind == whole.kind == "programs" and whole.needs == (search.name,)
    assert search.command[-2:] == ("--target", "level") and not search.after
    assert "--target" not in whole.command and "freeze" in whole.after
    assert not search.done() and not whole.done()
    (task.directory / "llmsr-level").mkdir()
    (task.directory / "llmsr-level" / work.SEARCH_RECORD).write_text("{}")
    assert search.done() and not whole.done()


def test_a_run_has_one_model_with_its_route_and_its_places(release, tmp_path):
    task = _task("d3", tmp_path, release, SPLIT)
    qwen = replace(task, model="qwen4-35b-a3b")
    assert work.language_model([task]) is None
    assert work.language_model([task, qwen]) == HOSTED_MODELS["qwen4-35b-a3b"]
    with pytest.raises(ValueError, match="several models"):
        work.language_model([qwen, replace(task, model="gpt-oss-120b")])
    places = work.Places(*[tmp_path / n for n in "rmpcjosx"])
    base = work.environment(places, HOSTED_MODELS["qwen4-35b-a3b"])
    assert base["AF_VLLM_BASE_URL"] == "https://llm.jetstream-cloud.org/qwen4-35b-a3b"
    assert len(list(Path(base["AF_REQUEST_PLACES"]).iterdir())) == 8
    base = work.environment(places, HOSTED_MODELS["gemma-4-31b-it"])
    assert base["AF_VLLM_BASE_URL"].endswith("/gemma-4-31b-it")
    assert "AF_REQUEST_PLACES" not in base
    assert base["PYTHONPATH"] == f"{REPO / 'src'}:{tmp_path / 'x'}"  # with JAX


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
