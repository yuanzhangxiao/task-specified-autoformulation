"""One frozen plan per method, each in the format of the campaign that runs it."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from autoformalism.expansion_baselines import hidden_campaign, inputs, picks
from autoformalism.rebuttal import llm_ode_campaign, llm_sr_campaign
from autoformalism.rebuttal import phase_b_nine_case_d3 as d3_family
from autoformalism.rebuttal import phase_b_nine_case_spec_sindy as spec_sindy
from autoformalism.rebuttal import phase_c_classical_vm as classical


def method_of(plan: dict) -> str:
    """The method that a plan runs, read from what sets it apart."""
    if "methods" in plan:  # SINDy or PySR
        (only,) = plan["methods"]
        return only["method"]
    if "feature_count" in plan:
        return "spec_sindy"
    if plan["method"] == "llm_ode":
        given = plan["prompt_policy"]["supplies_public_task_specification"]
        return "llm_ode" if given else "llm_ode_published_prompt"
    if plan["method"] == "llm_sr":
        return "llm_sr_expression" if plan.get("hypothesis_form") else "llm_sr"
    return plan["method"]


def cells_of(method: str) -> str:
    """LLM-SR has no step that needs held-out runs, so it fits all 16 events."""
    return "all" if method in picks.LLM_SR else "split"


def language_model(folder: Path) -> str | None:
    """The one language model that the plans of a folder name, if any names one."""
    named = {json.loads(p.read_text()).get("model") for p in folder.glob("*.json")}
    models = named - {None}
    if len(models) > 1:
        raise ValueError(f"the plans name several models: {', '.join(sorted(models))}")
    return models.pop() if models else None


def prepare(folder: Path, release: Path, run: Path) -> dict[str, int]:
    """Freeze every plan of a folder into a run; the number of tasks per method."""
    freeze: dict[str, Callable[[Path, Path, Path], dict]] = {
        **dict.fromkeys(picks.CLASSICAL, classical.prepare),
        "spec_sindy": spec_sindy.prepare,
        **dict.fromkeys(picks.D3_FAMILY, d3_family.prepare),
        **dict.fromkeys(picks.LLM_ODE, llm_ode_campaign.prepare_phase_c),
        **dict.fromkeys(picks.LLM_SR, llm_sr_campaign.prepare_phase_c),
        **dict.fromkeys(picks.HIDDEN, hidden_campaign.prepare),
    }
    counts = {}
    language_model(folder)  # one for all, so that a run belongs to one model
    for path in sorted(folder.glob("*.json")):
        plan = json.loads(path.read_text(encoding="utf-8"))
        method = method_of(plan)
        if path.stem != method:
            raise ValueError(f"{path.name} is a plan for {method}")
        if not plan["status"].startswith("frozen"):
            raise ValueError(f"{path.name} is not frozen, so it does not run")
        view = cells_of(method)
        for cell in plan["cells"]:
            name = cell["benchmark_id"]
            if name != f"{inputs.packet_of(name)}_{view}":
                raise ValueError(f"{method} reads the cells called ..._{view}")
        freeze[method](path, release, run / method)
        counts[method] = len(picks.tasks(run, method, release))
    if not counts:
        raise ValueError(f"{folder} holds no plan")
    return counts


def limit_seconds(path: Path) -> float:
    """The common budget in processor seconds of the machine that runs the searches.

    It is defined on another computer. One fixed job was timed on both.
    """
    budget = json.loads(path.read_text(encoding="utf-8"))
    job = budget["reference_job_seconds"]
    return 60.0 * budget["minutes"] * job["search_machine"] / job["budget_machine"]
