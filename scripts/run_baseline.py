#!/usr/bin/env python3
"""Run one leakage-safe baseline and write a JSON result."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from autoformalism.baselines.core import baseline_validation_context
from autoformalism.baselines.d3 import (
    run_d3_native_no_tools,
    run_d3_native_no_tools_development,
)
from autoformalism.baselines.models import BaselineConfig, BaselineRunStatus
from autoformalism.baselines.runner import run_baseline, run_baseline_development
from autoformalism.config import DataConfig
from autoformalism.data import (
    BenchmarkLoader,
    BenchmarkRegistry,
    BenchmarkSpec,
)
from autoformalism.execution import _parse_model
from autoformalism.llm import (
    LLMConfig,
    VLLMReasoningEffort,
    create_llm_client,
)
from autoformalism.rebuttal.phase_c_baselines import load_cell as load_phase_c_cell
from autoformalism.rebuttal.phase_c_baselines import tier_of

# Retain the private import used by older tests and external experiment scripts.
_baseline_validation_context = baseline_validation_context


def build_parser() -> argparse.ArgumentParser:
    """Build the baseline CLI parser for execution and argument tests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("AUTOFORMALISM_DATA_ROOT", "data_raw")),
    )
    parser.add_argument("--benchmark-id", default="original_b1")
    parser.add_argument("--tier", choices=("easy", "medium", "hard"), default="easy")
    parser.add_argument(
        "--phase-c-release",
        type=Path,
        help=(
            "read --benchmark-id as a cell of this Phase C development release "
            "instead of the legacy registry; the tier comes from the cell name"
        ),
    )
    parser.add_argument(
        "--method",
        required=True,
        choices=(
            "persistence",
            "sindy",
            "pysr",
            "llm_feature_sindy",
            "d3_native_no_tools",
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model")
    parser.add_argument(
        "--development-only",
        action="store_true",
        help="select on train/validation and leave the test split unopened",
    )
    parser.add_argument(
        "--llm-cache-only",
        action="store_true",
        help="fail closed on an LLM cache miss without contacting a provider",
    )
    parser.add_argument(
        "--llm-cache-root",
        type=Path,
        help="shared flat cache directory for cache-only baseline replay",
    )
    parser.add_argument("--llm-max-output-tokens", type=int, default=2048)
    parser.add_argument("--llm-timeout-seconds", type=float, default=900.0)
    parser.add_argument("--llm-max-attempts", type=int, default=3)
    parser.add_argument(
        "--vllm-base-url", default="http://127.0.0.1:8000"
    )
    parser.add_argument(
        "--vllm-reasoning-effort",
        choices=("low", "medium", "high"),
        default="low",
    )
    parser.add_argument("--vllm-temperature", type=float, default=0.0)
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/baselines"))
    parser.add_argument(
        "--pysr-iterations",
        type=int,
        default=40,
        help="Number of PySR evolutionary iterations per target (default: 40).",
    )
    parser.add_argument(
        "--sindy-thresholds",
        type=float,
        nargs="+",
        help=(
            "Sequential-thresholded least-squares grid selected by validation "
            "rollout (default: the versioned BaselineConfig grid)."
        ),
    )
    parser.add_argument(
        "--maximum-expression-size",
        type=int,
        default=30,
        help="Maximum PySR expression-tree size (default: 30).",
    )
    parser.add_argument(
        "--d3-generations",
        type=int,
        default=20,
        help="Maximum number of D3 propose-fit-reflect generations (default: 20).",
    )
    parser.add_argument(
        "--d3-patience",
        type=int,
        default=20,
        help="Stop D3 after this many generations without improvement.",
    )
    parser.add_argument(
        "--wall-timeout-seconds",
        type=float,
        default=1_800.0,
        help="Hard wall-clock limit for the complete baseline run (default: 1800).",
    )
    parser.add_argument(
        "--rollout-seconds",
        type=float,
        help=(
            "limit of one rollout while SINDy or PySR chooses a model; a longer one "
            "has failed (default: no limit). Also logs the processor time and every "
            "model tried beside the result."
        ),
    )
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    return parser


def main() -> None:
    """Parse, execute, and persist one baseline run."""
    parser = build_parser()
    args = parser.parse_args()
    if args.wall_timeout_seconds <= 0:
        parser.error("--wall-timeout-seconds must be positive")
    if args.phase_c_release is not None:
        if not args.development_only:
            parser.error("Phase C has no released test split; pass --development-only")
        args.tier = tier_of(args.benchmark_id)
    if not args._worker:
        _supervise(args)
        return
    _run_worker(args, parser)


def _run_worker(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Execute one baseline inside the killable supervised worker process."""
    started = time.monotonic()
    output = _output_directory(args)
    output.mkdir(parents=True, exist_ok=True)
    try:
        result = _execute_baseline(args, parser, output)
    except Exception as exc:
        elapsed = time.monotonic() - started
        _write_status(
            output,
            BaselineRunStatus(
                status="failed",
                elapsed_wall_seconds=elapsed,
                wall_timeout_seconds=args.wall_timeout_seconds,
                error=f"{type(exc).__name__}: {str(exc)[:2000]}",
            ),
        )
        raise
    elapsed = time.monotonic() - started
    result = result.model_copy(
        update={
            "elapsed_wall_seconds": elapsed,
            "wall_timeout_seconds": args.wall_timeout_seconds,
        }
    )
    payload = result.model_dump(mode="json")
    (output / "result.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_status(
        output,
        BaselineRunStatus(
            status="complete",
            elapsed_wall_seconds=elapsed,
            wall_timeout_seconds=args.wall_timeout_seconds,
        ),
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


def _execute_baseline(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    output: Path,
):
    """Load leakage-safe inputs and dispatch one configured baseline method."""

    if args.phase_c_release is not None:
        public = load_phase_c_cell(
            args.phase_c_release.expanduser().resolve(), args.benchmark_id
        )
        dataset, context, prompt = public.dataset, public.context, public.prompt
        (output / "phase_c_identity.json").write_text(
            json.dumps(public.identity, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    else:
        root = args.data_root.expanduser().resolve()
        registry = BenchmarkRegistry()
        spec = registry.get(args.benchmark_id)
        loader = BenchmarkLoader(registry)
        data_config = DataConfig(
            root=root, benchmark_id=args.benchmark_id, tier=args.tier
        )
        dataset = loader.load_development(data_config)
        if not args.development_only:
            loader.validate_test_paths(data_config)
        context = baseline_validation_context(dataset, spec)
        prompt_path = _baseline_prompt_path(root, spec, args.tier)
        prompt = prompt_path.read_text(encoding="utf-8")
    config_values: dict[str, object] = {
        "method": args.method,
        "seed": args.seed,
        "llm_model": args.model,
        "pysr_iterations": args.pysr_iterations,
        "maximum_expression_size": args.maximum_expression_size,
        "d3_generations": args.d3_generations,
        "d3_patience": args.d3_patience,
        "wall_timeout_seconds": args.wall_timeout_seconds,
        "rollout_seconds": args.rollout_seconds,
    }
    if args.sindy_thresholds is not None:
        config_values["sindy_thresholds"] = tuple(args.sindy_thresholds)
    config = BaselineConfig(**config_values)
    if args.method == "d3_native_no_tools":
        if not args.model:
            parser.error("--model is required for d3_native_no_tools")
        provider, model = _parse_model(args.model)
        cache_directory = args.llm_cache_root or output / "llm_cache"
        client = create_llm_client(
            LLMConfig(
                provider=provider,
                model=model,
                cache_directory=cache_directory,
                log_path=output / "llm_events.jsonl",
                proposal_target_channels=dataset.roles.targets,
                proposal_protected_parameter_names=tuple(
                    sorted(
                        {
                            *dataset.roles.targets,
                            *dataset.roles.auxiliaries,
                            *dataset.roles.external_inputs,
                            *dataset.roles.fixed_covariates,
                        }
                    )
                ),
                timeout_seconds=args.llm_timeout_seconds,
                max_attempts=args.llm_max_attempts,
                max_output_tokens=args.llm_max_output_tokens,
                vllm_base_url=args.vllm_base_url,
                vllm_reasoning_effort=VLLMReasoningEffort(
                    args.vllm_reasoning_effort
                ),
                vllm_temperature=args.vllm_temperature,
                vllm_seed=args.seed,
                cache_only=args.llm_cache_only,
            )
        )
        if args.development_only:
            result = run_d3_native_no_tools_development(
                config,
                dataset,
                context,
                task_prompt=prompt,
                work_directory=output,
                llm_client=client,
            )
        else:
            result = run_d3_native_no_tools(
                config,
                dataset,
                lambda: loader.load_test(data_config),
                context,
                task_prompt=prompt,
                work_directory=output,
                llm_client=client,
            )
    else:
        client = None
        if args.method == "llm_feature_sindy":
            if not args.model:
                parser.error("--model is required for llm_feature_sindy")
            provider, model = _parse_model(args.model)
            cache_directory = args.llm_cache_root or output / "llm_cache"
            client = create_llm_client(
                LLMConfig(
                    provider=provider,
                    model=model,
                    cache_directory=cache_directory,
                    log_path=output / "llm_events.jsonl",
                    proposal_target_channels=dataset.roles.targets,
                    proposal_protected_parameter_names=tuple(
                        sorted(
                            {
                                *dataset.roles.targets,
                                *dataset.roles.auxiliaries,
                                *dataset.roles.external_inputs,
                                *dataset.roles.fixed_covariates,
                            }
                        )
                    ),
                    timeout_seconds=args.llm_timeout_seconds,
                    max_attempts=args.llm_max_attempts,
                    max_output_tokens=args.llm_max_output_tokens,
                    vllm_base_url=args.vllm_base_url,
                    vllm_reasoning_effort=VLLMReasoningEffort(
                        args.vllm_reasoning_effort
                    ),
                    vllm_temperature=args.vllm_temperature,
                    vllm_seed=args.seed,
                    cache_only=args.llm_cache_only,
                )
            )
        if args.development_only:
            result = run_baseline_development(
                config,
                dataset,
                context,
                llm_client=client,
                proposer_prompt=prompt,
                work_directory=None if args.rollout_seconds is None else output,
            )
        else:
            result = run_baseline(
                config,
                dataset,
                lambda: loader.load_test(data_config),
                context,
                llm_client=client,
                proposer_prompt=prompt,
            )
    return result


def _baseline_prompt_path(root: Path, spec: BenchmarkSpec, tier: str) -> Path:
    """Resolve prompts for both legacy tiered and Phase-B tidy layouts."""
    prompt_root = (root / spec.relative_root).resolve()
    if spec.data_layout == "legacy_split_files":
        prompt_root = (
            prompt_root / spec.tier_directory_template.format(tier=tier)
        ).resolve()
    if not prompt_root.is_relative_to(root):
        raise ValueError("benchmark prompt path escapes the public data root")
    prompt_path = prompt_root / "proposer_prompt.txt"
    if not prompt_path.is_file():
        raise FileNotFoundError(f"benchmark prompt is missing: {prompt_path}")
    return prompt_path


def _supervise(args: argparse.Namespace) -> None:
    """Run the worker in its own process group and enforce a hard deadline."""
    output = _output_directory(args)
    output.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        *sys.argv[1:],
        "--_worker",
    ]
    started = time.monotonic()
    process = subprocess.Popen(command, start_new_session=True)
    try:
        return_code = process.wait(timeout=args.wall_timeout_seconds)
    except subprocess.TimeoutExpired:
        _terminate_process_group(process)
        elapsed = time.monotonic() - started
        status = BaselineRunStatus(
            status="timed_out",
            elapsed_wall_seconds=elapsed,
            wall_timeout_seconds=args.wall_timeout_seconds,
            error="baseline wall-clock limit reached",
        )
        _write_status(output, status)
        print(json.dumps(status.model_dump(mode="json"), indent=2, sort_keys=True))
        raise SystemExit(124) from None
    except KeyboardInterrupt:
        _terminate_process_group(process)
        raise
    if return_code != 0:
        raise SystemExit(return_code)


def _terminate_process_group(process: subprocess.Popen) -> None:
    """Terminate the worker and descendants, including Julia child processes."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=10.0)
    except ProcessLookupError:
        return
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def _output_directory(args: argparse.Namespace) -> Path:
    return (
        args.output_root.resolve()
        / args.method
        / (f"{args.benchmark_id}_{args.tier}_seed{args.seed}")
    )


def _write_status(output: Path, status: BaselineRunStatus) -> None:
    destination = output / "run_status.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(status.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


if __name__ == "__main__":
    main()
