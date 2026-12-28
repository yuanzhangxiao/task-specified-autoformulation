"""Selection, final fitting, and exactly-once testing for baselines."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from itertools import product
from math import prod
from pathlib import Path

from autoformalism.baselines.core import (
    combine_development_splits,
    evaluate_equations,
    numeric_feature_names,
    persistence_metrics,
    regression_table,
    target_scales,
)
from autoformalism.baselines.models import (
    BaselineConfig,
    BaselineDevelopmentResult,
    BaselineResult,
)
from autoformalism.baselines.pysr import fit_pysr
from autoformalism.baselines.sindy import fit_sindy
from autoformalism.data import DatasetSplit, DevelopmentDataset, Trajectory
from autoformalism.expansion_baselines.processor import ProcessorLog
from autoformalism.expressions import (
    ModelValidationError,
    RuntimeExpressionError,
    ValidationContext,
)
from autoformalism.expressions.parser import baseline_parser
from autoformalism.llm import LLMClient


class _Record:
    """What a selection tried, with its processor time, for a cut at a budget."""

    def __init__(self, directory: Path) -> None:
        """A run that starts again starts its lists again."""
        self.directory = directory
        for name in ("processor.jsonl", "tried.jsonl"):
            (directory / name).unlink(missing_ok=True)
        self.clock = ProcessorLog(directory / "processor.jsonl")

    def tried(self, equations: Mapping[str, str], error: float | None, **what) -> None:
        """One model with its validation rollout error, None if a rollout failed."""
        self.clock.mark(stage="selection", **what)
        line = {**what, "equations": dict(equations), "validation_nmse": error}
        with (self.directory / "tried.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(line) + "\n")


def run_baseline(
    config: BaselineConfig,
    dataset: DevelopmentDataset,
    test_loader: Callable[[], DatasetSplit],
    context: ValidationContext,
    *,
    llm_client: LLMClient | None = None,
    proposer_prompt: str = "",
) -> BaselineResult:
    """Run one baseline without opening test until selection is frozen."""
    result = _run_baseline_selection(
        config,
        dataset,
        context,
        test_loader=test_loader,
        llm_client=llm_client,
        proposer_prompt=proposer_prompt,
    )
    assert isinstance(result, BaselineResult)
    return result


def run_baseline_development(
    config: BaselineConfig,
    dataset: DevelopmentDataset,
    context: ValidationContext,
    *,
    llm_client: LLMClient | None = None,
    proposer_prompt: str = "",
    work_directory: Path | None = None,
) -> BaselineDevelopmentResult:
    """Select a baseline using train/validation without loading sealed test.

    With ``work_directory`` the run logs its processor time there and every model
    that it tried, in ``processor.jsonl`` and ``tried.jsonl``. PySR keeps its files
    there too.
    """
    result = _run_baseline_selection(
        config,
        dataset,
        context,
        test_loader=None,
        llm_client=llm_client,
        proposer_prompt=proposer_prompt,
        record=None if work_directory is None else _Record(work_directory),
    )
    assert isinstance(result, BaselineDevelopmentResult)
    return result


def _run_baseline_selection(
    config: BaselineConfig,
    dataset: DevelopmentDataset,
    context: ValidationContext,
    *,
    test_loader: Callable[[], DatasetSplit] | None,
    llm_client: LLMClient | None,
    proposer_prompt: str,
    record: _Record | None = None,
) -> BaselineResult | BaselineDevelopmentResult:
    """Share leakage-safe selection between development and final evaluation."""
    scales = target_scales(dataset.train, context.targets)
    if config.method == "persistence":
        train_metrics = persistence_metrics(dataset.train, scales)
        validation_metrics = persistence_metrics(dataset.validation, scales)
        equations = {target: target for target in context.targets}
        if test_loader is None:
            return _development_result(
                config,
                dataset,
                equations,
                {},
                train_metrics.normalized_mse,
                validation_metrics.normalized_mse,
            )
        test_metrics = persistence_metrics(test_loader(), scales)
        return _result(
            config,
            dataset,
            equations,
            {},
            train_metrics.normalized_mse,
            validation_metrics.normalized_mse,
            test_metrics,
        )

    names = numeric_feature_names(dataset.train, context)
    extra_train: Mapping[str, Callable[[Trajectory, int], float]] = {}
    extra_validation: Mapping[str, Callable[[Trajectory, int], float]] = {}
    proposed_expressions: dict[str, str] = {}
    rejected_feature_count = 0
    if config.method == "llm_feature_sindy":
        if llm_client is None:
            raise ValueError("llm_feature_sindy requires one configured LLM client")
        proposed_expressions, rejected_feature_count = _propose_features(
            llm_client,
            proposer_prompt,
            context,
            names,
            feature_count=config.llm_feature_count,
        )
        extra_train = _feature_functions(proposed_expressions, context)
        extra_validation = extra_train

    x_train, y_train, expanded_names = regression_table(
        dataset.train, names, context.targets, extra_train
    )
    x_validation, _, _ = regression_table(
        dataset.validation, names, context.targets, extra_validation
    )
    del x_validation  # rollout MSE, not derivative loss, selects structures.
    equation_feature_names = tuple(
        (
            f"({proposed_expressions[name]})"
            if name in proposed_expressions
            else name
        )
        for name in expanded_names
    )

    if config.method in {"sindy", "llm_feature_sindy"}:
        selected_threshold, equations, train_mse, validation_mse = _select_sindy(
            config,
            dataset,
            context,
            scales,
            x_train,
            y_train,
            equation_feature_names,
            polynomial_feature_count=(
                len(names) if proposed_expressions else None
            ),
            record=record,
        )
        hyperparameters = {
            "threshold": selected_threshold,
            "proposed_feature_count": len(proposed_expressions),
            "rejected_proposed_feature_count": rejected_feature_count,
        }
        if test_loader is None:
            return _development_result(
                config,
                dataset,
                equations,
                hyperparameters,
                train_mse,
                validation_mse,
            )
        combined = combine_development_splits(dataset.train, dataset.validation)
        combined_extras = _feature_functions(proposed_expressions, context)
        x_combined, y_combined, combined_names = regression_table(
            combined, names, context.targets, combined_extras
        )
        combined_names = tuple(
            (
                f"({proposed_expressions[name]})"
                if name in proposed_expressions
                else name
            )
            for name in combined_names
        )
        equations = fit_sindy(
            x_combined,
            y_combined,
            combined_names,
            context.targets,
            threshold=selected_threshold,
            polynomial_feature_count=(
                len(names) if proposed_expressions else None
            ),
        ).equations
        test_metrics = evaluate_equations(
            equations,
            context,
            test_loader(),
            scales,
            identifier=f"{config.method}_test",
        )
        return _result(
            config,
            dataset,
            equations,
            hyperparameters,
            train_mse,
            validation_mse,
            test_metrics,
        )

    if config.method == "pysr":
        candidates, metadata = fit_pysr(
            x_train,
            y_train,
            expanded_names,
            context.targets,
            iterations=config.pysr_iterations,
            seed=config.seed,
            maximum_expression_size=config.maximum_expression_size,
            timeout_seconds=config.wall_timeout_seconds / len(context.targets),
            output_directory=None if record is None else record.directory / "pysr",
            clock=None if record is None else record.clock,
        )
        equations = _select_pysr(
            candidates,
            dataset,
            context,
            scales,
            rollout_seconds=config.rollout_seconds,
            record=record,
        )
        train_metrics = evaluate_equations(
            equations,
            context,
            dataset.train,
            scales,
            identifier="pysr_train",
            rollout_seconds=config.rollout_seconds,
        )
        validation_metrics = evaluate_equations(
            equations,
            context,
            dataset.validation,
            scales,
            identifier="pysr_validation",
            rollout_seconds=config.rollout_seconds,
        )
        hyperparameters = {
            "iterations": config.pysr_iterations,
            "metadata": str(metadata),
        }
        if test_loader is None:
            return _development_result(
                config,
                dataset,
                equations,
                hyperparameters,
                train_metrics.normalized_mse,
                validation_metrics.normalized_mse,
            )
        test_metrics = evaluate_equations(
            equations, context, test_loader(), scales, identifier="pysr_test"
        )
        return _result(
            config,
            dataset,
            equations,
            hyperparameters,
            train_metrics.normalized_mse,
            validation_metrics.normalized_mse,
            test_metrics,
        )
    raise ValueError(f"method {config.method} requires its dedicated adapter")


def _select_sindy(
    config,
    dataset,
    context,
    scales,
    x,
    y,
    names,
    *,
    polynomial_feature_count=None,
    record=None,
):
    outcomes = []
    failures = []
    for threshold in config.sindy_thresholds:
        fit = fit_sindy(
            x,
            y,
            names,
            context.targets,
            threshold=threshold,
            polynomial_feature_count=polynomial_feature_count,
        )
        try:
            train = evaluate_equations(
                fit.equations, context, dataset.train, scales,
                identifier=f"sindy_train_{threshold}",
                rollout_seconds=config.rollout_seconds,
            )
            validation = (
                train  # with a limit, one failure already decides
                if config.rollout_seconds is not None and train.failed_trajectories
                else evaluate_equations(
                    fit.equations, context, dataset.validation, scales,
                    identifier=f"sindy_validation_{threshold}",
                    rollout_seconds=config.rollout_seconds,
                )
            )
            if train.failed_trajectories or validation.failed_trajectories:
                failed = (*train.failed_trajectories, *validation.failed_trajectories)
                if record is not None:
                    record.tried(fit.equations, None, threshold=threshold)
                failures.append(
                    f"threshold {threshold}: rollout failed for "
                    + ", ".join(dict.fromkeys(failed))
                )
                continue
        except (
            ArithmeticError,
            ModelValidationError,
            RuntimeError,
            RuntimeExpressionError,
            TypeError,
            ValueError,
        ) as exc:
            if record is not None:
                record.tried(fit.equations, None, threshold=threshold)
            failures.append(f"threshold {threshold}: {type(exc).__name__}: {exc}")
            continue
        if record is not None:
            record.tried(
                fit.equations, validation.normalized_mse, threshold=threshold
            )
        outcomes.append((validation.normalized_mse, threshold, fit.equations,
                         train.normalized_mse))
    if not outcomes:
        raise ValueError(
            "no SINDy support passed safe validation rollout: "
            + "; ".join(failures)[-4000:]
        )
    validation_mse, threshold, equations, train_mse = min(
        outcomes, key=lambda item: (item[0], -item[1])
    )
    return threshold, equations, train_mse, validation_mse


def _select_pysr(
    candidates, dataset, context, scales, *, rollout_seconds=None, record=None
):
    """Select a bounded joint Pareto combination by validation rollout MSE."""
    missing = [target for target in context.targets if not candidates.get(target)]
    if missing:
        raise ValueError(f"PySR returned no candidates for targets: {missing}")
    candidate_lists = _bounded_pysr_candidate_lists(
        tuple(tuple(candidates[target]) for target in context.targets),
        maximum_joint_candidates=256,
    )
    outcomes = []
    for index, expressions in enumerate(product(*candidate_lists)):
        equations = dict(zip(context.targets, expressions, strict=True))
        try:
            metrics = evaluate_equations(
                equations,
                context,
                dataset.validation,
                scales,
                identifier=f"pysr_validation_{index}",
                rollout_seconds=rollout_seconds,
            )
        except (
            ArithmeticError,
            ModelValidationError,
            RuntimeError,
            RuntimeExpressionError,
            TypeError,
            ValueError,
        ):
            if record is not None:
                record.tried(equations, None, candidate=index)
            continue
        error = None if metrics.failed_trajectories else metrics.normalized_mse
        if record is not None:
            record.tried(equations, error, candidate=index)
        if error is not None:
            outcomes.append((error, expressions, equations))
    if not outcomes:
        raise ValueError("no PySR equation combination passed safe validation rollout")
    return min(outcomes, key=lambda item: (item[0], item[1]))[2]


def _bounded_pysr_candidate_lists(
    candidate_lists: tuple[tuple[str, ...], ...],
    *,
    maximum_joint_candidates: int,
) -> tuple[tuple[str, ...], ...]:
    """Bound a Cartesian Pareto search while retaining the full range."""
    unique = tuple(tuple(dict.fromkeys(items)) for items in candidate_lists)
    if not unique or any(not items for items in unique):
        raise ValueError("PySR candidate lists must be nonempty")
    if prod(len(items) for items in unique) <= maximum_joint_candidates:
        return unique
    per_target = max(
        1,
        int(maximum_joint_candidates ** (1.0 / len(unique))),
    )
    bounded = tuple(_evenly_spaced_candidates(items, per_target) for items in unique)
    if prod(len(items) for items in bounded) > maximum_joint_candidates:
        raise RuntimeError("bounded PySR candidate search exceeds its declared cap")
    return bounded


def _evenly_spaced_candidates(
    candidates: tuple[str, ...],
    limit: int,
) -> tuple[str, ...]:
    """Retain endpoints and evenly spaced points from one ordered Pareto front."""
    if len(candidates) <= limit:
        return candidates
    if limit == 1:
        return (candidates[-1],)
    indices = tuple(
        round(index * (len(candidates) - 1) / (limit - 1))
        for index in range(limit)
    )
    return tuple(candidates[index] for index in dict.fromkeys(indices))


def _propose_features(
    client: LLMClient,
    task_prompt: str,
    context: ValidationContext,
    numeric_names: tuple[str, ...],
    *,
    feature_count: int = 4,
) -> tuple[dict[str, str], int]:
    allowed = (*numeric_names, context.time_symbol)
    prompt = (
        f"{task_prompt}\n\nPropose one ProposerCandidateV2 using exactly the "
        f"observed target states {context.targets}, each with rhs `0`. Put 1 to "
        f"{feature_count} useful causal algebraic feature transformations in "
        "`algebraics`. Every "
        "feature must be independently computable directly from the allowed symbols; "
        "do not reference another proposed algebraic and do not copy a single input "
        "symbol unchanged. Declare "
        "no latent states and no parameters. Algebraic expressions may use only: "
        f"{', '.join(allowed)}. This is a single non-iterative feature-design call."
    )
    candidate = client.propose(
        system_prompt=prompt, user_prompt="Design features."
    ).parsed
    parser = baseline_parser()
    allowed_set = set(allowed)
    features: dict[str, str] = {}
    seen_expressions: set[str] = set()
    rejected = 0
    for process in candidate.processes:
        if len(features) == feature_count:
            # The call asked for at most this many; any more are not used.
            rejected += 1
            continue
        try:
            parsed = parser.parse(
                process.expression, location=f"feature:{process.name}"
            )
        except ModelValidationError:
            # LLM-designed features are optional.  Reject malformed features
            # individually and retain the ordinary SINDy library.
            rejected += 1
            continue
        canonical = "".join(process.expression.split())
        if (
            set(parsed.symbols) <= allowed_set
            and canonical not in allowed_set
            and canonical not in seen_expressions
        ):
            features[process.name] = process.expression
            seen_expressions.add(canonical)
        else:
            rejected += 1
    return features, rejected


def _feature_functions(expressions, context):
    from autoformalism.baselines.core import _channel_value
    from autoformalism.expressions.compiler import _evaluate

    parser = baseline_parser()
    parsed = {name: parser.parse(expr, location=f"feature:{name}")
              for name, expr in expressions.items()}
    def make_function(expression):
        def evaluate(trajectory, index):
            environment = {
                name: _channel_value(trajectory, name, index)
                for name in expression.symbols
                if name != context.time_symbol
            }
            environment[context.time_symbol] = float(trajectory.time[index])
            return float(_evaluate(expression, environment))
        return evaluate
    return {name: make_function(expression) for name, expression in parsed.items()}


def _result(config, dataset, equations, hyperparameters, train_mse,
            validation_mse, test_metrics):
    if test_metrics.failed_trajectories:
        failed = ", ".join(test_metrics.failed_trajectories)
        raise ValueError(f"final test rollout failed for {failed}")
    return BaselineResult(
        method=config.method,
        benchmark_id=dataset.benchmark_id,
        tier=dataset.tier,
        seed=config.seed,
        equations=dict(equations),
        selected_hyperparameters=dict(hyperparameters),
        training_normalized_mse=train_mse,
        validation_normalized_mse=validation_mse,
        test_normalized_mse=test_metrics.normalized_mse,
        test_per_target_normalized_mse=dict(test_metrics.per_target_normalized_mse),
    )


def _development_result(
    config,
    dataset,
    equations,
    hyperparameters,
    train_mse,
    validation_mse,
):
    """Build a train/validation artifact with an explicit no-test contract."""
    return BaselineDevelopmentResult(
        method=config.method,
        benchmark_id=dataset.benchmark_id,
        tier=dataset.tier,
        seed=config.seed,
        equations=dict(equations),
        selected_hyperparameters=dict(hyperparameters),
        training_normalized_mse=train_mse,
        validation_normalized_mse=validation_mse,
        test_data_opened=False,
    )
