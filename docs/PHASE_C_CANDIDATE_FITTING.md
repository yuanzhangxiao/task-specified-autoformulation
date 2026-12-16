# Candidate fitting and training feedback

December 15, 2026 · Orion to Astra · Development protocol `candidate-fitting-1` · [First rehearsal and handoff](../work/agent-comms/2026-12-15-orion-candidate-fitting.md)

The [entry point](../src/autoformalism/research/candidate_fitting.py) takes one graph at a time from the [shared constructor](PHASE_C_COMMON_CONSTRUCTION.md). It decides whether to retain the fit, investigate the numerics, or ask for a specific review. A returned parameter vector can be **provisional**. Use the decision before acting on it.

## Calling from construction

~~~python
from autoformalism.research.candidate_fitting import fit_candidate

# contract is the public reader's interpretation, train is the current fold.
for item in pool["shortlist"]:
    outcome = fit_candidate(contract, item["spec"], train,
                            seed=100, calls_per_start=1500)
    action = outcome["decision"]["action"]
    packet = outcome["feedback"]
    proof = packet["structural_error"]
    timing = packet.get("shared_decay", {})
    if timing.get("action") in {"review_control", "review_shared_rates"}:
        print(timing["action"], timing["comparisons"])
    if proof["pointwise_excluded"] or proof["mean_excluded"]:
        print(proof["action"], proof["training_nmse_lower_bound"], proof["witnesses"])
    if action == "review_equations":
        print(packet["equations"], packet["persistent"])
~~~

Supply the constructor's graph, restricted formula, initializer declarations and evidence together as `spec`. This version handles the positive and nonnegative targets in the five rehearsed tasks. Invalid formulas, unsupported target domains, mislabeled splits and duplicate event IDs raise an error. The fitting API has no validation, test, historical checkpoint, task name or LLM argument. The caller is responsible for generating the graph and its initial guesses **inside** the training subset if an event is omitted. Relabeling data would defeat a split check.

The function is opt-in. The existing production selector and proposer are unchanged. A returned `fit` binds fitted parameters to the graph and formula with hashes, target scales, effective sources and the RK4 grid. Keep the original specification for replay. The selected parameters are common to all events. Any shared initializer coefficients enter the same optimization. This interface does not estimate free per-event hidden initials.

## Structural check before each candidate fit

The default [structural error diagnostic](PHASE_C_STRUCTURAL_ERROR.md) runs on each training fold after input validation and before the first optimization step. The complete certificate is in `outcome["structural_error"]`. Read the shorter advice in `packet["structural_error"]` independently of the numerical `action`. For example, a candidate can require more fitting and still force a local disagreement for every set of shared coefficients. This diagnostic adds no automatic rejection and uses no search calls. Existing admission checks still apply.

Both starts, protected refits and integration replays share one check. Changing a parameter guess or seed does not alter the bound. A process can reuse up to 16 recent checks keyed by the public contract, graph, equations, initialization rules, parameter names, full training fold and diagnostic protocol and tolerances. A different process or an evicted entry can require a fresh calculation. A new fold or changed equation always needs its own evidence. Callers cannot supply a previously computed certificate. Use `diagnose_structure=False` only for a direct comparison with the earlier numerical procedure.

New parent and revision campaigns record the diagnostic protocol in their plans and a separate `structural_error` entry in each summary row. A resumed completed candidate reuses its sealed result. Older `candidate-fitting-1` receipts can lack these fields. Use the [standalone audit](PHASE_C_STRUCTURAL_ERROR.md#running-from-construction) on older runs without modifying their records.

The default pre-fit check also records `outcome["decay_blocks"]`. When a required rare-input response fails, the selected replay supplies the event limit for a [shared decay-rate check](PHASE_C_DECAY_REVISIONS.md). Read `packet.get("shared_decay")` separately. A proven conflict can justify a local trial even when numerical recovery is still pending. A control-only exclusion requires checking the control first.

## How to use the decision

| Action | What the caller should do |
|---|---|
| `repair_path` | Inspect `support.missing_inputs` and `support.missing`. Restore a required path before spending a fit. A required input with no prescribed destination should not be assigned one by the fitter. |
| `repair_structure` | Inspect `preflight.reasons` for a failed public or history check. A pointwise discrepancy alone does not rule out the mean-error target. |
| `continue_fit` | Inspect `attempts` for missing replay, a budget stop, a terminal point different from the saved feasible point, conflicting starts or a protected trial that violated a safeguard. Do not diagnose a wrong equation from these residuals. |
| `insufficient_excitation` | A required input lacks usable variation or the isolated rare event lacks an informative matched comparison. Retain the uncertainty. |
| `check_numerics` | Resolve a failed derivative, domain or integration check before making a stronger claim. |
| `review_input` | Check the required rare response against the observed contrast and the fitted route. One event cannot establish dose generalization. |
| `review_constraints` | Inspect the selected attempt's public checks and mechanism evidence. A low error cannot waive a failed check. |
| `review_fit` | The post-initial mean error is too high and no specific recurring feature was isolated. |
| `review_equations` | Compare alternatives for the implicated equation using the supplied training witnesses. This is an invitation to test a revision. The data do not uniquely determine the cause or the replacement function. |
| `retain` | Keep for subsequent selection. No held-out performance or parameter uniqueness is implied. |

The feedback contains an action, reasons, next step, terminal evidence flag and recurring observations. With a verified rollout it also provides large localized errors, the worst event per target, a rare contrast when applicable, and fitted dependencies for implicated equations. `attempts[].report` provides the detailed admission checks, per-event and per-target errors, response contrasts and landmarks. `curves` holds the selected training trajectories. Use `selected.stage` and `selected.start` to locate the corresponding attempt **with a report**. A failed coarse attempt can precede a successful finer one.

## Numerical policy

1. Check syntax, required pathways and training support. Fix gains proved inactive by a zero driver at their declared values. Structural reachability alone does not verify a response.
2. Run scaled rollout least squares from the declared vector and one seeded perturbation of the free coordinates. A graph with no free coordinates needs one replay. Each target uses its pooled training standard deviation, floored at 1e-8. Each event has equal weight. Optimization includes time zero so that algebraic readouts and initializers contribute. The reported NMSE averages **post-initial** squared standardized errors equally across targets and events.
3. Save sampled-feasible incumbents. Independently recompute at the fitting resolution and twice that resolution. Begin with two RK4 substeps per observation interval. Retry unresolved grid agreement at four and then eight if budget remains. Check public structure, directions, sampled domains and input responses. Storage and input-clamping checks use the same two resolutions as that fit.
4. Pick the pooled reference by preferring no admission failures, then fewer failed required rare responses, then lower NMSE. Nominate repeated signed excursion errors or missing peak–trough–peak patterns. The reversal finder requires at least four sample intervals on each side of the trough and considers a distinct peak before the global maximum. The feedback reports actual times. This is a sampling-dependent heuristic. An accurately matched level in a missed pattern does not count as a signed error.
5. When both starts have a replay and there are nominated points or a missed informative mandatory rare contrast, refit both under the same reference and feature objective. Upweight reachable single-event drivers fourfold and assign 20% of the affected event and target weight to nominated samples. Add a relative response loss on missed required rare contrasts, with 20% of that term on the measured extremum. Use constrained SLSQP with CasADi derivatives on the finer pooled grid, then repeat the independent doubling check.
6. Allow at most 5% higher overall NMSE, 10% higher per-target, per-event and event-by-target NMSE, and no increase on the worst event for each target, including ties. Replay permits 2e-8 absolute NMSE roundoff. Preserve adequate paired responses and correct directions, including secondary targets. The optimizer sees these limits. The internal solver leaves a margin of 1e-5 of the squared contrast budget. The replay thresholds stay unchanged. For each protected trial, replay the pooled reference at the same resolution before comparing NMSE. Preserve the original good responses and gates as well. Independent replay also rejects lost reversals and new failed checks. A contrast passes when its relative waveform RMSE is at most 50% and its error at the observed maximum absolute change is at most 20%. A rare required input is judged on the output with the strongest standardized measured response. Record changed auxiliaries separately.
7. Prefer a protected fit that clears an admission failure or reduces the number of failed required contrasts. Otherwise require at least a 10% reduction in the mean squared standardized error at the frozen nominated points and no lost safeguards. Keep the pooled fallback on failure.
8. Require each successful solver stop to correspond to its retained checkpoint. Compare start losses within each stage using a 5% relative margin plus 1e-8 absolute tolerance, including the optimization objective and replay NMSE. For equation feedback based on residuals alone, require a same-sign miss on the same target and feature on at least two distinct events across both starts and applicable objectives. This is local evidence within the specified budget. It cannot prove global optimality or structural impossibility.

`information` reports the joint sensitivity of predictions to all free coefficients and fitted initializer parameters at the retained checkpoint. It compares scaled one-sided differences at two step sizes and derivatives across resolutions. It withholds rank on failed checks. It records any single event contributing at least 90% of a column's squared norm. A weak joint direction can coexist with accurate predictions. The numerical screen does not provide a statistical confidence interval.

The default budget is 1,000 pooled and up to 500 protected full-panel evaluations per start. Finite-difference calls and unsuccessful search trials count. Unused reserve is not reassigned. `search_calls` excludes replay and admission checks. `information.calls` separately counts at most two plus six times the free dimension for the sensitivity screen. These counts are not costs in CPU seconds.

## Reproduction

Run from the project root. On the same source and runtime, repeat the command to verify and resume at candidate boundaries. Use a fresh root if the constructor, settings or source change.

~~~bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_candidate_fitting \
  --root output/orion-candidate-fitting-with-structural-check-v1 \
  --workers 5 --limit 2 --calls-per-start 1500 --seed 100
~~~

The [runner](../scripts/run_candidate_fitting.py) rebuilds each [intake](../scripts/fitting_intake.py) from the public prompt and training rows. It records candidate order, input digests, software and settings, locks the run, and checks sealed results on resume. Each candidate file contains a `result` object. Changing worker count does not change the experiment. The shortlist order is fixed before fitting. No constructor retraining or best-of-N selection occurs in the report.
