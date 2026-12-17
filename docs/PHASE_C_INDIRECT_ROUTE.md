# Can the delayed pathway carry the intervention response?

16 December 2026 · Orion · Training-only development review

**Follow-up.** The [response-area study](PHASE_C_RESPONSE_AREA.md) identified upstream compensation in both passing alternatives below. The current revision runtime also checks cumulative exposure and records a diagnostic for the delayed transfer. The table below reports the original criteria.

The revision runtime can remove a direct input to a measured stock and challenge the specified delayed pathway to carry the response. On T2-hard 01, **refitting disposal alone missed the glucose drop**. Changing the timing of administered insulin and refitting its two gains sufficed at one checkpoint. A joint refit improved waveform accuracy further. Both solutions overestimated the insulin response before the glucose minimum. Retain them for review.

[Paired trajectories](../output/orion-indirect-route-20261216/indirect-comparison.pdf) · [Absolute trajectories](../output/orion-indirect-route-20261216/absolute-comparison.pdf) · [Trajectory CSV](../output/orion-indirect-route-20261216/indirect-comparison.csv) · [Fitted models and checks](../output/orion-indirect-route-20261216/prompt/revisions/indirect/t2-hard-01.json)

## What triggers the revision

The public T2-hard task requires a delayed path from plasma insulin through the insulin-dependent contribution to disposal. It allows an unspecified internal representation. It does not explicitly prohibit a parallel direct term. Removing that term is a parsimony and mechanism check.

The rule follows a successful [shared-rate timing revision](PHASE_C_DECAY_REVISIONS.md). It uses the public removal role, its delayed-path binding, the restricted equations and fitted training comparisons. It requires two observed differential targets, a single exposed event and a matched control, a positive relaxation of the first target, a positive contribution to a hidden algebraic loss and a negative contribution of that loss to the second target. Removing the direct external input must leave the required path intact. Cutting the loss must disconnect both the input and the first target from the stock. Ambiguous signs, shared gains, feedback or another bypass leave the graph unchanged.

The [graph edit](../src/autoformalism/research/indirect_route.py) deletes the direct product, private coefficient and edge. The [search](../src/autoformalism/research/indirect_search.py) and [replay](../src/autoformalism/research/indirect_refit.py) use no benchmark label, channel name, event ID, validation data or LLM decision. The recognized family, parameter blocks, rate grid and thresholds are design choices. The repeated experiments on this pair are exploratory.

## What was fitted

The local experiment holds the public contract, initialization and training events fixed. Every alternative uses the same pruned graph. The results below are from the initial checkpoint. For two-start searches the table uses the first start. Both starts converged to the same displayed scores.

| Fit | Insulin waveform | Glucose waveform | Glucose error at 85 min | Glucose minimum | Train NMSE | Paired gates |
|---|---:|---:|---:|---:|---:|---|
| Earlier timing revision with direct input | 28.6% | 40.6% | 19.5% | 68 min | 0.078346 | Pass |
| Delete direct term | 28.6% | 44.5% | 43.5% | 72 min | 0.078330 | Fail |
| Refit disposal only | 28.6% | 43.6% | 42.7% | 73 min | 0.078410 | Fail |
| Refit disposal and receiving equation | 28.6% | 40.8% | 37.8% | 72 min | 0.078757 | Fail |
| Refit administered-insulin timing and gains only | 46.9% | 27.7% | 19.5% | 81 min | 0.078474 | Pass |
| Joint local refit | 38.8% | 25.7% | 20.0% | 77 min | 0.078814 | Pass at the boundary |

The observed glucose difference reached −1.347 mg/kg at minute 85. Waveform error is the relative Euclidean error of the response from minute 30 through minute 300. The paired criteria require at most 50% waveform error and 20% amplitude error at each observed absolute extremum. The minute-85 error for the joint fit was 19.99995%. Its own minimum was −1.119 at minute 77, and its value at minute 85 was −1.077. Aggregate NMSE measures absolute trajectories across all 16 events.

* **Timing only.** Evaluate nine input time constants at factors $2^{j/2}$, $j=-4,\dots,4$, around the earlier insulin-only timing optimum, subject to the existing time bounds. Solve constrained least squares for the two private input gains at each time. Only the factor of two passed here. All 15 untreated trajectories were unchanged. The previous restricted refit had held timing at the single-output optimum when solving the joint gain problem.
* **Disposal only.** Vary the memory rate, readout magnitude and loss multiplier. The broader downstream trial also adjusts private parameters of the receiving equation while fixing the loss multiplier to avoid an extra offset and scale ambiguity. Insulin stays fixed throughout both trials.
* **Joint.** Release the downstream trial coordinates and the input-specific gains and timing together. Try the first fitted grid solution when available, then the original pruned start with a twice-slower loss memory. Both local solves reached their retained endpoints. All 15 untreated glucose predictions changed within the registered limits. The largest relative increase was on `train_013`, from 0.00083104 to 0.00091415 glucose NMSE, at the 10% allowance including roundoff.

Each local start has a 120-evaluation budget. The loss balances standardized absolute trajectories and paired response errors. Each response is weighted 80% on the waveform and 20% at the observed extremum. In fixed-insulin probes the missing glucose response is a soft objective during search so the runtime can report a near miss. The final hard gates apply to every alternative. A previously protected contrast can already be at the optimizer's internal margin. Halving that internal reserve from $10^{-5}$ to $5\times10^{-6}$ of the squared error allowance prevents tiny frozen-coordinate differences from blocking search. Replay thresholds remain fixed.

All results are checked against each supplied ancestor, including overall, per-target and per-event limits, matched signs, adequate responses, reversals and public requirements. A passing review is recorded separately from the original numerical decision. There is no automatic promotion.

## Why glucose improves

Subtract the 90 g meal alone (`train_003`) from the same meal with added insulin (`train_015`). The initial readings and supplied baseline match. In the joint fit, all terms involving the meal alone cancel. With $u$ the administered rate difference, $q$ its filtered state, $A$ delayed action and $G$ plasma glucose mass, the remaining equations are approximately

$$
\begin{aligned}
\dot q &= u-q/11.35,\\
\Delta\dot I &= -0.01763\Delta I +7.688u-0.6813 q,\\
\Delta\dot A &= (\Delta I/102.247-\Delta A)/27.54,\\
\Delta U &= 2.407\Delta A,\\
\Delta\dot G &= -0.01350(\Delta G+23.031\Delta U).
\end{aligned}
$$

An increase in predicted insulin persists in delayed action, raises disposal and lowers glucose. The revised input response persists longer than in the earlier 6.75-minute timing fit. It keeps the insulin difference elevated for too long. Trapezoidal integration of the signed insulin difference from minute 30 through minute 85 gives 166.2 observed, 163.2 in the earlier fit, 271.4 when retiming alone, and 230.2 in the joint fit (pmol min/L). The joint fit therefore overstates this area by 38%. The larger insulin signal and increased readout gain together raise predicted incremental disposal over that interval from 3.55 to 5.03 mg/kg.

The runtime repeats each intervention on the same trajectory with only the input clamped. Zeroing the delayed readout gain eliminates the glucose response on both integration grids while leaving the insulin response unchanged. This supports mediation inside the fitted equations. T2-hard supplies no observations of total disposal. A negative difference in disposal means a lower rate relative to the comparison meal. All sampled absolute disposal values stayed positive for the two passing refits.

An independent matrix-exponential replay of the displayed subsystem using full-precision coefficients and the piecewise-linear administered input agreed with the joint and retimed RK4 responses to within $5\times10^{-9}$ in native units. The insulin area and matrix-exponential calculations were retrospective diagnostics and played no role in the search.

## Remaining limitations and next step

The [archive review](../output/orion-indirect-route-20261216/final/summary.json) screened ten parents, eleven earlier trials and five recoveries. Only the same T2-hard graph qualified at two checkpoints. The public-prompt run reproduced its initial-checkpoint trials exactly. The [recovered checkpoint](../output/orion-indirect-route-20261216/final/indirect/recovery-t2-hard-01.json) yielded no passing timing grid point and both joint starts stopped on line search. The successful coefficients from the initial checkpoint passed all three recovered-run references on [independent replay](../output/orion-indirect-route-20261216/cross-replay.json). The failure therefore reflects sensitivity to the search or its frozen coordinates. It does not prove that the pruned family is inadequate.

The response comparison has only one treated training event. It also hides a much larger common error. On the absolute meal-only curve, insulin peaks at minute 63 in these models and minute 101 in the observations. With added insulin, both new fits peak at 54 and observations at 101. Both revisions slightly worsen pooled NMSE. No model was promoted. Validation and test data stayed closed.

The next revision should check for upstream compensation before recommending a change downstream. Preserve the signed response area over an interval defined by the input onset and the downstream extremum, then test whether the delayed pathway can still reproduce the glucose response. Evaluate that rule on independent pairs before adding a new gate. Address the absolute meal response separately.

## Reproduction and handoff

Run the [candidate and archive commands](PHASE_C_DECAY_REVISIONS.md#reproduction) with a fresh `base`. They now include the indirect check by default for eligible timing trials. Rerunning identical commands resumes from sealed candidate receipts. The score file records `cases.<candidate>.timing_review.indirect`. Full model records are in `revisions/indirect/<candidate>.json` for fresh runs and `archive/indirect/<candidate>.json` for historical runs. Each record binds the preceding timing result. Use `result.edit.spec` with the chosen `result.trials[i].fit.parameters` for replay. The graph's default parameters represent the unrefitted deletion. Preserve the parent solver decision and `promoted=false`.

The retrospective comparison and plotting scripts are local [cross-check](../output/orion-indirect-route-20261216/cross.py), [plots](../output/orion-indirect-route-20261216/plot.py) and [linear verification](../output/orion-indirect-route-20261216/linear-replay.py) files. The development outputs are excluded from Git.
