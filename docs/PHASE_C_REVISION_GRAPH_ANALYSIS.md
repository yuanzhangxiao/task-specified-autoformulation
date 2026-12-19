# What can the existing fitter change independently?

[Combining graph and nonlinear bounds with the best available fit](PHASE_C_REFIT_OPPORTUNITY.md) shows when a narrow repair cannot win and why the broader refit can still matter.

[Dependency graph](PHASE_C_REVISION_PATHS.md) · [Protected fitting experiment](PHASE_C_ADAPTIVE_FITTING.md) · [Analysis code](../scripts/analyze_revision_graph.py) · [Training results](../output/orion-graph-capacity-20261218/summary.json)

The graph can answer two questions about an existing repair. Which outputs are guaranteed to stay fixed when we change a specified set of coefficients? How many discrepancies could we possibly correct **independently** by moving the coefficients? Neither question requires selecting a new model.

## A case where counting parameters gives the wrong intuition

The [adaptive T2-easy fit in fold 1](../output/orion-graph-capacity-20261218/adaptive/t2-easy/fold-1/analysis.json) has 31 coefficients and 31 distinct training readings flagged by the existing warning procedure. The apparent one-to-one correspondence breaks down because of where those coefficients enter the equations.

| Coefficients grouped by reachable outputs | Count | Glucose | Insulin | Disposal |
|---|---:|:---:|:---:|:---:|
| Can reach all three | 15 | ✓ | ✓ | ✓ |
| Can reach insulin and disposal | 11 | | ✓ | ✓ |
| Can reach disposal alone | 5 | | | ✓ |
| Flagged training readings | 31 | 5 | 24 | 2 |

**The 29 glucose and insulin readings share only 26 possible coefficient directions.** Allowing both disposal readings to move independently can add at most two more directions. The Jacobian of all 31 readings has rank at most 28, even if fitting can vary every coefficient.

The same graph gives an exact protection statement. With the equations, initialization rules, input schedules and other parameters fixed, moving the five disposal-only coefficients cannot propagate to glucose or insulin. This holds for finite changes wherever the trajectory remains uniquely defined. Conversely, every route from a coefficient to insulin also has a path to disposal. To change insulin while preserving glucose by construction, one could examine only the 11 middle coefficients. Disposal would still need checking. A reachable output may stay fixed through cancellation or an inactive pathway.

The distinction matters for interpreting optimization. Reallocating calls can change which parent reaches a response repair. Here it changed the selected parent and the flagged readings, while leaving this upper bound unchanged. It would be incorrect to infer that three individual readings must stay wrong. A common bias could disappear from all 31 readings after one parameter adjustment. Equally, the matching cannot guarantee any improvement. The actual discrepancy might point outside the directions available to the fitted equations.

## What the graph proves

Take the selected model in one fitting subset. Keep the existing warning locations fixed. Each unique triple of event, output and observed sample index supplies one scalar reading. Two feature labels at the same location refer to one reading. For reading \(r=(e,y,i)\), write

\[
 d_r(\theta) = \widehat y_e(t_i;\theta) - y_e(t_i).
\]

This analyzes the predicted **level at the recorded time**. It does not differentiate a moving peak index, warning threshold, solver stopping rule or the discrete choice of a model.

Build a bipartite graph between the readings and every declared scalar parameter. An edge means that a parameter can reach that output through the equations. Include all owners of shared gains. Propagate dependencies through the initial-state maps in their evaluation order, then through latent dynamics and algebraic equations, following feedback loops to closure. Use declared dependencies, including edges disabled at the fitted values. Otherwise, an apparently inactive gain could invalidate the bound as soon as it moved. Considering all parameters also keeps the bound conservative under restrictions on which ones may move.

For an output with no path from a changed coefficient, all equations and initial values in its upstream subsystem are unchanged. With the same external signals and a unique solution, that output is unchanged. Thus, wherever the derivative exists, any missing edge forces \(J_{rj}=0\) for \(J=\partial d/\partial\theta\). This argument concerns a fixed equation family. A structural edit may introduce new paths and requires a new graph.

Let \(R\) denote the rows. For any subset \(S\subseteq R\), let \(N(S)\) be its neighboring parameters. The rows in \(S\) have nonzeros only in those columns. The other rows add at most one rank each. Hence

\[
 \operatorname{rank}(J) \le |R|-|S|+|N(S)|.
\]

A maximum matching finds the tightest such bound available from this zero pattern. Each matched row uses a distinct parameter. The script starts from unmatched rows and follows row-to-parameter edges and then matched edges back to rows. Every reached parameter must be matched, since an unmatched one would give a path that increases the matching. Consequently the reached rows outnumber their neighbors by exactly the number of unmatched rows. This provides a checkable witness for the bound. Any larger matching would need more distinct neighbors than this set has. A matching is a combinatorial certificate only. Repeated coefficients, input schedules, saturation and cancellations can reduce numerical rank further.

The deficit bounds how many independent *local directions* are missing for arbitrary simultaneous corrections. It supplies no positive lower bound on attainable NMSE, no estimate of how many terms to add and no conclusion about global parameter identifiability.

## Results on the locked training decisions

| Selected fit with warnings | Distinct readings | Maximum matching | Deficit | Restricting subset |
|---|---:|---:|---:|---|
| T2 easy, full fit, both runs | 34 | 28 | 6 | 32 glucose and insulin readings, 26 coefficients |
| T2 easy, fold 1, control | 33 | 28 | 5 | 31 glucose and insulin readings, 26 coefficients |
| T2 easy, fold 1, adaptive | 31 | 28 | 3 | 29 glucose and insulin readings, 26 coefficients |
| CSTR hard, full fit, both runs | 4 | 4 | 0 | None from graph support |
| CSTR hard, folds 0, 1 and 2, both runs | 3, 3, 2 | 3, 3, 2 | 0 | None from graph support |

The [full T2-easy fit](../output/orion-graph-capacity-20261218/control/t2-easy/full/analysis.json) has only 31 coefficients for 34 warnings, suggesting a deficit of at least three by counting alone. Graph structure raises it to six. In [CSTR-hard](../output/orion-graph-capacity-20261218/control/cstr-hard/full/analysis.json), all 12 coefficients can reach the single output. Graph support alone cannot explain the remaining discrepancies. A numerical sensitivity check on the recorded rows could reveal additional dependencies in either case.

The audit covers all 25 decisions in each arm. Each arm has six warning decisions, eleven ordinary selections with no recurring warning rows in the decision, and eight abstentions with no model to analyze. The full fits and folds share training trajectories. These counts are descriptive. No validation, test or omitted-event scores enter this calculation, and no graph result feeds back into the pipeline.

## A lower bound for a particular refit

Suppose a step of the algorithm frees only a block \(B\) of coefficients. Let \(D(B)\) be the outputs downstream of any of those coefficients. Let \(E_y\) be the per-target training NMSE at the current fit, using the current fitting subset, fixed scales and the same numerical predictor throughout. The reported NMSE averages these contributions across the \(m\) outputs. For **any** feasible change in this block,

\[
 \mathrm{NMSE}(\theta'_B,\theta_{\bar B})
 \ \ge\ \frac{1}{m}\sum_{y\notin D(B)} E_y(\theta).
\]

Every term on the right is unchanged and the remaining terms are nonnegative. The right side is the best imaginable score if the refit makes every reachable output perfect. The same argument works with fixed nonnegative weights. Unlike the rank calculation, this statement covers finite changes. It becomes vacuous when all outputs are reachable. A refit that frees additional initial values or coefficients must expand the block and recompute the bound.

For example, the [adaptive T2-easy fold 1 replay](../output/orion-progress-20261218/correction-bounds/adaptive/t2-easy/fold-1/result.json) has target errors 0.007496 for glucose, 0.020914 for insulin and 0.008359 for disposal. Freeing only the five disposal coefficients leaves an overall floor of \((0.007496+0.020914)/3=0.009470\). Those two unchanged outputs already contribute 77.3% of the starting 0.012256. Even a perfect disposal fit could not halve the overall error in this step. The bound held on all 28 replayed changes below.

This gives a way to analyze the spending decision. A block whose floor exceeds the required error cannot achieve that threshold alone, however many calls it receives. The optimizer may still have separate goals such as mechanism compliance. [Astra's broader bounds](PHASE_C_NONLINEAR_BOUNDS.md) address other settings. Recovery remains unrestricted and this analysis introduces no additional skips.

## Does the available freedom help with the actual discrepancies?

The graph bounds what a fitter can achieve with a particular coefficient block. A second [numerical check](../scripts/check_graph_corrections.py) tests a proposed direction on the recorded errors. It reads the same 12 warning decisions after selection. It cannot revise a model, select a new winner or issue a forecast.

For a focus set of outputs, compare all free coefficients reaching them with the subset that cannot reach any other output. Use every distinct warning location in the focus set once, with errors in training standard deviations. Check the derivatives with two step sizes, two integration resolutions and one-sided comparisons. The script stops on unreliable derivatives or a measured dependency outside the graph. For each nonempty block \(B\), solve

\[
 \min_{\|\delta\|_2\le 0.1}\|d+J_B\delta\|_2^2.
\]

The coordinates scale each coefficient by the largest of its fitted magnitude, its starting magnitude and 0.01. The radius is inherited from the existing feature sensitivity check. Replay this single proposed step at both resolutions. Compare all training trajectories with the existing event, target, aggregate and response protections. There is no line search. The [replay records](../output/orion-progress-20261218/correction-bounds/summary.json) include each block's floor, the linear prediction and the actual change.

| Fit and focus | Coefficients | Flagged RMS before | Linear estimate | Replayed RMS | Overall training NMSE before → after |
|---|---:|---:|---:|---:|---:|
| T2 easy, adaptive fold 1, all 31 readings | 31 | 0.19219 | 0.16968 | 0.16916 | 0.01226 → 0.01486 |
| Same fit, two disposal readings | 31 | 0.02976 | <1e-10 | 0.0000148 | 0.01226 → 0.01321 |
| Same readings, disposal-only coefficients | 5 | 0.02976 | <1e-10 | <1e-10 | 0.01226 → 0.01801 |
| CSTR hard, full, all four readings | 12 | 0.09057 | 0.06365 | 0.06713 | 0.00654 → 0.02252 |

In the disposal-only replay, **every glucose and insulin prediction stayed fixed**. Disposal at other times deteriorated. Allowing all 31 coefficients changed other outputs by up to 0.059 training standard deviations. The same graph distinction applies to every benchmark. Isolating an output does not isolate an event or time within it.

All 28 evaluated steps reduced their targeted RMS and all 28 failed at least one existing protection. The count includes repeated models in the two archived arms, with identical parameter sets within a focus evaluated only once per decision. Eight further single-output comparisons had no isolated coefficients. The repeated models and shared training events make the trials statistically dependent. The derivative checks cost 1,344 rollout evaluations in addition to replay. A different direction, a shorter step or a constrained refit could still pass. This result explains why the current algorithm checks the whole trajectory before retaining a correction.

## From an equation graph to an analysis of a revision procedure

The graph supplies three tests for the existing procedure.

1. **Scope.** For each attempted change, include every coefficient subsequently refitted. An error that has no incoming path from that set cannot change. A measured change outside that scope signals an incomplete graph, a changed initializer, a changed external signal or a numerical discrepancy.
2. **Capacity.** For any proposed block, restrict the matching to that block. A small matching bounds the number of independently adjustable readings. Adding more optimizer calls cannot raise this bound for the same graph. A new term can increase the bound only if it gives access to additional independent directions. Numerical dependence can keep the actual rank smaller.
3. **Tradeoffs.** For a proposed change, compare its predicted and replayed gains on the target rows with its effects on protected rows. The results above distinguish an inability to adjust a target from an adjustment rejected for collateral errors. The latter is direct evidence about the algorithm's acceptance decision.

For example, let \(A\) be the sensitivity of quantities to preserve *exactly* and let \(N\) have orthonormal columns spanning its null space. Then \(J_B N\) describes the available first-order changes while keeping those quantities fixed to first order. The component of \(d\) perpendicular to its column space cannot be removed in that linear problem. This is a way to analyze a particular protection requirement when cancellation is possible. The actual pipeline allows inequalities and checks nonlinear trajectories. The table uses the unconstrained local step and the real replay guards, without imposing this stronger equality assumption.

## Reproduce or resume

Run from the checkout with the archived paired training directory. The reader verifies both decision locks, fitting complements and selected models. It uses only training records. The output contains the row order, parameter reachability, a maximum matching and its restricting rows and columns for each selected model.

```bash
PYTHONPATH=src:. .venv/bin/python -m scripts.analyze_revision_graph \
  --root output/orion-adaptive-20261218/training \
  --out output/orion-graph-capacity-20261218

PYTHONPATH=src:. .venv/bin/python -m scripts.check_graph_corrections \
  --root output/orion-adaptive-20261218/training \
  --structural output/orion-graph-capacity-20261218 \
  --out output/orion-progress-20261218/correction-bounds
```
