# Correcting repeated timing errors while retaining successful interventions

20 December 2026 · Development experiment · [Construction study](PHASE_C_AUTOMATIC_GRAPH_PROTOCOL.md)

The method was developed while viewing the earlier development plots, the full training fit of one example and fitting attempts on its training trajectories. This includes observing its second local maximum, and trying several state, velocity and routing terms. These experiments informed the supplied mathematics. This protocol precedes evaluating the new method on omitted events. There is no independent estimate of generalization to a new benchmark.

## Decision and denominator

Run the same procedure on all 28 public packets, on the existing full fits, on each of their four disjoint whole-event omissions, and on each previous joint omission of a unique intervention and its controls. Use the final automatically prioritized numerical graph for each individual training subset. The main comparison keeps all 408 original requests with identical training normalizations. The separate full fits show explanation in sample. The joint omissions reveal what is left when an input never varied on the remaining events. No official validation or test trajectories participate.

* Keep the previous forecast if the edit is inapplicable, fails qualification or cannot be evaluated. Record sign or numerical failures. Return finite forecasts even with warnings. Keep scientific conclusions separate and leave previous assessments unchanged.
* Work only on interpreted differential outputs with the permitted paths. Require exactly one stimulus with at least three distinct one-sided excursions returning to baseline under equal other histories, grids and starts. Require two distinct designs with a missed, extra or shifted peak on the same output. Detect extrema in the direction of the largest observed excursion after onset. The threshold is the larger of 2% of the larger of observed range and training SD, and four times median absolute deviation of second differences. The timing window is the larger of two sampling intervals and 5% of the remaining horizon. These are descriptive engineering choices. Report sensitivity to 1%, 2% and 5% prominence.
* Require stable affine parent dynamics or additive square terms from a closed linear subsystem driven only by this stimulus and zero at the neutral schedule. This restriction provides the protection result below. Unsupported graph classes retain their current forecasts.
* Fit on a common regular grid. Scale time by the training duration, the forcing departure by the largest integrated training excursion per duration and outputs by their training SD. All new states start at zero. No fitted coefficient depends on event identity. The deployment simulation takes arbitrary increasing input knots and no target samples after the start.

## Graph operations

Let the original state be $x$, the edited stimulus be $u$, and all other forcing be $w$. Partition the original equations into a linear core and optional isolated input response. Simulate the core with $u$ at its baseline, keeping the measured starts and $w$. Add a new component $\delta$ driven only by $u$. The two experiments below use the original linear couplings within the added response. A graph search can transfer the observed targets in either direction.

1. Fit two or four parallel transients. Each passes through two storage states. A fitted power of the active fraction controls width, and cumulative input may change response speed and gain. Profile linear gains and optimize nonlinear parameters by bounded least squares.
2. For a pair of outputs, try both possible orders. Call the first $X$ and the second $Y$. Reconstruct the required source rate for $X$ by clamping the two measured excess signals in the linear core and propagating the reachable hidden links. Compare serial transport with one to four fast and one or two slow stages. Test a delayed level response plus a rising-rate response of $Y$, with and without a level squared and a level times rise term. Condition only for screening and initialization.
3. Fit the best conditional assignment of each order and link type by free rollout. Spend additional trials on the two best distinct transit orders allowing products. Try constant rates, rate modulation by stored mass, diversion between early and late routes controlled by a slow pool or the lagged level, and speed modulation by storage or level. When two slow stages are present, also try releasing a fraction after the first. Retain the opposing path in the original graph. Put the simulated expression for the first rate directly into the second equation. No derivative of an observed trajectory is supplied to a forecast.
4. Use at most 26 trials per repair, up to 60 nonlinear iterations per trial, with identical limits across tasks. The basic objective uses level and first-difference residuals with separate training scales. Some fits additionally align heights and local secants at training extrema. The secant has a regularized inverse-curvature weight. Locally a slope error $\epsilon$ displaces a simple extremum by approximately $-\epsilon / y''$. This approximation motivates the weight. The actual count and timing checks use the simulated curves.

### Exact protection

For a linear parent with additive isolated input response, the entire change between the edited model and the parent is a function of the single driver history and shared constants. Thus for any two events with the same driver, including a pair with different interventions on other inputs,

$$
\widehat x_i^{\,new}(t)-\widehat x_j^{\,new}(t)
=\widehat x_i^{\,old}(t)-\widehat x_j^{\,old}(t).
$$

This follows by subtracting the two solutions, since the same forcing change contributes the same zero-start response. It protects bad responses too. A nonadditive interaction with another input would invalidate this proof. Check sampled differences directly within $10^{-5}$ training SD, and compare two temporal resolutions within $10^{-4}$ SD. Sampled domain checks give no guarantee between readings.

## Selection

* The primary choice must reduce mean training loss with no target worse, reduce the number of failed peak checks with no target worse, retain every adequate and every resolved earlier training contrast, and satisfy sampled signs, resolution and exact protection checks. Record failures for each trial.
* Prefer the fewest remaining failures and then the most resolved contrasts. In this stratum compare event-mean training NMSE. Within a paired standard error favor fewer response states then fewer fitted constants. The standard error is a simplicity preference, without a sampling or independence claim.
* Keep comparisons dropping one protection, using only parallel responses, only coupled responses, no activation changes, or no local extremum loss. Every comparison falls back to the same incumbent. The subset comparisons reduce the search budget and are diagnostic. A future equal-cost ablation needs to reallocate unused trials.
* Lock decisions and new forecasts before omitted-event scoring. Preserve the previous report for every request and disclose unchanged or unsupported cases. Never use an omitted score to choose between fits.
