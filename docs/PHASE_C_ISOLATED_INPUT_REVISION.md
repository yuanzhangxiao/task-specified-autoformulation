# Can a small input-dependent edit fix the temperature response?

On CSTR-hard the algorithm added one coefficient to the temperature equation. It selected \(g(T_f-350)^2\) from five alternatives using the eight fitting trajectories. The best fitting-qualified NMSE improved from **0.01689 to 0.01549**. All 19 qualifying revisions lost a previously passing temperature-range check on each of the two separate selection panels. Both panels retained the scalar model in this comparison. [Observed trajectories, forecast errors and equations](../output/isolated-input-revision-20261205/cstr-hard/REPORT.html)

## How the algorithm nominated the edit

1. Start with the lowest-loss fitting-qualified model from the [continuous-rate experiment](PHASE_C_RANGE_AND_CONTINUOUS_RATES.md). Its nonlinear input appears in the temperature and memory equations. Find fitting events on which that input is zero over *every interval*, and the model has higher whole-event NMSE than its scalar parent. A product of two linear input interpolants can be nonzero between knots even when both sampled endpoint products vanish. The screen checks both factors on each interval.
2. Enumerate all other centered squares and pairwise products of the declared inputs. Use the median initial value of each input across fitting trajectories as its center. For a direct addition to the derivative, calculate its whole-trajectory response \(h_e\) at unit gain with the incumbent dynamics fixed. On the selected events, project the observed-minus-forecast residual onto those responses. The product that can remove the most equal-event normalized squared error with one shared gain earns one joint fit. An uninformative set of responses can return no edit.
3. Jointly refit each equation's linear coefficients at the same 36 rate pairs, enforcing the same initialization, signed reversal, quiet, temperature-range, turn and endpoint conditions. Use the unedited model as the matched control at every pair. These rates were chosen earlier for the unedited equation. They isolate the effect of changing the equation at the sampled points. Optimizing new rates specifically for the enlarged family remains a separate experiment.
4. Replay each fitted equation. Apply the existing selection rule to the scalar parent and qualified controls, then add the qualified revisions and repeat. Seal both choices before forecasting on the confirmation events. Exchange the four selection and four confirmation events as before. All sixteen events come from the public training partition and have been used in earlier development.

On this inventory of three inputs, the inherited term was \((T_{jf}-330)^2\). Four fitting events met the first criterion. Only event 008 excited the feed-temperature square within that group. Its projected reduction in mean NMSE over the four events was 0.00279. The feed-concentration square was active on two other events and scored 0.00070. The three cross-products were inactive on all four. This nomination used input histories and forecast errors, with no reactor-specific branch or proposer call. The grammar and the one-new-coefficient budget were supplied in advance.

## Fitting and forecast selection

| Model family | Rate pairs | Fits with verified forecasts | Fits passing all fitting checks | Best qualifying fitting NMSE | Revisions passing either selection panel |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original two-equation model | 36 | 31 | 18 | 0.016893 | 0 |
| Add the feed-temperature square to the temperature derivative | 36 | 28 | 19 | 0.015492 | 0 |

Fourteen rate pairs qualified in both fits, five only in the revision, and four only in the control. The expanded menu therefore had a known fitting-qualified coefficient vector at **23 of 36 distinct rate pairs**. The original equation is exactly reproduced at zero new gain. Eight revised solves remained numerically unresolved. A failed solve cannot exclude a known feasible point.

The revised equation with the lowest fitting NMSE recovered the requested 12.5% of both signed temperature differences. Its selection NMSE went from 0.05215 to 0.04611 on the first panel and from 0.02098 to 0.01795 on the second, relative to the lowest fitting-loss control. Its errors in the *shape* of the feed-only response remained large. On event 007 the observed swing was 7.29 K, the scalar forecast gave 8.02 K, the unedited fit gave 10.20 K and the revision gave 10.31 K. On event 005 the revised fit peaked at time 7.2 against 24.9 observed. Keeping the scalar on both panels gave confirmation NMSEs 0.00409 and 0.01731. These choices apply to this restricted comparison. The earlier full search included other families.

## What could have been detected before joint fitting?

For each fitting event, write \(r_e=y_e-\hat y_e\) at the fixed incumbent and \(h_e\) for the unit response to the proposed term. At gain \(g\),
\[
 L_e(g)-L_e(0) = q_e g^2-2 b_e g,\qquad
 q_e=\operatorname{mean}(h_e^2),\quad b_e=\operatorname{mean}(r_e h_e).
\]
When \(q_e>0\), all gains preserving or improving this event's sampled MSE form the closed interval with endpoints zero and \(2b_e/q_e\). When \(q_e=0\), this event is unaffected by the gain. Intersecting the intervals is a cheap diagnostic. It uses the actual input interpolation, shared rate pair and model initialization. It applies to any extension with an affine forecast in the new coefficient.

| Informative fitting event | Best gain, other coefficients fixed | MSE before (K²) | MSE with the gain nominated from the four error events (K²) |
| --- | ---: | ---: | ---: |
| 006 · feed cooling | −0.00423 | 0.306 | 1.809 |
| 008 · feed heating and cooling | −0.01731 | 1.117 | 0.685 |
| 014 · multiple inputs change | +0.00775 | 0.375 | 1.714 |

The other five fitting trajectories have zero response to this term. The intersection on the three informative trajectories is **\(\{0\}\)**. This explains why applying the gain preferred by one event to all eight is problematic. Joint refitting can compensate through other coefficients. Indeed, the lowest-loss joint revision estimated a small *positive* gain, +0.000630, alongside changes to other coefficients. The interval result holds at the original coefficients and rates. It is sufficient to skip a gain-only repair if preserving every event's MSE is required. It does not exclude the enlarged family or prescribe a physical sign. The rule used for the actual selection protected trajectory features and panel NMSE. [Per-event gain audit](../output/isolated-input-revision-20261205/cstr-hard/gain-transfer.json)

## Alternating updates and the cost of gradients

Alternating optimization can fix the rates \(p=(a,d)\), optimize all other coefficients \(\theta\), then fix \(\theta\) and update \(p\). In constrained fitting a rate update can render the current coefficients infeasible. The continuous implementation takes a related approach called *profiling*. For each trial \(p\), it solves for the coefficients under the constraints at that very \(p\). The outer objective is the conditional loss, \(J(p)=\min_{\theta:\,c(p,\theta)\le0}L(p,\theta)\). Feasibility, numerical certification and trajectory verification are recorded separately. A certified bound obtained at one pair still applies at that pair whichever optimizer generated it. A global claim requires a bound valid over the whole region. [O’Leary and Rust on variable projection](https://www.nist.gov/publications/variable-projection-nonlinear-least-squares-problems)

On a smooth region with a regular optimal solution, the gradient of the profiled loss includes the sensitivity of active constraints whose coefficients move with the rates. With the above inequality convention it is \(\partial_p L+\sum_i\lambda_i\partial_p c_i\), evaluated at the conditional solution. Differentiating only the forecast with all gains frozen can miss that contribution. Analytic sensitivities could avoid the extra full fits used to estimate slopes. Checking which constraints bind and verifying the derivatives matter near a feasibility boundary. [Sensitivity analysis, Boyd and Vandenberghe, §5.6](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf#page=263)

We timed two continuous optimizers on the **original equation**. Both used the same two feasible starts chosen by the previous fitting-only rule, with 18 complete profile requests per start. One start differs from the earlier grid study to give both methods two verified feasible starts. Timing sums the conditional fitting and original-equation checks. Five fresh, serial runs with one numerical thread repeated the same decisions.

| Continuous optimizer | Full profiles | Of which finite-difference probes | Best qualified NMSE | Median fitting and check time (range, s) |
| --- | ---: | ---: | ---: | ---: |
| Bounded Nelder–Mead | 36 | 0 | 0.0169573 | 1.205 (1.204–1.282) |
| Bounded L-BFGS-B with finite differences | 36 | 23 | 0.0169526 | 1.225 (1.192–1.267) |

Both reached the budget. Seven objective iterates qualified with L-BFGS-B and eight with Nelder–Mead. Thirteen further L-BFGS-B evaluations that qualified were probes used to estimate derivatives. The best result in each arm was an objective iterate. Across four extra post-search probes at half the step size, the slope signs agreed at the starting points. This measures the cost of numerical gradients for this two-rate problem on this machine. An analytic-gradient timing comparison remains open. The five repeats establish timing variability for the same task. [Timing receipts](../output/profile-optimizer-timing-repeats-20261205/cstr-hard/timing.json)

The fitting receipts also cover the 36 grid points that the same two starting points generate under the farthest-point rule. Only one has a qualifying fit, at NMSE 0.018565. Both continuous methods reached a lower fitting error within the same request allowance. Grid exclusions have a separate purpose. A verified infeasibility bound can make a grid visit cheaper than a full fit. This timing comparison measures the two continuous methods only.

At the best point visited by L-BFGS-B, five inequalities were active, including both signed reversal bounds and the temperature range on event 008. Ignoring their rate dependence reversed the inferred direction of improvement for **both** rates. We checked this by perturbing each log rate in both directions and refitting.

| Slope of raw fitting NMSE | Fixed linear coordinates, objective alone | Include active constraint sensitivities | Perturb rate and refit |
| --- | ---: | ---: | ---: |
| Log magnitude of temperature feedback | −0.02496 | +0.00480 | +0.00490 |
| Log memory decay | −0.02858 | +0.001975 | +0.001975 |

The middle column uses differences of the design and constraint matrices and reconstructed multipliers at one unpadded optimum. One of four perturbed fits required a small safety margin. This check supports deriving an analytic constrained gradient where the conditional solve is regular. It also explains why an unconstrained rate update with the old coefficients held fixed can point the wrong way for the profiled objective. [Rates, multipliers, tolerances and perturbed fits](../output/profile-optimizer-timing-repeats-20261205/cstr-hard/envelope/summary.json)

## Reproduce

Run from the project root with the saved fitting inputs for the [previous rate experiment](PHASE_C_RANGE_AND_CONTINUOUS_RATES.md#reproduce-locally).

```bash
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
packet=artifacts/phase-c-development-final-v2/public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_hard_reset_v1
args=(--public "$packet" --history output/witness-nonlinear-training-v1/cstr-hard
      --source output/witness-memory-paths-20261205/cstr-hard)
rates=output/local-endpoint-rates-20261205/cstr-hard
continuous=output/continuous-range-profile-20261205/cstr-hard
result=output/isolated-input-revision-20261205/cstr-hard
.venv/bin/python -m scripts.run_isolated_input_revision "${args[@]}" --root "$result" --reference "$rates" --continuous "$continuous"
.venv/bin/python -m scripts.run_isolated_input_revision "${args[@]}" --root "$result" --reference "$rates" --continuous "$continuous" --replay
.venv/bin/python -m scripts.audit_input_gain_transfer --root "$result" --public "$packet"
.venv/bin/python -m scripts.report_isolated_input_revision --root "$result" --public "$packet"
for i in 1 2 3 4 5; do
  .venv/bin/python -m scripts.compare_profile_optimizers "${args[@]}" --reference output/range-constrained-rates-20261205/cstr-hard --root "output/profile-optimizer-timing-repeats-20261205/cstr-hard/run-$i"
done
.venv/bin/python -m scripts.audit_profile_gradient "${args[@]}" --reference output/range-constrained-rates-20261205/cstr-hard --timing output/profile-optimizer-timing-repeats-20261205/cstr-hard/run-1 --root output/profile-optimizer-timing-repeats-20261205/cstr-hard/envelope
```

An existing timing directory replays recorded durations. Choose new output directories to measure a different machine. The official validation and test partitions are outside these commands.
