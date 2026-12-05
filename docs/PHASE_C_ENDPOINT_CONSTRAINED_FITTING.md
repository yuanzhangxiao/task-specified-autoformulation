# Protecting observed recovery during coefficient fitting

Enforcing two earlier successes inside coefficient fitting restored late recovery on six additional CSTR-hard fits. The strongest protected fit recovered **0.281% of the measured reversal**, up from **0.208%**. Both searches selected the same forecasts. An independent calculation then showed that just one of the 48 tested feature/rate combinations permits even 0.381% under the linear protections. [Trajectory report and fitted equations](../output/protected-endpoint-search-20261205/cstr-hard/REPORT.html)

## What changed in the fit

A terminal level and a late change are both linear functions of a predicted trajectory. At fixed rates the model used in this experiment has a prediction of the form \(\hat y_e(t)=b_e(t)+A_e(t)\theta\). The vector \(\theta\) contains the remaining shared coefficients. For each fitting event \(e\), the runtime takes the terminal and late-change checks the parent already passed and adds them directly to coefficient fitting:

\[
\begin{aligned}
|\hat y_e(t_1)-y_e(t_1)| &\le \epsilon_e,\\
|(\hat y_e(t_1)-\hat y_e(t_*))-(y_e(t_1)-y_e(t_*))|
 &\le \epsilon_e .
\end{aligned}
\]

Here \(t_1\) is the final time and \(t_*\) is the start of the existing late window. Each absolute-value bound gives two linear inequalities. If \(t_*\) lies between samples, the runtime interpolates at the same time and with the same weights as the original scoring function. It uses the existing tolerance, the greater of 20% of the event’s observed range and 10% of the fitting-panel standard deviation. It protects each applicable, previously passing check individually. On the eight CSTR fitting events with the observed reversal, this gave eight terminal-level checks and six late-change checks. It then verifies each fitted vector by forecasting the original ODE and scoring the whole trajectory, including peaks and troughs. [Existing shape definitions](../src/autoformalism/research/trajectory_shape_revision.py)

The constraints are applicable whenever the forecast is affine in the remaining coefficients, even if inputs enter through nonlinear functions. They do not depend on the reactor equations or names of the target and inputs. In this experiment the equation, candidate products, model size, initial conditions and rate grid were inherited from the earlier run. A fitted model in this family does not by itself identify the latent reactor chemistry. [Previous experiment and equations](PHASE_C_PROTECTED_REVERSAL_SEARCH.md)

## Matched comparison

Both searches use the same 18 reversal fractions, three input features, 16 rate pairs, training events, pre-fit exclusions, NMSE ceiling of 0.10, and final shape and selection rules. One search scores the endpoint requirements after fitting; its saved coefficients are replayed. The second search also imposes them while fitting. Comparing the two independent solutions at each combination measures the effect of the added constraints. A separate decision also retains any feasible incumbent so an unsuccessful numerical refit cannot erase an earlier success. This is a training-only comparison on a grid identified by the earlier experiment.

The recovery fraction is the smaller ratio of predicted to observed contrast at the two signed extrema of a weighted combination of four events. It is a measure of one small, intervention-dependent signal. The trajectory NMSE scores the full individual temperature curves. The search fits on eight training events, selects on four other training events and measures confirmation on four further training events. The two selection panels then swap roles with the fitted coefficients fixed. When the alternate eight-event fitting group supplies no reversal witness, the existing fallback forecast policy applies.

## CSTR-hard results

| Measure on the eight fitting events | Endpoint checks after fitting | Endpoint constraints during fitting |
|---|---:|---:|
| Matched feature, rate and fraction combinations | 864 | 864 |
| Pre-fit exclusions | 360 | 360 |
| Fits attempted at the original budget | 504 | 504 |
| Fits verified by original-equation replay | 183 | 38 |
| Verified fits with the correct reversal and every fitting protection | 9 | 16 |
| Largest verified fraction of both measured extrema | 0.20752% | 0.28076% |

All nine earlier signed survivors were retained. Six newly qualifying fits corrected an isolated late-change failure on event 014. The seventh produced a verified fit in a cell where the original solve was unresolved. The new optimizer independently reproduced all 28 earlier vectors that satisfied the new endpoint requirements. The treatment returned 464 numerical LP infeasibility statuses and two unresolved solves. A numerical infeasibility status alone does not prove that an equation family is excluded.

On event 014 the observed temperature rose **2.96527 K** between times 24 and 30. The accepted interval for the rise was **1.98243 to 3.94810 K**. At the same rates, input product and requested reversal of 0.24414%, the control predicted **1.67770 K** and the constrained fit predicted **1.98243 K**. It moved just inside the acceptance boundary, at a cost in fitting NMSE from 0.02716 to 0.02794. It passed every fitting protection and qualified on the swapped selection panel. Other candidates still ranked ahead of it.

The best protected fit used the product of feed temperature and jacket-feed temperature in both equations. At the positive and negative extrema it predicted **+0.003792 K and −0.000935 K** against **+1.35078 K and −0.33292 K** observed. Its fitting NMSE was 0.02907. At the next tested requirement of 0.31738%, none of the verified fits protected every earlier feature. For example, at the inherited rates, a model with jacket-feed temperature squared met its endpoint checks and missed the excursion and turn magnitude on event 008. At a different rate, a model reached 12.5% while protecting endpoints and keeping fitting NMSE at 0.02344, but it lost five excursion or turn checks across events 006 and 008. [Equations, matched recovery example and trajectories](../output/protected-endpoint-search-20261205/cstr-hard/REPORT.html)

The original selection panel retained the scalar model, with confirmation NMSE **0.00409**. Swapping panels increased the number of qualifying revisions from two to six. Both procedures selected the same revision and obtained **0.02810** on confirmation, compared with **0.01731** for the scalar parent. On the other fitting group both procedures used the same fallback; one rotation selected the memory model and one abstained. The combined menu with feasible archived controls also returned the same choices. Public validation and test events stayed sealed. The alien-device starting portfolio supplied no applicable model and consumed zero fits.

## What different coefficients could achieve at these rates

After sealing the forecast selections, an independent calculation maximized the smaller signed reversal fraction over the same coefficients subject to the fitting panel’s endpoint, quiet-event and previously required turn constraints. It relaxed the NMSE limit and the remaining nonlinear shape checks. Every qualifying model must satisfy these linear constraints. An upper bound from this larger set therefore applies to the full fitting problem at the same rates.

For each input feature and rate pair the calculation built inequalities \(Mv\le b\), with the last component of \(v\) the recovery fraction. A numerical linear program proposed constraints to combine. The audit checked nonnegative multipliers and exact cancellation of the coefficient columns in rational arithmetic on the tabulated design. A combination giving \(f\le B\) certifies an upper bound. A combination giving \(0\le B<0\) certifies infeasibility. This protects the interpretation of a failed optimization and makes clear which sampled response, rates and tolerances each result covers.

| Input feature entering both equations | Maximum allowed at the rates of the best protected fit | Upper bound at the slower tested decay with the same temperature feedback |
|---|---:|---:|
| Feed temperature squared | ≤0.310% | Positive reversal excluded |
| Jacket-feed temperature squared | ≤0.381% | ≤22.562% |
| Product of the two temperatures | ≤0.310% | Positive reversal excluded |

The other 14 rate pairs were infeasible for all three input features under the linear protections. Thus **50% is outside the entire tested grid**. For the best fitted cross-product model, the observed 0.281% can be compared directly with its 0.310% ceiling at the same rates. The 22.562% ceiling at the slower decay leaves room above the 12.5% fit there; that fit still missed five excursion or turn checks. Untested rates and different equation families remain open. [Fitting-only certificates](../output/protected-endpoint-search-20261205/cstr-hard/even/linear-ceiling/summary.json)

Applied retrospectively to the 504 attempted constrained fits, these certificates would exclude **465 additional fits**, leaving 39. The excluded set contained 464 fits reported infeasible and one unresolved solve. It contained zero verified models. The primary comparison actually attempted all 504 fits. The cost of constructing certificates must also be counted when comparing wall time. [Comparison against the actual fit receipts](../output/protected-endpoint-search-20261205/cstr-hard/even/linear-ceiling/matched-audit.json)

**Next decision.** Keep the scalar parent on the original split. To test whether this family can produce a materially larger reversal, examine feedback and decay between the tested rate pairs first. Apply the linear bounds before fitting and replay the surviving fits against the remaining excursion and turn checks. The bound over a finite grid cannot decide whether the equation family itself needs to change.

## Reproduce

From the project root with the [previous training receipts](PHASE_C_PROTECTED_REVERSAL_SEARCH.md#reproduce), run in Bash:

~~~bash
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
packet=artifacts/phase-c-development-final-v2/public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_hard_reset_v1
reference=output/witness-fraction-search-20261205/cstr-hard
result=output/protected-endpoint-search-20261205/cstr-hard
args=(--public "$packet" --root "$result" --history output/witness-nonlinear-training-v1/cstr-hard
      --source output/witness-memory-paths-20261205/cstr-hard --reference "$reference")
.venv/bin/python -m scripts.run_protected_endpoint_search "${args[@]}" --workers 4
.venv/bin/python -m scripts.run_protected_endpoint_search "${args[@]}" --replay
.venv/bin/python -m scripts.audit_endpoint_fraction_ceiling --public "$packet" \
  --history output/witness-nonlinear-training-v1/cstr-hard --source output/witness-memory-paths-20261205/cstr-hard \
  --root "$result/even/linear-ceiling" --matched-group "$result/even"
.venv/bin/python -m scripts.render_endpoint_search --public "$packet" --root "$result" --control "$reference"
~~~

The runner reconstructs the fitting-only roster, replays the archived controls, checkpoints each constrained fit, and seals the selection decisions before computing confirmation scores. [Matched experiment](../scripts/run_protected_endpoint_search.py) · [Constrained solver](../src/autoformalism/research/witness_endpoint_fit.py) · [Certificate calculation and replay](../scripts/audit_endpoint_fraction_ceiling.py)
