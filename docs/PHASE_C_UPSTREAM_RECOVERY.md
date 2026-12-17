# Recovering a delayed response from multiple upstream fits

[Training curves and swap diagnostic](../output/orion-upstream-recovery-20261216/upstream-recovery.pdf) · [Sampled contrasts](../output/orion-upstream-recovery-20261216/final-contrasts.csv) · [Run summary](../output/orion-upstream-recovery-20261216/final/summary.json)

## Why keep more than one fit?

Suppose a measured signal drives a second output through a delayed process. Several fitted equations for the signal can be adequate at the observed peak and have nearly equal integrals. A delay assigns different weights to early and late parts of the signal. The upstream fit with the smallest error in isolation can therefore make the downstream response harder to match.

The runtime retains several predictions of this signal, freezes each in turn and tests revisions of the receiving pathway. It requires a single complete model to pass all prior checks. It never combines the best scores of different models.

## Decision procedure

1. Identify a common training source, contract, fold and graph. Require identical formulas up to parameter values, including the initialization expressions and names of the parameters. Replay the actual fitted vectors with their own formula hashes. Every reference must use the same integration resolution. Split unrelated structures into separate comparisons.
2. For an ordinary settled fit, consider the selected vector and eligible terminal alternatives from pooled, protected or joint fitting. Keep the pre-recovery limits when applicable. For a [mediated fit](PHASE_C_RESPONSE_AREA.md), use the existing investigation decision. Replay two predefined arms. One keeps the upstream fit fixed while fitting the receiver. The other jointly adjusts the upstream and downstream responses under the original signed-area limit. Require two distinct starts per arm ending at their retained solutions. The signed predictions at the observed extrema, amplitude errors and waveform errors must agree to within $10^{-4}$ in relative units. Keep the first fit of each qualifying arm.
3. Find eligible [isolated transfers](PHASE_C_DELAYED_TRANSFER.md) and informative training contrasts. Require adequate upstream responses to all relevant pairs and a remaining receiver amplitude error. The implementation uses the graph, restricted equations and measurements. No benchmark identifiers, variable names, doses or event times enter the decision.
4. Screen losses that cannot change in a receiver-only edit. These include frozen-channel event caps, previously adequate pairs, directions and retained reversals. If $m$ targets are scored and only target $j$ can change, $\sum_{i\ne j}\mathrm{NMSE}_i/m$ is a lower bound on the overall error. Apply the same bound per event. For a protected mediated path, check the signed upstream area against every earlier limit on both grids. Keep every reference even when its own alternative is ruled out. An incompatibility here is evidence about a frozen fit, not an impossibility theorem for the equations.
5. Seal the branches before optimization. Skip exact duplicates. For each eligible branch test the conditional gain bound, the unchanged equation and the same topology-driven revision rules. Each option gets two starts and the existing budget. A third lag remains conditional on the two-stage evidence. Intersect the numerical caps and preserve the union of protected signs and accurate contrasts during search.
6. Reconstruct each nominated equation, replay its parameters and recompute the original tests, including exact preservation of the other measured trajectories, intervention cuts, public checks and prior response limits. Repeat all applicable area and route checks. A feasible intermediate provides a candidate for review. The separate terminal flags describe numerical convergence. No automatic promotion occurs.

### Controlled swap

The [compensating error diagnostic](PHASE_C_TRANSFER_COMPENSATION.md) uses these swaps to decide when to test a joint refit of the same equations.

For a family that passes on at least one branch, use the first start of each comparable branch when it reached its retained terminal solution. Trace the upstream equation's ancestors through both the differential equations and initialization rules. Exchange only parameters used exclusively inside this block. Recompute the full trajectories without retuning anything. Require exact reproduction of the donor's upstream predictions before reporting the receiver response. Shared parameters cannot be swapped. These calculations are diagnostic and do not add candidates to selection.

## Training example

The frozen archive contains 26 training records, including recovery attempts. One eligible graph emerged after shortcut removal. It is T2-hard 01. There were four upstream alternatives and five distinct earlier reports. Two alternatives from the recovery attempt had about 17.4% signed-area error. Neither could satisfy the other checkpoint's 1.7971% limit with the insulin trajectory fixed.

The remaining two fits had approximately 1.796% signed-area error over minutes 30–85. A retained the earlier insulin fit. B came from joint fitting. Both triggered the three-stage shared-rate revision independently. The input contrast compares a 90 g meal with added insulin against the same meal without added insulin, training event 015 minus 003. The observed glucose difference reached −1.3466 mg/kg at minute 85.

| First start on each admissible branch | A | B |
|---|---:|---:|
| Incoming training NMSE | 0.078757 | 0.078925 |
| Insulin error at observed peak | 14.62% | 19.99995% |
| Insulin waveform error | 28.56% | 38.18% |
| Glucose error at minute 85 with one lag | 37.76% | 31.73% |
| With two lags | 28.39% | 21.43% |
| With three tied lags | 22.96% | **15.60%** |
| Glucose waveform error with three lags | **32.63%** | 42.33% |
| Training NMSE with three lags | **0.078512** | 0.078658 |
| Three-stage starts satisfying all checks | 0/2 | **2/2** |

A is better by several criteria. Only B satisfies both the 20% extremum limit and 50% waveform limit for both measured channels while preserving all earlier safeguards. B is very close to the insulin threshold, and the glucose rebound is still too early and too large. This is a feasibility result under the frozen tolerances.

| Glucose error at minute 85 with the three-stage model | Insulin A | Insulin B |
|---|---:|---:|
| Glucose equations and coefficients from A | 22.96% | 15.88% |
| Glucose equations and coefficients from B | 22.80% | 15.60% |

The off-diagonal cells are swaps. Changing the insulin response alone moves the error by about seven percentage points in either direction. Changing the glucose block alone moves it by less than 0.3 percentage points. The difference is attributable to the upstream signal within these fitted models. One training intervention cannot identify the true latent physiology or establish performance on other schedules.

**Why do nearly equal integrals give different glucose predictions?** Fit B keeps the insulin difference elevated for several minutes after the observed peak. At minute 53 the insulin difference is 3.50 pmol/L in B, 1.05 in A and 1.19 in the observations. The three-stage delay gives this portion of the response considerable weight at minute 85. The later insulin undershoot offsets much of the extra area but arrives too late to cancel its effect on the glucose minimum.

For this linear example we can [separate the contributions by time](../output/orion-upstream-recovery-20261216/explain.py). With the downstream coefficients from B, replacing A's insulin by B's changes glucose at minute 85 by −0.0969 mg/kg. Contributions from minutes 30–44, 44–60 and 60–85 are +0.0256, −0.1301 and +0.0071 mg/kg. We propagate each window's contribution through the same three filters and glucose equation. These windows are retrospective and play no part in revision or acceptance. The improved glucose minimum partly compensates for an upstream error. It does not demonstrate that insulin dynamics were recovered more accurately.

The [independent calculation](../output/orion-upstream-recovery-20261216/verify.py) uses a continuous-time matrix exponential with piecewise-linear input for this linear contrast. It checks the one- and three-stage fits and both directions of the swap, including the second starts. Across 12 replays the largest absolute difference from numerical integration was below $3\times10^{-8}$ in the native units. This example-specific verification is separate from the general algorithm.

### Heating control

In a synthetic heating system with two power pulses, a 5% increase in coil efficiency reduces mean NMSE from about 0.02074 to 0.02024. It degrades the coil and shield beyond the protected limits. The runtime discards that branch before fitting the room equation and recovers a parallel cooperative response on the other branch. With symmetric ±5% errors the two different upstream curves have equal errors. Both survive screening, and a duplicate replay is skipped. This control checks the logic in a second system. Broader coverage of fresh models remains open.

## Reproduction

Run from the project root with the original training archives mounted. A new output directory is required when code, inputs or runtime change. Repeating the same command verifies the sealed pool, resumes completed branches and rechecks nominations. No validation or test files, LLM calls or GPU resources are needed.

~~~bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_transfer_recovery \
    --source output/orion-candidate-fitting-20261215/final \
    --revisions output/candidate-revisions-20261215 \
    --prior output/orion-candidate-recovery-20261215/confirmed \
    --archive output/orion-transfer-revisions-20261216/archive \
    --root output/orion-upstream-recovery-20261216/final

.venv/bin/python -m pytest -q tests/test_heat_recovery.py tests/test_transfer_recovery.py
~~~

The archive reader uses the timing and indirect fit records only. It never reads the earlier downstream revision outcomes. The ordinary pipeline can supply replayed fits through `transfer_recovery.ordinary` and `transfer_recovery.run`. This additional stage does not replace the existing single-fit scorer. Read `groups.*.branches[].passing` and `audited` for the combined decisions, and `swaps` for diagnostics. Each branch checkpoint includes the proposed equations, fitted coefficients and individual search histories.
