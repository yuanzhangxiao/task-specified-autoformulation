# Detecting compensating errors in delayed responses

[Training curves](../output/orion-compensation-20261216/compensation.pdf) · [Curve data](../output/orion-compensation-20261216/contrasts.csv) · [Sealed results](../output/orion-compensation-20261216/review/summary.json)

## Question

If a model fits the downstream signal by exaggerating its upstream input, a small total error can mask an incorrect explanation. A useful check is to substitute a second fit of the upstream mechanism that agrees better with observations. Hold the receiver fixed. If one downstream feature becomes less accurate, the runtime has found a tradeoff worth investigating. Refitting can then test whether the same equations support better joint behavior.

This optional stage follows [upstream recovery](PHASE_C_UPSTREAM_RECOVERY.md). It uses only the graph, restricted equations, verified fitted alternatives and public training data. The original fits and selection decisions are preserved.

## What constitutes evidence?

For a matched pair of training events let $d_j(t)$ be the measured difference between input on and off in channel $j$, and let $\hat d_j(t)$ be the corresponding prediction. Use samples from the start of the intervention to the end. Write $t_j^*$ for the time of the largest absolute **observed** difference. Define

$$
P_j = \frac{|\hat d_j(t_j^*)-d_j(t_j^*)|}{|d_j(t_j^*)|},\qquad
W_j = \frac{\|\hat d_j-d_j\|_2}{\|d_j\|_2}.
$$

$P_j$ measures error at a fixed time. A shifted or distorted peak can still pass, which is one reason to retain $W_j$ and inspect the curves. Only informative pairs from the existing response checks qualify.

1. Start with the first start of a passing transfer whose optimizer reached the retained solution. Match the driver, on and off event IDs, and start index across both measured signals. Check the observed extrema and their times against replay.
2. Trace the upstream ancestors through the equations and initialization map. Substitute only parameters private to that block. Exclude shared parameters. Require the full upstream predictions to match the donor exactly. Reject incomplete or numerically invalid exchanges.
3. The donor must improve at least one upstream error by more than $10^{-4}$ with neither error increasing. Flag the pair if at least one downstream error increases by more than $10^{-4}$. Record both changes, including any improvement, and whether the receiver lost adequacy. This threshold suppresses negligible changes. It carries no statistical confidence interpretation.
4. Repeat the donor substitution after each retained refit, including any newly released upstream rates. Report whether the donor still improves or ties both upstream errors and whether the receiver still qualifies. A failure indicates sensitivity to the substituted signal in the fitted equations. A comparison where the donor is now worse on one upstream metric has a different interpretation.

The necessary comparison can be unavailable. A single upstream fit, shared coefficients that preclude a clean swap, an unmeasured channel, or no informative matched pair can all prevent this test. Absence of a flag is inconclusive in these cases.

## Refitting experiment

Keep the graph fixed. Give each normalized squared peak error $(P_j/0.20)^2$ and waveform error $(W_j/0.50)^2$ equal weight across the matched responses. Independently constrain each measurement for each pair. A joint improvement requires a 1% relative reduction in each of the four errors, with a numerical floor of $10^{-6}$ for essentially exact predictions. This is an exploratory target.

| Arm | Free parameters and additional requirements |
|---|---|
| `fixed_source` | Substitute the donor and keep it fixed. Refit only the transfer and receiving block. Require the usual 20% extremum and 50% waveform limits. |
| `local_joint` | Also release the differing private upstream coefficients. Require joint improvement over the passing fit. |
| `retime_joint` | Add eligible decay rates on the receiver's ancestral graph, keeping the same joint improvement requirement. Skip an exact duplicate of the local search. |
| `preserve_nmse` | Use the expanded set and also require overall training NMSE no greater than the passing fit. |
| `restore_source` | Use the expanded set. Match or improve both donor errors upstream and meet the usual receiver limits. |
| `both_references` | Match or improve both donor errors upstream and both original passing errors downstream. |

The additional rates are free log parameters in a provably negative self coefficient in an affine state equation. Each must occur only once across the equations and initialization expressions. The pre-existing shared transfer rate can already move with all its ties intact. Limit rate changes to a factor of four around the starting reference. This recognition rule is conservative.

Use SLSQP with rollout sensitivities and at most 240 objective or derivative evaluations per start. The starts use the passing fit and the donor substitution, projected into the local box if necessary. The fixed-source control instead starts at the original transfer rate and half that rate. Identical starts are skipped. Keep the original event, channel, aggregate, directional, reversal, input and exposure safeguards, plus the passing fit as an extra reference. Recheck the intervention cuts and applicable signed areas on both integration grids. The searches leave a small reserve inside response limits and the additional NMSE cap. Acceptance uses the original numerical criteria on independent replay.

`review_fit` means a feasible fit was found. Check `terminal_check` separately for replay of a converged optimizer endpoint. An intermediate point can differ from the endpoint. Failure to find a feasible fit within this budget does not establish infeasibility. No outcome promotes a model or triggers an automatic request for new equations.

## Training results

The runner inspected 26 input records, including earlier recovery attempts. One graph yielded an eligible comparison. This is an exploratory study on a previously inspected training example plus a synthetic control. Official validation and test data stayed closed.

### T2-hard 01

The paired difference is `train_015` minus `train_003`. Both events contain the same 90 g meal. One has added insulin. The observed insulin difference reaches 15.99 pmol/L at minute 44 and the plasma glucose difference reaches −1.3466 mg/kg at minute 85. The model includes three tied stages between insulin and the glucose loss. B is the earlier passing fit. A provides the more accurate insulin response on this pair.

| Same equations | Insulin at 44 | Insulin curve | Glucose at 85 | Glucose curve | Training NMSE |
|---|---:|---:|---:|---:|---:|
| Previous fit B | 19.99995% | 38.18% | 15.60% | 42.33% | 0.07865768 |
| B with A's insulin alone | 14.62% | 28.56% | 22.80% | 32.99% | diagnostic |
| Joint, earlier safeguards | 17.64% | 35.26% | 15.45% | 38.09% | 0.07886124 |
| **Joint, NMSE capped at B** | **18.30%** | **35.67%** | **15.45%** | **38.36%** | **0.07865760** |
| Capped refit with A's insulin alone | 14.62% | 28.56% | 21.44% | 32.00% | diagnostic |
| Joint, match A's insulin errors | 12.38% | 28.56% | 19.99999% | 30.55% | 0.07885789 |

The response columns are relative errors. Curves use minutes 30–300. Rows show the first start for each fitting rule. Both starts in each successful arm passed at their retained points and at their converged endpoints. The NMSE cap is an additional guard in one arm. It holds **aggregate** error steady. Over all training trajectories, glucose NMSE moved from 0.057530 to 0.057549 and insulin NMSE from 0.099785 to 0.099766. The gain in the glucose extremum on the matched pair is small and reaches the imposed 1% improvement floor. The curve errors improved more.

| Search | Free parameters | Passing retained / attempted | Passing terminal / attempted |
|---|---:|---:|---:|
| Freeze A and refit receiver | 4 | 0/2 | 0/2 |
| Local joint fit | 7 | 0/2 | 0/2 |
| Include additional rates | 11 | 2/2 | 2/2 |
| Include rates and cap NMSE | 11 | 2/2 | 2/2 |
| Include rates and match A upstream | 11 | 2/2 | 2/2 |
| Match A upstream and B downstream | 11 | 0/2 | 0/2 |

All 12 attempts together used 854 search evaluations including 288 with derivatives, excluding verification. The six unsuccessful attempts ended in line search failures. The two-start result is local evidence only. These starts share a fitted downstream model. In a preliminary run the second capped start exceeded B's mean error by about $9\times10^{-14}$. The final search reserves one part per million inside that cap, the same internal margin used for the response checks. The original acceptance test is unchanged.

### What moved?

When the meal schedules match, the modeled meal terms cancel in the difference. After the three delayed stages the glucose balance for this contrast has the form

$$
\dot{\Delta G} = -r_G\left(\Delta G + K\,\Delta M_3\right),\qquad K>0.
$$

The glucose rate $r_G$ controls how strongly the glucose response follows the delayed signal. The capped refit increased it by 2.61%. As a diagnostic, restoring that rate alone to B while keeping all other refitted values fixed raised the minute-85 error from 15.45% to 16.99%. The glucose waveform error fell slightly from 38.36% to 37.98%. Restoring either of the two meal response rates alone leaves this matched difference unchanged. Those rates can still change the individual meal forecasts and the aggregate training constraints.

Both the original and the new fit satisfy the 1.7971% signed-area limit on the early insulin contrast. Positive and negative errors can cancel in that integral. Integrating the absolute error instead, divided by the integral of the absolute observation over minutes 30–85, gives 39.69% for B and 36.61% for the capped refit. At minute 53, the insulin difference is still about 3.29 pmol/L against 1.19 observed. Replacing the entire insulin response with A again breaches the 20% glucose limit. The dependence has weakened and remains material.

For an independent numerical check, the matched inputs in this example permit a linear difference system. Propagating it with matrix exponentials and linearly interpolated forcing agreed with the fitted rollout to within $3\times10^{-8}$ in native units on both measured signals across the original fit, all six retained fits, and the corresponding seven swaps. This calculation verifies the numerical replay for this example. It supplies no new experimental evidence.

### Heating control

Two paired power pulses drive a measured coil and a room through a separate delayed pathway. The successful model here has a parallel cooperative response. Replacing a 5% excessive gain with the exact one improves both coil errors to zero. With receiver coefficients frozen, the two room peak errors increase from 4.35% and 5.21% to 8.83% and 9.38%. Both remain within tolerance. The diagnostic detects compensation even when no threshold is crossed.

Here simply keeping the exact coil gain and refitting the receiver is enough. Both starts pass. On the first start the room peak errors fall to 0.12% and below 0.01%, and the two waveform errors are about 1%. The expanded rate search is skipped because it adds no new coordinates. This control checks that the method can distinguish a tractable case from a persistent tradeoff.

## Integration and reproduction

Provide the exact inputs, pool and replayed branch records from `transfer_recovery.run` to `transfer_compensation.run`. The standalone runner verifies the sealed source plan, numerical environment and prior results before computation. Its recovery reader only replays saved fits. It binds the new implementation and training inputs, seals the conflict menu, and checkpoints each search separately. Rerunning the same command resumes it. Use a fresh output root if the inputs or code change.

~~~bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_transfer_compensation \
    --source output/orion-candidate-fitting-20261215/final \
    --revisions output/candidate-revisions-20261215 \
    --prior output/orion-candidate-recovery-20261215/confirmed \
    --archive output/orion-transfer-revisions-20261216/archive \
    --recovery output/orion-upstream-recovery-20261216/final \
    --root output/orion-compensation-20261216/review

.venv/bin/python -m pytest -q tests/test_heat_compensation.py \
    tests/test_transfer_compensation.py tests/test_run_transfer_compensation.py
~~~

The archived training bundles are local experiment inputs. The tests synthesize their own data. The command leaves the construction pipeline unchanged. See the [handoff](../work/agent-comms/2026-12-16-orion-transfer-compensation.md) for how to use the evidence.
