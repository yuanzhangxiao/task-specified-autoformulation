# Can the same memory equations reproduce the observed turns?

**Four of the six CSTR-hard memory equations recovered both turns when their shared coefficients were fitted subject to the measured rises and falls.** The remaining two used feed concentration as their memory driver. A constant-driver proof excludes them for every parameter vector in the tested equation family. None of the four feasible fitted models passed the full promotion rule. The best diagnostic memory passed all 26 confirmation checks and missed three selection checks on one event. [Report and trajectories](../output/turn-constrained-memory-training-v1/cstr-hard/REPORT.html)

## What was fixed before fitting

This is a continuation of the [automatic memory experiment](PHASE_C_AUTOMATIC_MEMORY_REPAIR.md). The code reads the original plan, roster, training turn evidence and pre-confirmation choice. It verifies their source and data identities and reproduces each archived score on the fitting and selection events. It reads no previous confirmation report. Fitting uses the same eight public training events. Selection uses the same four separate training events and is sealed before scoring the four confirmation events. Official validation and test trajectories remain closed. These are familiar development benchmarks.

Each memory keeps its target equation structure, its single public driver, its shared initial condition and its parameter domains. The inherited tolerance is $\epsilon=0.05\,\mathrm{SD}_F(y)$. For a measured rising or falling pair, let $s=\mathrm{sign}(y_j-y_i)$. Then achieving absolute error at most $\epsilon$ at both endpoints requires
\[
s(\hat y_j-\hat y_i)\ \ge\ |y_j-y_i|-2\epsilon.
\]
The trigger selects only intervals where both right-hand sides are positive. Enforcing every inequality protects the direction and a minimum magnitude. An offset in the predicted level can still violate the endpoint tolerance. Each audit reports both.

For each single-lag equation, fix the target feedback $a$ and the positive latent decay $\lambda$. The whole-event forecast is affine in the remaining scalar coefficients, the memory gain and the shared hidden initial value. Eliminate a tied coefficient to keep the target feedback equal to $a$. At each rate pair, minimize the same equal-event squared error with and without the linear inequalities. For the constrained problem, check feasibility, primal constraints and numerical optimality, then replay the actual ODE at every fitting event. A small interior offset is permitted when a boundary solution fails numerical replay. Such an endpoint certifies feasibility. Its optimality for the original constraint boundary remains open.

Both arms use the five positive rates from $0.05/$event span to $10/$median sample interval on a logarithmic grid. The decay grid also includes the archived decay. Where the scalar equation has target feedback, its grid includes the five negative rates, zero, $+1/$event span and its archived feedback. This gave **48 common rate pairs per equation**, or 288 per arm across six equations. Each arm nominates the verified fit with the lowest fitting loss for each equation. Each keeps the same archived controls and applies the original shape and mean-NMSE selection rules. Equal rate coverage entails extra optimization work in the constrained arm. Other rate choices and other endpoints remain possible.

## Results on CSTR-hard

The diagnostic comparison uses the memory driven by feed temperature on the minimum-cost scalar equation. Among the eligible newly constrained memory fits it had the lowest sum of fitting and selection mean NMSE. All scores are whole-event rollouts. Counts show passed shapes out of applicable shapes.

| Fitted model | Fitting checks | Fitting NMSE | Selection checks | Selection NMSE | Confirmation checks | Confirmation NMSE |
|---|---:|---:|---:|---:|---:|---:|
| Retained scalar | 35/45 | 0.03228 | 24/24 | 0.01731 | 26/26 | 0.00409 |
| Feed-temperature memory, matched unconstrained fit | 37/45 | 0.02450 | 18/24 | 0.03004 | 22/26 | 0.00892 |
| Same memory, constrained fit | 40/45 | 0.02528 | 21/24 | 0.02936 | 26/26 | 0.00860 |

On fitting event `train_014`, $\epsilon=0.31120$ K. The following values are signed temperature changes in kelvin. Every constrained change satisfies its required direction and minimum magnitude on the full-precision forecast.

| Interval | Observed | Required | Unconstrained | Constrained |
|---|---:|---:|---:|---:|
| 5.0–5.3 | +0.6713 | ≥ +0.04893 | −0.3574 | +0.4605 |
| 5.3–8.7 | −3.9493 | ≤ −3.32694 | −1.8729 | −3.3269 |
| 25.0–25.3 | −0.6712 | ≤ −0.04878 | +0.3468 | −0.4612 |
| 25.3–30.0 | +3.9386 | ≥ +3.31624 | +1.9485 | +3.3733 |

The largest absolute endpoint error was **0.4562 K**. On selection event `train_013` the model got the valley and peak times correct, but predicted a **362.77 K** valley against **364.30 K** observed. It also overpredicted total excursion and underpredicted the magnitude of late recovery. These are the three failed selection checks. The runtime retained the scalar forecast. Forecast adequacy and the public requirement to distinguish feed transport, reaction heat and jacket exchange remain separate judgments.

## What can be ruled out

During a hold of all supplied inputs, the affine target and lag obey $\dot y=ay+b+z$ and $\dot z=g(u-\bar u)-\lambda z$. Consequently
\[
\frac{d}{dt}\bigl(e^{-at}\dot y\bigr)=e^{-at}\dot z.
\]
When the lag driver stays constant, $\dot z$ retains a single sign. A peak requires this sign to be negative and a trough requires it to be positive. Feed concentration was constant throughout both CSTR holds and the transition between them. Other inputs changed between the holds, but they cannot reverse $\dot z$ for this driver. Both concentration-driven candidates therefore fail the joint directions at **any coefficients**, including any shared initial value. The numerical feasibility solve also reported infeasibility at every sampled rate pair for those two candidates.

This identity also implies at most one turn within each all-input hold for any single-lag member of the family. The code bounds the best possible maximum absolute error by scanning the observed samples over all peak and trough split positions. On alien-device-hard the strongest fitting-event bound was **5.225 output units** against the inherited **0.1863** tolerance. The previous search found no eligible scalar starting model, so this comparison performed no alien-device fits. The bound applies to the whole held trajectory. It is a separate statement from reproducing two selected signed differences. [Alien-device analysis](../output/turn-constrained-memory-training-v1/alien-hard/REPORT.html)

## Reproduction and scope

Run from the project checkout with the previous memory training receipts. For a cold upstream run, first follow the automatic memory experiment linked above.

~~~bash
packet=artifacts/phase-c-development-final-v2/public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_hard_reset_v1
source_run=output/automatic-memory-training-v1/cstr-hard
run_dir=output/turn-constrained-memory-training-v1/cstr-hard
.venv/bin/python -m scripts.run_turn_constrained_memory --source "$source_run" --public "$packet" --root "$run_dir" --report
.venv/bin/python -m scripts.run_turn_constrained_memory --source "$source_run" --public "$packet" --root "$run_dir" --replay
~~~

The method is deterministic and uses public fitting-event observations to construct every inequality. Changing future confirmation observations in a synthetic control preserved the fits and choices. A cold repeat reproduced both studies. Replay verified the scores for 320 CSTR and 16 alien-device forecasts with zero optimizer calls. Which physical quantity the fitted memory represents remains unresolved. A bounded follow-up would pass a shortlist of rate profiles selected on fitting-event shapes as well as loss to the protected selector, before increasing the number of states. [Algorithm 10](../output/turn-constrained-memory-training-v1/review/PHASE_C_PIPELINE_FREEZE_REVIEW.pdf)
