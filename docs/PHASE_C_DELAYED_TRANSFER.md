# Testing revisions to a delayed response

The [upstream recovery follow-up](PHASE_C_UPSTREAM_RECOVERY.md) compares several admissible signals under the combined training limits and tests the effect of exchanging only upstream parameters.

This training-only diagnostic asks whether a model can match a measured response to an input change without spoiling other events. It keeps the upstream prediction fixed. It first tries to rule out one inexpensive coefficient adjustment, then compares refitting the same equation with changing its delay or shape. All alternatives are for review. None replaces the selected model automatically.

## What opens an investigation?

The ordinary revision runner checks a settled parent with multiple measured channels. The same comparison can also start from an intermediate fitted model. The [previous mediated pathway experiment](PHASE_C_RESPONSE_AREA.md) supplies such a model only if both protected amplitude searches reach their retained terminal iterates, preserve the measured upstream area and pathway, and agree on downstream peak and waveform errors within $10^{-4}$. We take the first start. Both entry points require replay of the training reference.

The analysis uses the graph, parsed expressions, public contract, training measurements and reference limits. No task names, variable names, doses, event IDs or times are selection rules.

1. Find a measured source $u$, an isolated first-order memory $x$ with $\dot x=k(u/E-x)$, and a terminal measured receiver $y$. The rate has the form $\exp(q)/D$ with positive fixed scales. The receiver may read $x$ directly or through one private algebraic quantity. Either sign of the effect is allowed. The receiver must be affine in the states with negative self coefficient. Both measured endpoints must start from their public readings. The revision supports a zero memory start or the normalized source at time zero.
2. Find training pairs with equal starting readings, covariates, time grid and other input and auxiliary schedules. Both schedules of the changed input may be active. Cutting the memory must disconnect that input and the measured source from the receiver. Feedback from the receiver, bypass paths, shared rate or gain parameters and unsupported balances prevent this analysis.
3. For every informative receiver pair require an adequate measured source response. For an output, compare the on-minus-reference waveform from the first differing sample onward. At the sample of largest absolute observed difference compare signed amplitudes. The common thresholds are 50% relative waveform error and 20% amplitude error. At least one receiver amplitude must fail. The test includes all eligible pairs, including responses already within tolerance.

## When can a gain adjustment be excluded?

At fixed rates, upstream fit and other fixed terms, write $d$ for the fractional change in the shared gain. For event $i$ the normalized prediction error, excluding initialization, is

$$
e_i(d,h)=r_i+d v_i + X_i h .
$$

The columns of $X_i$ correspond to private additive coefficients admitted by a joint affinity check. A private gain must multiply just the memory. A gain multiplying a sum can also change damping. The implementation checks the expanded coefficients, differentiates the complete rollout and verifies a separate parameter perturbation by superposition. Tiny nuisance effects can matter when the allowed compensating coefficient is unrestricted.

For isolated pair $j$ let $b_j$ be the prediction divided by the observed change at its measured extremum. All other forcing cancels, so $|b_j(1+d)-1|\leq 0.2$ is necessary. Intersect these intervals over the pairs. For every event intersect that range with

$$
\frac{1}{n_i}\left\|(I-X_iX_i^+)(r_i+d v_i)\right\|^2\leq c_i .
$$

Here $c_i$ is the tightest existing event limit for this output across the protected references, including the standard numerical allowance. For this test even a different unrestricted $h_i$ for each event is allowed. Failure of that relaxation excludes the shared coefficients in this block. The real refits always use globally shared parameters.

The interval calculation eliminates nuisance columns with rational arithmetic on the supplied floating-point design, including dependent columns. The underlying integrated trajectories are numerical. Two RK4 grids must agree on the exclusion, events and numerical evidence. Unresolved contrasts, a failed affine check or disagreeing grids give no exclusion. A nonempty intersection leaves feasibility undecided. An empty intersection is conditional on all frozen coordinates and the training limits. It says nothing about global optimality, hidden-state truth or the uniqueness of an equation repair.

## What does the runtime propose?

A confirmed conflict opens a small, deterministic comparison. For the normalized memory $x$, add a second lag $\dot w=r(\phi(x)-w)$ initialized to $\phi(x(0))$. Keep the original gain outside the replacement term and preserve the public evidence assignments.

| Alternative | Signal at the old gain |
|---|---|
| Refit without editing | $x$ |
| Two delays in series | $w$ with $\phi(x)=x$ |
| Parallel linear control | $(x+w)/2$ with $\phi(x)=x$ |
| Parallel saturation | $(x+w)/2$ with $\phi(x)=S(q,x)$ |
| Parallel cooperative response | $(x+w)/2$ with $\phi(x)=S(q/(1+q),x(1+qx^2)/(1+q))$ |

Here $S(a,z)=z\sqrt{(1+a)/(1+az^2)}$ and $q>0$. The two smooth responses preserve zero and one and approach the identity for small $q$. The parallel linear control checks the effect of adding a second lag under the same mixing rule. Retaining the first path gives the existing direction check a nonzero linear leading response.

Each fit targets mean squared fractional amplitude errors over pairs, with waveform and trajectory constraints, two starts and 120 evaluations per start. The receiver decay, upstream dynamics and initialization stay fixed. Eligible private coefficients, the transfer gain (0.1–4 times its signed value), the lag rates (one quarter to four times the original) and any new log shape (−10 to 6) can change. The final double-grid replay restores every threshold. It checks all earlier references, signs, retained reversals, structural and domain checks, unchanged predictions on other channels, and removal of the paired response when the gain is set to zero. Solver termination and replay success are recorded separately.

### One optional extension

We added this rule after inspecting the first two-stage fit. If no arm passes and both serial fits settle with rates within 5% of each other, agree on amplitudes, improve every targeted amplitude over both unchanged fits, preserve the other checks and meet the waveform limits, try three successive linear memories sharing one rate. Two starts use 1.5 and 3 times the original rate. This is a single extra comparison. The stopping rule and thresholds are exploratory.

For a chain of $n$ identical first-order filters with rate $k$, the impulse response is $k^n t^{n-1} e^{-kt}/(n-1)!$. Its mean is $n/k$ and its standard deviation is $\sqrt{n}/k$. At the same mean delay, increasing $n$ concentrates the response in time. Three tied stages add two states and no free rate relative to the original one-stage structure.

## Development results

[Figure with both systems](../output/orion-transfer-revisions-20261216/transfer-comparison.pdf) · [Training replay records](../output/orion-transfer-revisions-20261216/prompt/final/decisions.json) · [Archive review](../output/orion-transfer-revisions-20261216/archive/summary.json)

### T2-hard 01

The original source for this comparison is the **mediated** model after removing the direct external-input shortcut. The pair compares the same 90 g meal with and without administered insulin (train_015 minus train_003). The response is a difference between trajectories. The absolute plasma glucose mass remains positive. Insulin action and disposal are latent, so these observations do not determine a unique mechanism.

A minimum 17.18% increase in the gain would be necessary at the first checkpoint. On both grids the relaxed event budgets still fail on train_003, 006, 007, 011, 014 and 015. The earlier analysis inspected only untreated events and found the first five. For example, the lower bound for train_006 is 0.08145 against its cap of 0.06308. The runtime identifies the private intercept and meal coefficient as compensation directions without being told what they mean.

First start of every comparison, with thresholds unchanged. The observed paired glucose minimum is −1.3466 mg/kg at minute 85. The waveform criterion covers minutes 30–300.

| Transfer | Error at minute 85 | Waveform error | All-event training NMSE | Passing starts |
|---|---:|---:|---:|---:|
| Refit same equations | 31.73% | 50.00% | 0.078925 | 0/2 |
| Two stages in series | 21.43% | 44.15% | 0.078732 | 0/2 |
| Parallel linear | 27.62% | 47.37% | 0.078835 | 0/2 |
| Parallel saturating | 27.63% | 47.37% | 0.078838 | 0/2 |
| Parallel cooperative | 24.93% | 46.83% | 0.078131 | 0/2 |
| Three stages, shared rate | **15.60%** | **42.33%** | 0.078658 | **2/2** |

The lowest aggregate NMSE failed the response test. One cooperative run also reached its budget without a feasible point. The three-stage search reached its retained endpoints from both starts, using 30 and 20 evaluations. Together the six alternatives used 504 reported optimizer evaluations, excluding setup and independent checks. The three-stage model retained 17 parameters, the same count as the one-stage control.

The single lag fitted a time constant of 27.14 minutes. Two unrestricted lags fitted 13.55 minutes each. The three shared lags fitted 9.20 minutes each. The mean delay of this transfer alone changed from 27.14 to 27.61 minutes and its standard deviation fell from 27.14 to 15.94 minutes. The fitted gain fell from 2.412 to 2.272. The predicted glucose minimum moved from minute 72 to 79 to 81. The three-stage prediction at minute 85 is −1.1365 mg/kg. The later rebound still comes too early and is too large.

The [saved equations](../output/orion-transfer-revisions-20261216/archive/mediated-transfer/t2-hard-01.json) use the normalized insulin signal I / 102.2474 as the first input. Each subsequent memory filters the preceding one. All three start at the normalized time-zero reading. Disposal is Uii plus 2.272 times the final memory. We also refit the private glucose intercept and meal coefficient. Insulin predictions stay identical at every sampled time for all 16 events, including the previously protected signed area. Setting the shared disposal gain to zero removes the entire paired glucose difference in both grids. This is a property of the fitted equations. It cannot verify true disposal.

An independent continuous-time matrix exponential calculation with piecewise-linear input agreed with the three linear variants from both starts to within 8 × 10⁻⁹ in native units on the first checkpoint. The [verification script](../output/orion-transfer-revisions-20261216/verify.py) uses the fitted equations only for this retrospective check. The fresh prompt run reproduced the archived first-checkpoint transfer result exactly.

### Sensitivity to the saved starting model

At the [recovery checkpoint](../output/orion-transfer-revisions-20261216/archive/mediated-transfer/recovery-t2-hard-01.json) a 23.26% gain increase was required. Seven event caps conflicted. The unchanged fit missed the amplitude by 35.10%. Two stages reached 26.22% from both starts, but one exhausted 120 calls. The automatic rule correctly withheld the extension. No proposed form passed at this checkpoint.

In a [separate budget check](../output/orion-transfer-revisions-20261216/sensitivity.json), increasing the limit to 240 still left the first two-stage search budget-limited. Explicitly trying the shared three-stage alternative from this checkpoint gave 21.33% amplitude error and 43.62% waveform error. Both searches reached their retained terminal solutions in fewer than 30 evaluations. This control missed the amplitude limit.

Finally, we [replayed the entire successful parameter vector](../output/orion-transfer-revisions-20261216/cross-replay.json) against both sets of reference limits. It passed the event, waveform, amplitude, signed-area and path checks for both. The same training data and intervention underlie both runs. Different upstream trajectories were frozen in the two searches. Finding one passing fit establishes feasibility here, while recovery from different starting models remains unreliable. A useful next test is to retain several admissible upstream fits, rerun the same local comparison for each and require the final witness to satisfy the combined protections.

### Synthetic heating control

The [fixture](../tests/test_heat_transfer.py) supplies three measured channels, a bare positive gain, no algebraic intermediary, two distinct pulse pairs and a separate cooldown. The simulator uses a cubic Hill response outside the revision menu. The fitted starting structure is linear. The same gain test requires at least a 48.65% increase, which conflicts with the cooldown limit. Removing the cooldown in a negative control leaves the gain relaxation open and gives no basis for claiming incompatibility.

The ordinary parent review found the parallel cooperative form. First-start amplitude errors on the two pulses fell from 45.37% and 44.60% after ordinary refitting to 8.81% and 9.36%. Whole-response errors fell from 45.11% and 44.57% to 12.82% and 13.13%. All-event NMSE fell from 0.020420 to 0.014914. The parallel linear control still missed both pulses. Both cooperative starts passed replay. The first exhausted its search budget and the second reached the retained terminal point. This is a synthetic exercise of the revision rule with a supplied checkpoint. It does not establish automatic construction success on an independent benchmark.

The [direct scan](../output/orion-transfer-revisions-20261216/scan.json) found no qualifying isolated path among 26 original records (25 fitted, 21 distinct specifications). Only the two mediated checkpoints of one T2 candidate supplied eligible real benchmark examples after the earlier edits. Broader coverage will require additional recognition rules or training designs with more paired interventions. Validation and test data stayed closed.

## Reproduction and inspection

Use the [existing reproduction commands](PHASE_C_DECAY_REVISIONS.md#reproduction) with a new destination. The ordinary fitter and revision runner inspect an eligible parent through the same transfer routine used after a mediated fit. The scorer verifies sealed receipts and reports the result separately from the original numerical decision. Repeating an identical command resumes the stored analysis. No LLM or GPU is required.

- For a regular fit, see `cases.<id>.transfer_review` in `decisions.json` and the full `transfer/<id>.json`.
- For a mediated fit, see `cases.<id>.timing_review.indirect.transfer` and `mediated-transfer/<id>.json`.
- The full result contains individual paths, contrast records, event floors, caps, fixed coordinates, equations, start vectors, retained parameters, termination details, waveform checks, preserved references and curve hashes.
- The original T2 candidate still has the broader numerical decision `continue_fit`. The successful challenge is an additional candidate for review. Automatic promotion and claims about new interventions require separate evidence.

The synthetic comparison and failure controls are runnable without archived files.

~~~bash
PYTHONPATH=src:. .venv/bin/python -m pytest -q tests/test_gain_interval.py \
  tests/test_heat_transfer.py tests/test_transfer_shapes.py tests/test_transfer_revision.py
~~~
