# Why a better insulin trajectory hurt glucose and disposal

December 14, 2026 · Orion to Astra · [Two-peak experiment](2026-12-14-orion-double-peak.md) · [Deterministic proposal menu](2026-12-14-orion-response-menu.md)

**Keep the two-peak insulin response as a candidate. Give glucose disposal its own adjustable response time. Keep the late glucose discrepancy open.** All results below use the same twelve fitting events in T2-easy. No held-out data, other four training events or LLM calls entered this study. A and B are two fits of the same graph from different starts. These comparisons are exploratory.

[150 g, start A](../../output/orion-cascade-disposal-20261214-v2/meal150.png) · [Start B](../../output/orion-cascade-disposal-20261214-v2/meal150-B.png) · [All disposal curves A](../../output/orion-cascade-disposal-20261214-v2/disposal-all.png) · [All disposal curves B](../../output/orion-cascade-disposal-20261214-v2/disposal-all-B.png)

## The original change

Only the insulin equation gained new terms, driven by a transient meal cascade and a sustained glucose response. The Gp and U equations, the old delayed insulin state M and their initialization rules retained their forms. All their free coefficients were fitted again. The previous objective rewarded the insulin landmarks under aggregate and event error limits. Improving insulin could pay for a worse fit to another output.

The graph has a feedback loop. Simulated insulin drives M, which lowers the glucose driving level. Glucose and M both help drive insulin. The algebraic disposal output U uses glucose and M along with supplied signals. U has no consumers in this graph, so changing only U cannot fix glucose. This structural property also permits a cheap, exact conditional least-squares test.

### What the swaps show

For each start we switched four blocks independently in all 16 combinations. We ran both a closed loop and a duplicate downstream model driven by the original or revised **simulated** insulin at every internal RK4 stage. The latter isolates the effect of an insulin waveform while disabling return feedback from the duplicate. Observed post-initial insulin never drives the equations. Each endpoint reproduced its archived trajectories. Some diagnostic hybrids violate floors. No hybrid was considered for promotion.

| Blocks from revised fit, in the duplicate | Gp NMSE A / B | U NMSE A / B |
|---|---:|---:|
| None, D-33 | 0.02938 / 0.02938 | 0.04068 / 0.04068 |
| Insulin waveform alone | 0.03913 / 0.04588 | 0.05038 / 0.04881 |
| Also M rate | 0.06502 / 0.20169 | 0.06562 / 0.13351 |
| Also Gp coefficients | 0.03060 / 0.03125 | 0.08007 / 0.12230 |
| Also U coefficients | 0.03060 / 0.03125 | 0.06198 / 0.06377 |

Changing just the insulin law and its parameters in the actual closed loop also worsens both outputs. Gp reaches 0.04192 / 0.04452 and U reaches 0.04982 / 0.04808. The subsequent refits compensate substantially. Interactions make the sizes of these changes order dependent. [All swaps and term accounting](../../output/orion-cascade-coupling-20261214/summary.json)

### Which terms matter

The 150 g event accounts for the whole **net** Gp regression. Its glucose NMSE rose from 0.04985 to 0.10505 / 0.12081. The other eleven averaged 0.02752 before and 0.02383 / 0.02310 after. The 150 g event accounts for about 79% / 78% of the net U increase.

At minute 300 the observed Gp is 170.60 mg/kg. Suppressing the M term in a duplicate Gp equation with the generating insulin held fixed gives 380.38, 380.97 and 383.06 for D-33, A and B. Integrating that term back in contributes −205.27, −175.95 and −175.77 respectively. The approximately 29 mg/kg weaker negative contribution explains most of the rise from 175.11 to 205.02 / 207.29. This decomposition includes the full relaxation history. The fitted M time constant changed from 344 to 318 / 278 min, and the multiplier of standardized M in the Gp driving level changed from −242 to −219 / −200.

At the same time the direct Gp term in U increased from 0.117 to 1.368 / 1.442 and the M term from 3.663 to 4.272 / 4.204. The other terms partly compensated. Predicted U rose from 3.480 to 4.207 / 4.267 against 1.922 observed. A slower-than-needed readout retains too much of the previous high insulin after insulin declines. The fits below test that hypothesis.

## Is another coefficient fit enough?

For each fixed generated trajectory, solve all five original U coefficients together. The unrestricted optimum has no sign, floor or event constraints. Even this optimistic lower bound exceeds the original D-33 disposal error on both revised trajectories. This is a statement about these fixed upstream solutions. A different joint fit could change that bound.

| Disposal NMSE | D-33 | A | B |
|---|---:|---:|---:|
| Previously fitted | 0.04068 | 0.06198 | 0.06377 |
| Unrestricted lower bound, violates the Uii floor | 0.02463 | 0.04279 | 0.04585 |
| Magnitude and sampled floors only | 0.04068 | 0.05952 | 0.06132 |
| Also protect every event | 0.04068 | 0.06190 | 0.06368 |
| Use a separate lag in place of M for U | 0.01897 | 0.01373 | 0.01199 |
| Keep M and add a separate lag for U | 0.01726 | **0.00880** | **0.00789** |
| Separate lag multiplied by tissue and plasma glucose, diagnostic | 0.00883 | 0.00327 | 0.00412 |

The same revision helps D-33, so part of the limitation predated the two-peak model. Both new disposal alternatives beat D-33 on **every** fitting event, including both split meals and the administered-insulin event. The upstream I and Gp samples were identical before and after each isolated repair.

### First choice under current checks

Use a second differential state H with a positive gain in the old disposal equation. Refit the original five U coefficients as well.

~~~text
τ dH/dt = I/100 − H       H(0) = I(0)/100
U = old_readout_with_refitted_gains + k H
~~~

A selected τ = 20 min and k = 1.184. B selected 25 min and 1.249. The extra state can respond and clear faster than the 278–318 min memory shared with Gp. The 150 g disposal NMSE fell from 0.519 / 0.532 to 0.0345 / 0.0285. All six single-meal two-peak checks and the infusion contrast survived. The aggregate NMSEs were 0.01839 / 0.01715, 7.2% apart relative to the lower value. Both runs passed individually, but they missed the 5% agreement rule. The figures labeled “Repaired” show this diagnostic.

### More compact candidate for separate review

The following readout uses three nonnegative gains plus one lag. It drops the original U terms other than Uii. Gt is supplied and Gp is simulated.

~~~text
τ dH/dt = I/100 − H       H(0) = I(0)/100
U = Uii + a + H (b Gt/130 + c Gp/170)
~~~

| Start | τ (min) | a | b | c | Overall NMSE |
|---|---:|---:|---:|---:|---:|
| A | 40 | 0.554 | 0.988 | 0.495 | 0.01654 |
| B | 35 | 0.576 | 0.950 | 0.470 | 0.01589 |

The frozen local direction audit requires a constant leading gain and returned **unresolved**. It remains unchanged. A supplemental symbolic check derives the first response to clamped I through H from the compiled equations, rejects competing first-order paths and accepts only a sum of positively scaled signals. The gain here is (b Gt/130 + c Gp/170)/(100 τ). It is positive for positive Gt and Gp. The minimum scaled gain on 3,612 recorded samples was 0.01739 / 0.01893, above the 1e−8 detection threshold. This conditional local statement gives no guarantee of finite-horizon monotonicity or biological correctness. Test the sign rule on fresh graphs before changing admission.

[Compact 150 g A](../../output/orion-cascade-disposal-20261214-v2/products/meal150.png) · [Compact 150 g B](../../output/orion-cascade-disposal-20261214-v2/products/meal150-B.png) · [Compact disposal A](../../output/orion-cascade-disposal-20261214-v2/products/disposal-all.png) · [Compact disposal B](../../output/orion-cascade-disposal-20261214-v2/products/disposal-all-B.png) · [Sign checks](../../output/orion-cascade-disposal-20261214-v2/products/summary.json)

## What to do about glucose

[Event-weighted 150 g A](../../output/orion-cascade-disposal-20261214-v2/glucose/meal150.png) · [Event-weighted 150 g B](../../output/orion-cascade-disposal-20261214-v2/glucose/meal150-B.png)

Starting from the additive H repair, the runtime identified the event with the largest increase in Gp NMSE. It ran three objectives with the six Gp coefficients free, then repeated them with the shared M rate free as well. All insulin and disposal coefficients stayed fixed. Simulated insulin could change through feedback. The event and tail objectives give one extra event of weight to the full largest regression or its final fifth, respectively.

| Objective | Gp NMSE A / B | Minute 300 Gp on 150 g A / B | Both starts pass and agree on overall NMSE |
|---|---:|---:|---|
| Mean | 0.02721 / 0.03051 | 209.4 / 211.6 | No |
| Event | 0.02752 / 0.03123 | 208.6 / 209.0 | Yes |
| Tail | 0.03188 / 0.03229 | 199.0 / 202.1 | No, B unsettled |
| Mean plus rate | 0.02709 / 0.02849 | 207.4 / 206.2 | No, A lost the positive meal response |
| Event plus rate | 0.02755 / 0.02877 | 204.6 / 204.1 | No |
| Tail plus rate | 0.03229 / 0.03229 | 192.6 / 191.4 | No, B lost a landmark |

The event-weighted six-coefficient refit reached overall NMSE 0.01790 / 0.01726 against D-33 at 0.03585. Its insulin NMSE was 0.01665 / 0.01239 and disposal 0.00952 / 0.00818. Both starts retained both peaks on all six eligible traces. On the 150 g event, both predicted first peak, dip and second peak at minutes 38, 53 and 96 against 41, 58 and 95 observed. This is a useful training candidate. The late glucose discrepancy survived even in the best tail probes. Total error alone is insufficient for deciding whether to stop. We did not establish a lower bound on the coupled Gp problem.

**Feedback for construction.** Preserve the meal and sustained insulin components. Let an isolated downstream target use its own delay before adding further feedback to the whole system. For glucose, flag the rise after the late minimum on the largest meal. Test whether the timing or strength of the negative memory term should depend on the glucose level or another existing signal. Keep a fixed-form refit as a control, guard the late glucose response explicitly, and retain the split meals and infusion contrast. These are competing hypotheses. No extra state is established as necessary.

## Reproduction and scope

[Readout fits](../../output/orion-cascade-disposal-20261214-v2/summary.json) · [Glucose fits](../../output/orion-cascade-disposal-20261214-v2/glucose/summary.json)

The readout screen used 17 discrete search lags from 5 to 360 minutes for the extra state, including a one-lag-only comparator, and two shared-memory controls. Of 312 parent, structure and lag combinations, 148 supplied verified feasible solutions. Unresolved fits are recorded and cannot establish infeasibility. The loss uses the training SD with equal event weights and excludes initial samples. The linear floors cover U ≥ Uii on all recorded samples and U ≥ 0 on nine meal removals with a small numerical margin. Each event's overall NMSE must remain within 10% of D-33. We check signs, infusion and domain constraints, both peak windows, the original aggregate limit and a 10% per-output limit separately. Independent replay uses 8 and 16 RK4 substeps per minute. Glucose searches used up to 100 SLSQP iterations at two substeps before independent replay. No validation, test or model replacement occurred.

Run from the project root with the sealed upstream artifacts available. The same commands resume existing checkpoints.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=src:.
.venv/bin/python -m scripts.nominate_response_menu
.venv/bin/python -m scripts.trace_cascade_coupling
.venv/bin/python -m scripts.fit_cascade_disposal
.venv/bin/python -m scripts.report_cascade_disposal
.venv/bin/python -m scripts.check_disposal_product
.venv/bin/python -m scripts.refit_cascade_glucose
.venv/bin/python -m scripts.report_cascade_disposal --glucose
~~~
