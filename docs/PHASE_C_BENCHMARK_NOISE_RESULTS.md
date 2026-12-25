# When does noise hide a mechanism?

25 December 2026 · [Design and reproduction](PHASE_C_BENCHMARK_NOISE.md) · [Fitted equations in one case](PHASE_C_ASSESSMENT_SCOPE.md) · [Benchmark recommendations](PHASE_C_BENCHMARK_EXPANSION_V2.md)

**Keep the clean comparison and add a noise track.** We should ask how often a real effect becomes hard to detect, how often noise creates a false challenge, and whether the available observations could have settled the question. Forecasting error alone cannot separate these outcomes.

## 1. What the existing assessor could detect

I ran the registered A+B procedure with its existing graph search, probabilities and formal decision rule. Each cell below contains 64 independent measurement draws from a fixed noiseless system and two fixed sets of input schedules. All inputs returned to the control level. The procedures learned from A and recorded their predictions before B. Both sets of observations contribute evidence for the prespecified question.

| Response to the queried input | Noise SD | Detected any effect | Detected memory | Mean probability of memory |
|---|---:|---:|---:|---:|
| No effect | 0.01 V | 4 | 2 | 0.02% |
| No effect | 0.05 V | 0 | 0 | 0.83% |
| No effect | 0.10 V | 3 | 1 | 6.10% |
| Current value only | 0.01 V | 64 | 1 | 1.44% |
| Current value only | 0.05 V | 64 | 1 | 10.72% |
| Current value only | 0.10 V | 64 | 3 | 17.61% |
| Strong memory | 0.01 V | 64 | 64 | >99.99% |
| Strong memory | 0.05 V | 64 | 64 | >99.99% |
| Strong memory | 0.10 V | 64 | 64 | >99.99% |
| Weak memory | 0.01 V | 64 | 64 | 73.79% |
| Weak memory | 0.05 V | 15 | 1 | 2.04% |
| Weak memory | 0.10 V | 4 | 1 | 4.69% |

The measurement SD is set in volts relative to an independently declared 1 V calibration. A memory detection also counts as an effect detection. There were **7/192** false influence calls under no effect, including three memory calls. There were **5/192** false memory calls under current-only influence. These new counts are separate from the [previous study](PHASE_C_PROBABILITY_RESULTS.md). The intervals for the larger panel-B response size covered its true value in 744/768 cases (96.9%). Repetitions measure sensitivity to noise on these four controls. They provide no estimate of the number of distinct systems a method can solve.

The weak response is particularly informative. Its true panel-B size was 0.01023 V. At 0.01 V noise all 64 trials detected memory, yet none established that the size exceeded 0.01 V with interval support. **Existence and practical significance are different questions.** At 0.05 V noise, the posterior assigned only 2.04% to memory on average despite the true memory. Average binary Brier loss for memory was 0.961 in this condition. A confident probability can be wrong under the chosen prior and weak interventions. Retain an unresolved category and evaluate calibration by signal strength.

### How much could a more sensitive method improve?

After scoring, I computed a reference using the exact noiseless shift on the matched differences. If the standardized contrasts are independent standard Gaussians under a null and have a particular known mean shift $h$ under the alternative, the most powerful level-$\alpha$ test projects onto $h$. Its detection probability is $\Phi(\Phi^{-1}(\alpha)+\|h\|_2)$. This follows by thresholding the normal likelihood ratio. I computed $\|h\|^2$ both from direct paired differences divided by $\sqrt{2}\sigma$ and from the assessor's orthonormal projections. They agree. See [existing calculation](../scripts/probability_challenge/limits.py).

| Weak response | Any effect detected | Best with known shift | Memory detected | Best with known shift |
|---|---:|---:|---:|---:|
| 0.01 V | 64/64 | >99.99% | 64/64 | >99.99% |
| 0.05 V | 15/64 | 68.46% | 1/64 | 24.74% |
| 0.10 V | 4/64 | 22.97% | 1/64 | 9.32% |

Here $\alpha=0.025$. The effect calculation uses all matched differences. The memory calculation uses only differences after the inputs agree, allowing arbitrary current-only responses. These are upper bounds for tests controlling the corresponding null on these contrast observations. They are not guarantees for the fitted algorithm or for a different observation model. There is room for statistical improvement as well as a real limit imposed by measurement precision. The true shift was unavailable to the algorithm.

## 2. Can the expanded suite show when a scalar state is insufficient?

An independent audit used the six canonical hard designs A1–A6 from the November draft that have a common pair of shifted initial states. For each design, I reimplemented the equations, used only 16 training schedules and generated piecewise-linear input knots at interval 0.1 in template time. I integrated separately on every knot interval with DOP853 and LSODA. Maximum absolute disagreement across the six targets was below $3.9\times10^{-8}$. This checks two solvers on one transcription. All six initial-order reversals agree with the earlier audit. The remaining systems, parameter changes and official release still need qualification.

For two runs under identical forcing and shared parameters, a well-posed scalar model $\dot y=f(t,y,u)$ preserves initial order by uniqueness. An observed order reversal can challenge this model if the scalar is a differential state and the other upstream conditions match. A latent feedback state is one possible explanation. The identity or number of physical states does not follow from this check.

Take the pair from the draft with identical constant forcing and exactly known ordered starts. Let $d_i$ be the true higher-start minus lower-start gap at each retained time. Under independent errors with common SD $\sigma$, the observed gap has SD $s=\sqrt{2}\sigma$. For $m$ post-start times, reject if any gap is below $c=s\Phi^{-1}(0.025/m)$. Under nonnegative gaps the union bound gives at most 2.5% risk of a false challenge for this pair. For the specified clean trajectories the probability of detection is

$$
1-\prod_{i=1}^{m}\Phi\left((d_i-c)/s\right).
$$

This is an exact design calculation for [one simple test](../scripts/benchmark_order_power.py) using independent noise. More sensitive tests may exist. Here the noise percentages refer to the SD of the **clean training target**, before any gaps in observation. The observation stride changes the number of readings. The integration and forcing are identical.

| Hard target | Most negative clean gap, target units | 1% noise | 5% noise | 10% noise | 5% noise, every fourth sample |
|---|---:|---:|---:|---:|---:|
| A1 ADP | −0.20110 | >99.9% | >99.9% | >99.9% | >99.9% |
| A2 Iodide | −0.07131 | >99.9% | >99.9% | 72.1% | >99.9% |
| A3 Voltage | −0.42147 | >99.9% | >99.9% | >99.9% | >99.9% |
| A4 Nutrient | −0.58126 | >99.9% | 32.8% | 5.3% | 21.6% |
| A5 X | −0.04837 | >99.9% | 75.2% | 8.0% | 47.3% |
| A6 Photons | −0.02920 | >99.9% | 50.3% | 6.2% | 31.5% |

These columns measure the chance of detecting an order reversal. Model recovery would require a separate experiment. A4 has the largest raw reversal and one of the weakest standardized signals. A benchmark should retain such cases and disclose the strength of the available evidence. Choosing only systems with easy detection would bias the study.

## 3. Engineering checks and limits

The [generator](../scripts/benchmark_observations.py) produced separate 0%, 1%, 5% and 10% training views of 16 archived T2-hard events. The 0% view matched the unmodified training payload. At 5%, realized error SDs were 5.024% for glucose and 5.053% for insulin. Initial values, input paths, auxiliary signals and source bytes were unchanged. This was a measurement check. No noisy forecast comparison has been run on the proposed nine-system release.

A single-worker resume reproduced the four-worker summary exactly. The verification script checked all 768 registration, forecast and result chains, three distinct public designs (one per SD), the directly calculated paired contrasts and six unrounded trajectory errors for the worked example. All work used training or synthetic measurements. No official validation or test observations entered these checks.

The internal handoff includes the draft-only simulator, receipt verifier and numerical summaries. Keep them on the design side of the evaluation boundary. They contain privileged scoring information.
