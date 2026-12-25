# Measuring sensitivity to sensor precision

25 December 2026 · Design for the benchmark expansion and an internal simulation control

These are two separate uses of additive noise. The first changes the observations from which a forecasting method learns. The second measures how well a scientific claim can be assessed when independent experiments are available. Neither use modifies an existing benchmark or calls the forecasting test evaluator.

## Forecasting with imperfect training measurements

Generate a separate public training view for each noise realization. Inputs, supplied auxiliaries, fixed attributes, clocks and initial observations are exact. For target $k$ and sample $i>0$ of event $j$, release

$$
Y_{jki}=y_{jki}+\epsilon_{jki},\qquad
\epsilon_{jki}\overset{\mathrm{ind}}{\sim}\mathcal N(0,\sigma_k^2),
\qquad \sigma_k=(p/100)s_{k,\mathrm{train}} .
$$

Use $p\in\{0,1,5,10\}$. Compute $s_{k,\mathrm{train}}$ as the population standard deviation over all clean training samples of that target, including the starts, before masking. An exactly constant target stays exact and receives a flag. Never estimate scales from the model residuals, validation or test trajectories. A noisy reading can be negative even if the latent quantity is nonnegative. Do not clip. Apply physical constraints to predictions.

The release builder supplies a clean, sealed `PublicSplit` with split name `train`, an identity for the underlying system and law, a private seed and the measurement replicate index. For example, from the repository root run

~~~bash
python -m scripts.benchmark_observations \
  --training "$SEALED_TRAIN" --system "$LAW_ID" \
  --percent 5 --replicate 0 --seed "$PRIVATE_SEED" \
  --output "$NEW_CONDITION"
~~~

The command checks both the seal and the row fingerprint. It writes a new sealed `public/train.json` and `public/observation.json`, and a separate private plan and receipt. The learner gets one public condition only, plus the corresponding public specification. The private seed, noise-free trajectories, and other noise realizations must be inaccessible. Supply the actual per-target SD to all methods. Use the same draw for every method in that condition. Keep parameter search seeds separate from noise seeds. Repeat the same command to verify or repair an interrupted export. A changed plan needs a new destination.

Use the same draw on the full grid before forming sparse views. Presentations of the same signal should carry stable internal event and channel identifiers before renaming. Using the same seed under different aliases does not by itself reproduce a realization. Generate alternative aliases only after the draw. Use separate experiments for additional noise levels and replicates. Comparing algorithms across paired draws controls measurement luck. The clean condition remains a separate task. Do not give noisier versions the clean solution.

Score against the unchanged clean held-out trajectories with identical forcing, starts and metric denominators for a given task. The resulting loss measures sensitivity to noisy **training** observations under calibrated starting conditions. It cannot establish robustness to incorrect initial conditions, uncertain controls or correlated drift. Those require separate experiments. The generator has no validation or test reader and does not certify that a file labeled clean was actually noise-free. Verify provenance before release.

## Noisy evidence for a specification

Use a separate matched-intervention design. The [existing assessor](PHASE_C_PROBABILITY_METHOD.md) requires a scalar query with a common preparation, exact start, exact held inputs, independent Gaussian errors of known positive SD after the start, and independent outcome events. Register the question, schedules, SD and prior before measurement. Fit competing graphs on panel A without enforcing the claim being assessed. Freeze the forecasts, then measure panel B. If the question arose from fitting, use independent evidence only for the formal challenge. A silent response need not imply a false requirement. If the measurement assumptions fail, leave statistical conclusions open.

For a strict prospective design choose the scale independently of the outcome panels, using an instrument SD or a separately declared calibration experiment. In particular do not derive a prospective prior or measurement scale from outcomes on panel B. A scalar pulse experiment need not coincide with a suite's forecasting split. Never convert a linearly interpolated signal into a held signal just to make this test applicable. Noiseless and unspecified errors have different meanings. Neither qualifies as a known positive measurement SD.

### Internal control and reproduction

This is a development check after one engineering pilot per condition. The full run includes that pilot's noise draws. It uses the unchanged registered rule `reserve` with per-question error level 0.025. The generator, scoring key and measurement seeds live outside its public packets. This controlled experiment is separate from the official benchmarks.

For two held commands $u,w$, use the exact solution on each interval of length 0.2 of

$$
\dot v=w+b u-v,\qquad v(0)=0,\qquad y=v+a u.
$$

| Control | $(a,b)$ | What happens when the pulse ends? |
|---|---|---|
| No effect | $(0,0)$ | No difference at any time. |
| Current only | $(1,0)$ | The difference disappears immediately. |
| Memory | $(0,1)$ | A decaying difference remains. |
| Weak memory | $(0,0.02)$ | The same decay is fifty times smaller. |

In each panel use eight disjoint pairs. Vary pulse size, length, sign and onset. Match the second command within each pair. Different pairs have distinct backgrounds. A and B have separate schedules. Observe 41 points per run. Keep $t=0$ exact. Use an independently declared 1 V calibration scale, giving SDs of 0.01, 0.05 and 0.10 V. The practical threshold stays at 0.01 V. Start the three behavior classes with equal prior masses and a 0.10 V prior scale.

Measure each of the twelve conditions 64 times with independent errors for 768 assessments (seed 674128). Count exclusions of no effect and exclusions of current-only behavior separately. Also report mean posterior probabilities, Brier losses, the coverage of the interval for the larger of the two panel-B response sizes, and how often the magnitude exceeds the practical threshold with interval support. The scoring code computes the true size directly from known pair differences during pulses and after return to zero. No exclusion leaves the disputed claim unresolved. Rates describe repeated measurements of four fixed systems. They cannot be generalized to new systems by counting replicates as systems.

~~~bash
python -m scripts.benchmark_noise_control --output "$NEW_CONTROL" --workers 4
~~~

The command checks identities and resumes completed cases. Run a smoke test in a separate folder with `--repeats 1`. The main results are in `summary.json`. The per-repeat records, design, sealed forecasts and evidence remain available for audit. The callable implementations are [measurement generation](../scripts/benchmark_observations.py) and [simulation](../scripts/benchmark_noise_control.py).
