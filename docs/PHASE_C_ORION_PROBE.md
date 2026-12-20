# A new signed feedback control

20 December 2026 · One synthetic development check, fixed before issuing requests

The purpose is to compare the unchanged public constructor with its existing interval option on an unfamiliar, noise-free system. The system has a leaky command memory, a three-stage negative feedback loop and a measured final stage. The measured output influences the loop. All hidden states have one reproducible preparation. All eight training commands vary and include plateaus. The four requests are different piecewise-linear commands with measured starts. All grids have 201 points. The public packet contains only the prose contract and training trajectories. Only initial output, time and supplied external signals go to prediction.

Use the one fixed fixture in `scripts/orion_probe/fixture.py`. No pilot selection, retuning, replacement of cases or reading private or official data. Generate training trajectories now. Defer the four reference trajectories until both sealed forecast files and their digests have been received and verified. Lock both submissions together before evaluation. Keep all four cases regardless of trigger, numerical failure, fallback or accuracy.

Report issuance and route for each request. For each arm use the issued response, omit sample zero and divide the mean squared residual by the population variance of all eight training outputs pooled across times. Give all four requests equal weight. Report mean only with complete coverage, plus median and maximum of finite scores, paired differences and failed coverage. Record the largest absolute initial-value discrepancy. Verify the reference integration with an independent implicit solver. This is one deliberately related but structurally different control. Mechanism recovery and generalization beyond this system cannot be established from it.

## Locked results

**The interval rule improved one of four forecasts.** It raised mean NMSE by 18.1% and increased the worst error. Its slightly lower median obscures the losses on three commands. Both policies issued all four forecasts with finite outputs, exact measured starts, no warnings and no fallback. This comparison concerns one new synthetic system with four commands. It provides no estimate of frequency across systems.

| Request and command | Whole-event rule | Interval rule | Interval minus whole |
|---|---:|---:|---:|
| 1. Negative pulse | 1.774081 | 2.259574 | +0.485492 |
| 2. Ramp to a positive hold | 0.135179 | 0.307716 | +0.172537 |
| 3. Positive hold, negative hold, small rise | 0.966764 | 0.525879 | −0.440885 |
| 4. Repeated reversals | 0.484257 | 0.874434 | +0.390177 |
| Mean | 0.840070 | 0.991901 | +0.151830 |
| Median | 0.725511 | 0.700156 | |
| Worst | 1.774081 | 2.259574 | |

Differences use unrounded event scores. Each score averages the 200 squared residuals after initialization and divides by the pooled training variance of 0.0087224841. The [four-panel figure](../output/orion-probe-20261220/locked/comparison.pdf) shows the commands and responses on common axes. It is generated locally along with a PNG.

The default policy used `feedback` throughout. No training event had a constant command throughout its duration. The optional rule detected oscillation within constant intervals and used `oscillator` for all four requests. The original decision and all four underlying default forecasts matched between the submissions. Their base assessment was identical and both kept new scientific hypotheses unresolved.

The negative pulse is the clearest failure. The reference oscillation first shrinks, then grows again after the pulse. Both forecasts lose its timing. As a visual illustration, at time 16 the reference is +0.134, the default is −0.040 and the interval forecast is −0.074. On request 3 the interval forecast follows the later oscillations more closely. On request 2 both methods underestimate the positive peaks. These observations describe the sealed curves and play no role in selection.

### An equation-level limitation

The generator uses a command memory and three successive relaxation stages. The final stage supplies saturating negative feedback to the first. For command $u$, measured output $y$ and time in the supplied units, the equations are

$$
\dot m=0.62(u-m),\qquad
\dot a=-a-\tanh(15y)+0.38m+0.14(u-m),\qquad
\dot b=a-b,\qquad
\dot y=b-y.
$$

All runs start at $(m,a,b)=(0,0.37,-0.21)$ and the measured $y(0)$. The signed command is linear between samples over $0\le t\le20$ with step 0.1. Only the public contract and training records were supplied to the constructor.

In the chosen interval oscillator the measured signal follows $\dot y=S(h,u)-k y$ in normalized coordinates. The hidden dynamics $h$ do not depend on $y$. For identical commands and shared hidden starts, changing only the initial reading therefore produces a difference $\Delta y(t)=e^{-kt}\Delta y(0)$. In the generator, changing the initial reading also changes $\dot a(0)$ and can shift later oscillations. This is an expressiveness limitation. All four requests have different commands, so the observed errors cannot be attributed to that limitation alone. Oscillations on constant segments justify considering an oscillator but give insufficient evidence for automatically preferring one here.

### Integrity and reproduction

Both submissions were authenticated and locked together before generating the four answers. The default and interval files were bound to their respective source identities, the request order and the same original decision. The scorer used DOP853, with integration restarted at command corners and all state values preserved. The largest absolute discrepancy with Radau was $3.82\times10^{-12}$. A separate implementation of RK4 reconstructed the drive from the exported samples with 64 substeps per sample interval. Its maximum discrepancy was $3.56\times10^{-12}$. Independent arithmetic reproduced all eight NMSEs to $2.23\times10^{-16}$ or better. Repeated scoring, the independent audit and both figure formats reproduced byte for byte. No model was retuned. No official benchmark split was accessed.

| Record | SHA-256 |
|---|---|
| Original preregistration text | `57968d3533fae60d0f5e4a14cee01500ed16599c2ed3c98a240c3ca4a88f6453` |
| Input manifest | `1a520654ddb98320360cc26c93b8b329152cbe5dbf6c38dd6b58f9fe0022c104` |
| Paired evaluation plan | `2116268dbdd7925a9e757616ca1817931cc01c4ca8e9de61c173a89d3424c5f4` |
| Scores | `d20368369ed8132a079bd603bd492364e7c0b3a51ebd39752105a66f771eee53` |
| Independent verification | `a39fbfacd15e3b8b9741e937f481c0531f1bc8d25ec03160fc765811c51d0f85` |

The preregistration digest covers the original text above the results, archived as `output/orion-probe-20261220/PREREGISTRATION.md`. Other digests are the corresponding sealed artifact identifiers. From the project environment, the following commands verify and resume the existing evaluation. The scorer requires both original submission identifiers. It rejects changed predictions or policy identities.

```bash
export PYTHONPATH=src:.
B=output/orion-probe-20261220/locked
P=output/automatic-construction-20261220/probe-fixed
python -m scripts.orion_probe.fixture --root "$B"
python -m scripts.orion_probe.score --root "$B" \
  --default "$P/whole.json" 2f76b6e0a1f7f2ca9a4d43b6713f77e80d4727e0fbd566bd74aba5f4880b02a1 \
  --intervals "$P/intervals.json" 9dc045c072e5e835e4c6cda398ed3587cb330a9d53272880cdf8c34463149f3a
python -m scripts.orion_probe.report --root "$B"
```

For an independent replication use fresh roots and generate the fixture first. Run each constructor separately before scoring. Record the two printed forecast identifiers and supply those to the scorer for the new run. Keep it separate from the original evaluation.

```bash
python -m scripts.graph_choice fit --root "$P/base" "$B/public"
python -m scripts.graph_choice predict --root "$P/base" --out "$P/whole.json" "$B/requests.json"
python -m scripts.graph_choice fit --include-intervals --root "$P/add" "$B/public"
python -m scripts.graph_choice predict --root "$P/add" --out "$P/intervals.json" "$B/requests.json"
```
