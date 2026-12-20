# Choosing a nonlinear feedback model with whole-event omissions

## Question and scope

Can we select one nonlinear ODE that generalizes to new input schedules using only the events supplied for fitting? The [first study](PHASE_C_ORION_FEEDBACK.md) chose a modulated loop on every fitting subset. Its mean omitted-event NMSE was 1.00333, worse than the linear reference at 0.84680. The simpler additive loop scored 0.61851 as an ablation. This motivated a change to **how candidates are compared**. Both original models, their optimization settings, the linear reference, and the original predictions remain frozen.

This is a second development experiment on the same public training events. The original outer errors were already known when this experiment was designed. All new choices below use their own fitting complements. The repeated panel gives a retrospective check of the rule. A prospective claim requires fresh systems or a later independent evaluation.

The caller first checks that the public specification permits one signed command, one signed dynamic target, a common hidden preparation, input memory and nonlinear feedback. The API uses just those role-tagged training rows. It cannot determine applicability from natural language. The panel checks the existing sign and permitted-input interpretation. A structural candidate has pathway and numerical evidence on the supplied trajectories. It still needs scientific assessment. Every forecast uses a supplied target start and piecewise-linear command through the supplied knots. No future observations, auxiliary channels or event-specific fitted hidden starts are allowed.

## Frozen rules

1. Use the same full fitting set and four outer complements from `cross_response.parents`. Each complement gets its own nested selection, independently of the full fit. The full fit is the deployable result on all supplied events and contributes no outer score.
2. Within that set, group exact repeated commands and zero-reflected commands on aligned time grids. Express time relative to each start and divide by the longest duration. Divide command by the maximum absolute input, orient by the first largest-magnitude sample, then round both normalized arrays to units of $10^{-10}$. Group by a digest of those arrays. Process groups largest first with digest tie breaks. Assign each whole group to the least populated of three folds with fixed fold-index tie breaks. This uses only supplied schedules. Grouping by sign does not assume sign symmetry of responses.
3. For each inner complement and the refit, estimate every model from scratch. Recompute scales, evidence from matched starts, warm starts, nonlinear parameters and the reference's own leave-one-event-out ridge and filter selection on that subset alone. Each fitting subset must have at least two events, a varying command, and nonconstant output. Fewer than three command groups or an unusable subset stops that run. An optimizer reaching its budget remains distinct from a failed replay.
4. For event $i$ held inside the outer training set, score
   $$L_i=\frac{1}{(n_i-1)s_{-b(i)}^2}\sum_{j=1}^{n_i-1}(\hat y_{ij}-y_{ij})^2.$$
   Here $b(i)$ is its inner block, index zero is the supplied initial value, and $s_{-b(i)}$ is the population SD over all fitting samples in the inner complement. Average equally across events, including when folds have different sizes. Require a finite prediction for every inner event and a qualified refit on the outer fitting set. Any missing arm is reported. No incomplete arm can win.
5. Choose the lower mean among the two original ODEs, breaking exact ties by fewer estimated coefficients. The separate numerical recommendation switches to the linear reference only for a strictly lower inner mean or if both ODEs are unavailable. No graph claim follows from that switch. No forecast-dependent switching is allowed. A secondary comparison repeats the same rule after adding the phase family below. There is no blending.
6. Lock every choice first, then predict every omitted event from its singleton request. Seal all arms together before scoring. Outer NMSE uses the same formula with the outer fitting SD. Report coverage, event mean, median, worst and paired wins. A missing prediction leaves the overall mean undefined. Timing and waveform diagnostics are descriptive and never feed the selector.

## Independent phase alternative

A nonlinear activator can settle to a steady state when a command pushes it out of an oscillatory regime. A different assumption is that a self-sustained oscillator changes speed while its radius remains fixed. With $x=\cos\theta$, $q=\sin\theta$ and a dot in the normalized time units of the first study, use

$$
\begin{aligned}
\dot m&=k(u-m),\\
F&=c x + s q +m(f+g m+v x+z q)+(u-m)(a x+r q),\\
\dot\theta&=\omega\exp(\tanh F),\\
\dot y&=b+A\tanh(h x+j m)-d y .
\end{aligned}
$$

The memory starts at zero, the initial phase is shared, and the measured target supplies its own start. The equivalent coupled pair obeys $\dot x=-q\dot\theta$, $\dot q=x\dot\theta$, so $x^2+q^2=1$. Angular speed stays in $[\omega/e,e\omega]$. A bounded input gives bounded memory and the positive output decay bounds the readout. This excludes arrest of the phase. It cannot guarantee correct timing, identifiable hidden coordinates, or a substantial observed amplitude. It can be a poor assumption for transient ringing.

Require three alternating extrema with prominence at least 0.25 fitting SD in one training trajectory. Use the first resolved odd moment among powers 3, 1, 5 to orient each normalized channel, defaulting to positive orientation if all magnitudes are at most $10^{-10}$. The orientation is inverted on output. Changes of units, renamed channels and sign reversals have synthetic checks. Symmetric distributions, discretization, threshold ties and local solvers preclude a general invariance guarantee. Blocks reflect commands about zero. An arbitrary offset can change the split.

Estimate a frequency by weighted harmonic regression on the inferred drive $\dot y+d y$. Try 81 logarithmically spaced frequencies covering at least one cycle per typical window up to 4 in scaled units. Scale row weights by $[n_i(0.05+\operatorname{mean}(u_i^2))]^{-1/2}$ for initialization alone. Fit four starts crossing memory rate 0.5 or 3 with this frequency or 1.25 times it, clipped to the box. Use up to 75 least-squares evaluations per start and 160 on a finer grid from the best start. Fit 16 constants, with the same exact matched-start decay screen as before. The two original families each retain six starts of 105 evaluations and 235 for polishing. Total nonlinear caps are 865 per original family and 460 for the phase candidate, per subset. Reference work and replay are additional.

Use RK4 steps at each command knot with maximum normalized step 1/32, halved for polishing. Rank all endpoints on the same finer grid. Require a change greater than $10^{-5}$ SD in weighted training RMS in each of four deletion checks for memory, angular feedback, the net memory-to-phase path and command influence. The net cut preserves the direct command terms and any direct readout path. Require scalar replay at eightfold resolution to agree with fourfold or sixteenfold resolution within $10^{-5}$ SD and with the fitting simulation within $10^{-3}$ SD. These are finite observations of activity and replay consistency. They do not prove unique causal pathways or statistical identification.

## Reproduce

Use the project environment with CasADi, SciPy and NumPy installed. Keep the same numerical runtime for a resume. The package has no dependency on a stored fit from the previous experiment.

```python
from pathlib import Path
from scripts.orion_selection import fit, predict
from autoformalism.research.integrated_forecast import inputs

bundle = fit(rows, checkpoint=Path("output/my-nested-fit"))
# Products are ode, numerical, expanded and expanded_numerical.
arm = bundle["choices"]["ode"]
if arm is not None:
    model = bundle["models"][arm]
    forecast = predict(bundle, inputs(row), product="ode")
```

```bash
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
pub=artifacts/phase-c-development-final-v2/public
root=output/orion-selection-20261220/panel
packets=(
  "$pub/phase_c_alien_device_unknown_device_mechanism_canonical_functional_hard_reset_v1"
  "$pub/phase_c_anonymous_system_task_canonical_opaque_hard_reset_v1"
)
python -m scripts.orion_selection fit --workers 3 --root "$root" "${packets[@]}"
python -m scripts.orion_selection freeze --root "$root" "${packets[@]}"
python -m scripts.orion_selection score --root "$root" "${packets[@]}"
```

Repeat each command unchanged to resume. The fit stage also supports precomputing the two original families and reference via `python -m scripts.orion_selection.base --workers 3 --root "$root/original" "${packets[@]}"`. That stage was run first in this study. The final fit verifies its seals. Each receipt binds subset content, method hashes, numerical runtime, optimizer stages, and selection evidence. The panel checks the stage histories before prediction and scoring. Use a different root if methods or fitting data change. A prediction request for an abstention raises an error.

## Locked results from public training omissions

**Keep the selector experimental.** It picked the additive model with all training events available. The four omitted-event comparisons still gave worse mean NMSE than v1 and the numerical reference. Every arm issued all 16 forecasts per prompt. The two prompts produced equal refitted model dictionaries and equal event scores, so these are 16 distinct events.

| Policy or fixed family | Mean NMSE | Median | Worst | Wins vs linear |
|---|---:|---:|---:|---:|
| Linear reference | 0.84680 | 0.77992 | 1.48698 | — |
| Additive only | 0.61851 | 0.34892 | 2.48807 | 11/16 |
| Modulated only, also v1 | 1.00333 | 0.50365 | 6.51026 | 11/16 |
| Bounded phase only | 0.90366 | 0.44574 | 2.73058 | 10/16 |
| Nested ODE selection | 1.06425 | 0.55042 | 6.51026 | 9/16 |

The linear fallback and the phase alternative never won an inner comparison. Consequently all four selection products made identical forecasts here. The additive-only row measures a fixed family and cannot be credited to the selector. Relative to v1, the new policy improved four events, worsened four and left eight unchanged.

| Fitting complement | Inner additive | Inner modulated | Inner phase | Inner linear | Chosen ODE | Outer chosen | Outer linear |
|---|---:|---:|---:|---:|---|---:|---:|
| Full training | 0.7600 | 0.9253 | 0.8765 | 0.9969 | Additive | — | — |
| Fold 0 | 1.0660 | 0.6744 | 1.1595 | 1.2003 | Modulated | 0.2966 | 0.7374 |
| Fold 1 | 0.5049 | 0.3952 | 0.4997 | 0.8243 | Modulated | 3.0557 | 1.1872 |
| Fold 2 | 0.8058 | 1.7231 | 1.2342 | 0.8704 | Additive | 0.6441 | 0.7304 |
| Fold 3 | 0.7646 | 1.3174 | 1.0309 | 1.0258 | Additive | 0.2606 | 0.7323 |

The inner scores rank candidates within each row. They do not estimate the error of the full-data refit on a new distribution.

### Why the failure survived cross-fitting

Fold 1 accounts for 71.8% of total selected loss. The modulated loop won two inner blocks and lost one. Its inner means were 0.200, 0.461 and 0.524, compared with 0.352, 0.318 and 0.844 for additive. The fitted normalized memory reached only −0.300 on the 12 fitting events. On the omitted `train_005` schedule it reached −0.742. The first significant change had the correct sign and a lag of 3.53 versus 2.76 observed. Late in the event the forecast rose to 16.30 while the observation ended at 1.66. This one trajectory contributed 38.2% of total selected loss. Its NMSE was 6.510 for modulated, 0.204 for additive, 1.645 for phase and 1.416 for linear. Cross-fitting among the available schedules did not demonstrate reliability at the larger sustained negative drive.

The phase model maintained rotation but missed waveform and timing. The additive model also had a major failure on another schedule in this fold, with NMSE 2.488 on `train_002`. In fold 2 a single inner block with modulated NMSE 4.101 contributed strongly to the decision to switch to additive. The outer fold then favored modulated, 0.325 versus 0.644. Risks of extrapolation and sensitivity to the available training subset both matter.

### What did improve

The same descriptive diagnostics as v1 compared first responses on 13 input changes with a time- and start-matched constant command. Use the same fitted model for both predictions. Measure the first absolute difference reaching 0.10 outer-fitting SD with linear interpolation from the last knot before departure. Ten matched controls belonged to the corresponding fitting sets. These paired diagnostics are dependent and secondary.

| Method | First direction correct | Mean absolute lag error | Mean late-half RMSE in SD units over all 16 |
|---|---:|---:|---:|
| Linear | 4/13 | 3.94 | 0.995 |
| Additive | 11/13 | 1.06 | 0.792 |
| v1 | 10/13 | 1.80 | 0.930 |
| Phase | 11/13 | 1.60 | 0.985 |
| Nested ODE | 11/13 | 1.02 | 0.967 |

Under each of the three constant commands, the nested ODE reproduced two prominent peaks and two troughs at the 0.25 SD prominence threshold. Its late peak-to-trough span was 83–86% of the observed span. Linear produced no prominent extrema and retained at most 3.2% of the span. The phase alternative recovered 52–75% and produced an extra peak twice. An earlier response or persistent oscillation alone cannot certify an accurate trajectory.

### Reliability and cost

Only fold 3 reported solver convergence for the chosen ODE. The other three outer choices and the full-data choice reached the 235-evaluation polishing cap. On fold 1 the six preliminary modulated fits ranged from 0.072 to 0.726 training NMSE with median 0.085. None of those six converged by its stopping test. The chosen polished fit reached 0.0687. The corresponding preliminary additive range was 0.195–0.221. These comparisons use only fits on the same 12 events and do not identify a global optimum.

Each prompt used 20 independent fitting sets with a total of 14,176 additive, 15,375 modulated and 5,736 phase optimizer evaluations. Both prompts together took approximately 349 seconds for the original families plus reference and 65 seconds for the phase fits and selection, with up to three local workers and single-thread BLAS. Times exclude development, tests and downstream audits. Independent DOP853 integration split at every command knot agreed with phase predictions to within $2.8\times10^{-7}$ fitting SD on the omissions and $1.6\times10^{-6}$ on full-fit replays. All original-family and linear omitted forecasts matched v1 exactly. A two-worker resume reproduced every seal.

| Receipt | Content digest |
|---|---|
| Original stage | `dca9de544c399c6e25163966fe7a16b04c94ed9836ac4552fac9620ad823f810` |
| Decisions | `0a9da7d55e5312f6a764404e80d0862be88c0691577d6a9716e9535591039d8b` |
| Predictions | `601d724134d2742cff43368167083cfa024f8f2489d596eb8e57735e8f4cf93f` |
| Matched control predictions | `0f4e7e63ef68b503a893b79a80ba9847aa5bc02129eda190c83b43a4710987c6` |
| Scores | `924e6da9fecc8dfed6d7772e5dcef802b9bcbbd0d3f9393d3c3c422d20f59cac` |

The core CLI reproduces the panel decisions, predictions and scores. The matched curves, independent replay, training-start diagnostics and figures are separate local audits under `output/orion-selection-20261220/`. No validation or test records were used.

### Recommendation

Preserve both the structural model and the numerical alternative. Before promoting an automatic selection rule, test a separate training-only reliability signal for schedules outside fitted memory support. One option is to hold out extreme signed accumulated commands as groups at several time scales and report the range of forecasts across well-fitting starts. Predefine the rule and evaluate on new systems. These results give no basis for always forcing the additive family or changing the forecast after observing a large error.
