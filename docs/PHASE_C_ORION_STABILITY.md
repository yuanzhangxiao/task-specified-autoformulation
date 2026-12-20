# Self-sustained feedback under changing commands

## Question

A persistent oscillator may fit the first turn of a response and then lose a cycle, acquire the wrong phase, or drift toward a false plateau. Can one interpretable ODE preserve the cyclic behavior and improve the whole trajectory, including under sustained commands?

This is an independent development study. [V1](PHASE_C_ORION_FEEDBACK.md) selected the more flexible model by training error and lost to the linear reference on omitted events. [V2](PHASE_C_ORION_SELECTION.md) used nested omissions, still selected that model in the most difficult fold, and also lost. The earlier worst failure involved a sustained command outside the training range of the fitted memory. These findings motivated the present structure, initialization and stress tests. We knew those outcomes when designing this study. The methods and evaluation were fixed before this study's outer fits. The four folds remain development diagnostics.

### Contract

The caller routes an eligible public contract with one signed input, one signed output, a shared unobserved preparation and a measured initial target value. The requested pathway links memory, persistent coupling, nonlinear feedback and output generation. No auxiliary channel or covariate is used. A constant command must show at least three alternating extrema having prominence of at least 0.25 pooled response SD in a single fitting trajectory. This is evidence for considering a sustained oscillator. Damped ringing can also pass this screen. If the contract permits permanent quiescence, the restriction below may be inappropriate.

The standalone fit function cannot interpret prose. A caller must check scientific eligibility. The panel reuses the existing input and domain checks and rejects recognized incompatible sign requirements or input prohibitions. Unspecified domains can pass that check. Neither an active numerical pathway nor a low error constitutes independent scientific approval.

## A single driven oscillator

Scale time by the ratio of output population SD to RMS derivative, bounded between 1/64 and one median duration. Center the command at its mean initial level and divide by its maximum excursion from that center. Center the output at its pooled fitting mean and divide by its population SD. Use the [v2 orientation convention](PHASE_C_ORION_SELECTION.md). At prediction time use exactly those fitting units. Interpolate the command linearly between consecutive supplied knots before any nonlinear transformation.

Let $u$ be the normalized command and $y$ the normalized measured output. A dot is a derivative in scaled time. The signed states $m,x,v$ are stored drive, activation, and recovery. Define

$$
\begin{aligned}
f&=\tanh(g u)/g,& q&=f-m,\\
D&=d\exp(1.2\tanh(t_m m)),&
W&=w^2\exp(1.6\tanh(s_m m)),\\
P&=0.995(W+pD/3)\tanh(b+c m).
\end{aligned}
$$

The ODE is

$$
\begin{aligned}
\dot m &= k q,\\
\dot x &= D x(1-x^2/3) + p x + v + h q,\\
\dot v &= -[W+p(p+D)]x -p v + P + (j+e_m m+e_x x)q,\\
\dot y &= B+A\tanh(\alpha x+\delta+o m+r v)-\ell y .
\end{aligned}
$$

Every event begins with $m=0$, the same fitted $x_0,v_0$ and its own measured $y_0$. Rates $k,\ell,d,w,p,g$ and gains $A,\alpha$ are strictly positive. All bounds, ordered coefficient names, equations, units and orientations are stored in each export. There are 22 estimated constants including the two hidden initials. When matched initial differences identify $\ell$ by the v1 exponential contrast check, that estimate remains fixed and the remaining 21 constants are optimized jointly. This is a four-state model with several interactions. Its parsimony relative to smaller alternatives is an empirical question.

A change in command produces an immediate difference $q$ from the stored drive. This difference acts on both activation and recovery and decays when command and memory agree. The memory continues to affect the equilibrium shift and the strength of feedback. The saturating readout combines the three hidden states and leaks toward a bounded range. The recovery term opposes activation under sustained commands. During transients, $e_x q$ can modify or reverse the instantaneous effect of activation on recovery.

### What is guaranteed

Under a constant command the memory tends to $f$ and $q$ tends to zero. In the limiting activation and recovery plane every equilibrium satisfies

$$
W x_*+pD x_*^3/3=P .
$$

The left side is strictly increasing and the drive bound implies $|x_*|<1$. There is exactly one equilibrium. The trace and determinant of the planar Jacobian there are $D(1-x_*^2)>0$ and $W+pD x_*^2>0$. The equilibrium repels in this plane. The full equilibrium has stable memory and output directions, so it is a saddle. This excludes the particular failure mode of a locally attracting fixed point after the memory has settled. It does not guarantee a unique limit cycle, correct phase, visible oscillation amplitude or good extrapolation.

For bounded commands, $m$ is bounded and all coefficients acting on $x,v$ are bounded. In the derivative of $(x^2+v^2)/2$, the negative terms include $-D x^4/3$ and $-p v^2$. Mixed products and linear terms can be bounded by a fraction of $p v^2$ plus a quadratic polynomial in $|x|$. Since $D$ stays positive and bounded away from zero, energy decreases outside a sufficiently large ball. The output has bounded production and positive decay. With the smooth state dependence and continuous input this gives unique bounded trajectories. The code checks numerical accuracy separately.

## Fitting

Use bounded least squares with exact sensitivities of the RK4 steps. Limit the scaled step to 1/32 and split at every command knot. Allocate equal weight to each event, distribute it evenly over its samples after the measured start, and keep all initial states shared except measured $y_0$. Initial values of the unobserved states never depend on the event identifier or future observations.

The first 19 coordinates are free subject to the matched-decay check. Each path has an initial budget of 525 evaluations. All start from dimensionless seeds, including two opposite signs of the transient response. The methods are

- **Direct**, two starts at memory rate 1.5. Fit the full free trajectories from the beginning.
- **Synchronized**, two starts at memory rate 1.5. Temporarily add $\lambda (\widehat{\dot y}-F_y)/(A\alpha)$ to the activation equation, where $F_y$ is the predicted output derivative. Estimate the observed slope on the fitting trajectories alone. Reduce $\lambda$ through 4, 1.65, 0.8, 0.45, 0.22, 0.10 and zero, with a cap of 75 evaluations per stage. This can help align cycles during initialization. It never appears in a candidate for selection or prediction.
- **Progressive**, four starts crossing signs with memory rates 1.5 and 4. Fit increasingly long fractions of each duration, 0.28, 0.38, 0.48, 0.62, 0.75, 0.88 and 1, with the same stage caps. Each prefix begins at the true start. Only residuals within the current fraction enter the objective. The simulator still checks that the full response is finite.

All paths can then optimize the recovery readout gain for 180 more evaluations and release the last two interactions with the transient command for another 250. The earlier coordinates remain adjustable. Save complete free endpoints from each of these stages. A capped solution may qualify numerically with its lack of optimizer convergence recorded. Discard auxiliary fits with nonzero correction or incomplete horizons. At half the maximum integration step, polish the best endpoint by each ranking below for up to 320 evaluations, skipping duplicate winners. Retain the earlier endpoints as well. The maximum is 8,600 nonlinear function evaluations per fitting set.

### Endpoint rankings

1. **Direct** considers only free direct endpoints and minimizes training NMSE.
2. **Loss only** minimizes training NMSE over all free endpoints.
3. **Primary** minimizes training NMSE plus the two following stress penalties. Each is in squared fitting SD units.
   - Replay each fitting command after multiplying its normalized values by 0.975 and 1.025. Average the squared change from the unperturbed response over both variants, with equal weight per event.
   - Replay sustained normalized commands of −1 and +1 from the fitting median initial output for one median duration. Average the squared distance beyond the observed fitting range padded by 0.5 SD. No synthetic target trajectory is assumed.

All three use the same four-state family. The two pooled rankings see the same polished candidates. The direct comparator has fewer starts. These comparisons measure search strategies and cannot isolate the causal effect of continuation at equal aggregate cost. The fixed numerical reference runs its original internal event omissions independently. The stress weights and perturbations are engineering choices, with no confidence-level interpretation. A legitimately sensitive or extrapolative system may be penalized.

Require a training RMS effect exceeding $10^{-5}$ SD for removing the command, freezing memory, cutting the net memory-to-loop terms while retaining the direct readout path, and perturbing self-excitation, frequency and output amplitude. These are joint sensitivity checks. For example, varying frequency also changes $P$. Verify output replay independently with scalar RK4 at eightfold resolution against fourfold or sixteenfold resolution within $10^{-5}$ SD, and on training data against the twofold fitting mesh within $10^{-3}$ SD. The check covers returned outputs. It does not certify hidden states or the stress probes.

## Replay and evaluation

```python
from pathlib import Path
from scripts.orion_stability import fit, predict
from autoformalism.research.integrated_forecast import inputs

response_model = fit(rows, checkpoint=Path("output/my-stable-loop"))
curve = predict(response_model, inputs(row))
```

The fit requires the eligible public training row schema. The forecast accepts exactly the time grid, input samples, measured initial value, empty auxiliary and empty covariate maps. Changing a parameter without updating its receipt is rejected. Prediction uses the same exported ODE for all requests and will fail explicitly on an invalid request or unresolved integration.

Use a fresh output directory for a new experiment. An interrupted run resumes from the same directory under unchanged code and numerical environment. The method binds fitting inputs, main code, dependency hashes, environment and per-stage checkpoints. It does not package an entire operating system or transitive dependency tree. Use the repository environment with NumPy, SciPy and CasADi.

```bash
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
pub=artifacts/phase-c-development-final-v2/public
root=output/orion-stability-20261220/panel
packets=(
  "$pub/phase_c_alien_device_unknown_device_mechanism_canonical_functional_hard_reset_v1"
  "$pub/phase_c_anonymous_system_task_canonical_opaque_hard_reset_v1"
)
python -m scripts.orion_stability fit --workers 4 --root "$root" "${packets[@]}"
python -m scripts.orion_stability freeze --root "$root" "${packets[@]}"
python -m scripts.orion_stability score --root "$root" "${packets[@]}"
```

The full fit and four exact outer fitting complements are rebuilt separately on both prompts. No model, scale, seed fitted to data or evaluation score is shared across the fits. First seal all decisions, then all singleton forecasts, then score the omitted training events together. Each event's NMSE is the mean squared error after the known first value divided by the population variance of the corresponding fitting complement. The headline measure is an equal-event mean with full coverage required. Median, worst and wins use the stated coverage.

The implementation was developed using unpartitioned training fits. We explored derivative inversion, cubic and resonant oscillators, different drive laws and warm starts before fixing this particular family. The prototype scripts under the local output directory are exploratory and supply no parameters to the panel. The sign screen, constants, model class and objective draw on this development experience. They are fixed across the two variants and all five fitting sets per variant. This provides an engineering test of the mechanism, not a blind confirmation of the design.

### Separate waveform audit

The audit under `output/orion-stability-20261220/` records comparisons on the sealed panel. It cannot change any choice. It uses the same first-response contrast as v1 and v2. When a matching constant command has the same grid and measured start, forecast that command using the same fold's model. Measure first passage of the absolute contrast through 0.10 fitting SD, interpolating between consecutive samples. Some matches are in the fitting complement, so this is descriptive. Late RMSE is computed in fitting SD units on the final half of each duration and averaged across events.

For a second timing check, detect both peaks and troughs with 0.25 fitting SD prominence. Match extrema of the same type in chronological order by dynamic programming. A pair costs twice the absolute time difference divided by total event duration. An unmatched extremum costs one. Divide minimum total cost by the sum of observed and predicted extrema counts, assigning zero when neither has extrema. Average across all events. This bounded timing discrepancy counts missed cycles and spurious cycles. It measures alignment at the sampled resolution and does not identify the oscillator's internal phase.

## Results

Both public prompts gave identical fitted model dictionaries and scores. There are 16 distinct events. All four arms covered every event. All 32 reference forecasts matched the earlier frozen values exactly.

| Method | Mean NMSE | Median | Worst | Wins over linear | Timing discrepancy |
|---|---:|---:|---:|---:|---:|
| Linear reference | 0.84680 | 0.77992 | 1.48698 | — | 0.544 |
| Earlier additive alone | **0.61851** | 0.34892 | 2.48807 | 11 | 0.233 |
| V1 automatic | 1.00333 | 0.50365 | 6.51026 | 11 | 0.246 |
| V2 automatic | 1.06425 | 0.55042 | 6.51026 | 9 | 0.282 |
| Constrained loop, direct | 0.79115 | 0.49065 | 3.67428 | 10 | 0.152 |
| Constrained loop, pooled on loss | 0.72386 | 0.23208 | 3.67428 | 11 | 0.132 |
| Constrained loop, primary | **0.71584** | **0.15975** | 3.67413 | 11 | **0.115** |

The primary mean improved 15.5% over linear and 32.7% over v2. The earlier fixed additive model still has the lowest mean. The primary model improved on v2 in eight events and worsened in eight. Compared with pooling on loss alone the stress penalty reduced mean NMSE by only 0.00802, helping seven events and hurting nine. The results favor the improved waveform fit and further work on tail risk. They do not establish a broadly superior ranking rule.

| Subset | Start route retained | Fitting NMSE | Solver success | Omitted primary | Omitted linear |
|---|---|---:|---|---:|---:|
| Full training | Direct | 0.10628 | Yes | — | — |
| Fold 0 | Synchronized | 0.07588 | No | 0.22292 | 0.73742 |
| Fold 1 | Direct | 0.01385 | Yes | 2.16730 | 1.18717 |
| Fold 2 | Synchronized | 0.10947 | Yes | 0.28875 | 0.73037 |
| Fold 3 | Progressive | 0.10408 | Yes | 0.18438 | 0.73225 |

All five primary endpoints had at least one active bound. Only the fold 0 endpoint reached its budget without reported convergence. On all 16 events used for fitting, the lower-loss endpoint achieved 0.08441 with a squared command-change penalty of 0.10468. The primary choice gave up some training accuracy for a penalty of 0.00044 and no plateau excess. This comparison involves two fits on the same data and gives no new generalization estimate.

### Timing and the remaining error

The primary choice recovered the first direction on 13 of 13 matched commands, versus 11 for v2 and four for linear. Mean absolute first-response lag error was 0.423 time units, compared with 1.019 and 3.938. The primary model reproduced two peaks and two troughs on each constant-command event with 91–97% of the observed late span. Late-half RMSE across all events averaged 0.802 training SD, compared with 0.967 for v2, 0.995 for linear and 0.792 for additive.

Fold 1 contributed 75.7% of total loss despite the smallest fitting NMSE. Its four events and `train_001` were the five losses against linear. On `train_005`, the supplied command stayed at −0.75 from time 8 through 59.9. Its time-average was −0.65 while the lowest time-average among this fold's fitting schedules was −0.067. The observed contrast first crossed 0.10 SD at lag 2.76 and the prediction at 2.32, both in the correct direction. The earlier false plateau disappeared. However, the predicted trough at 46.4 reached −10.66 while the observed trough at 46.2 was −0.43. Whole-event NMSE fell from 6.510 to 3.674, still far above linear at 1.416 and additive at 0.204.

The equations help explain this. Under a sustained command of −0.75 the fold's limiting stored drive is −0.453. Relative to zero drive, $D$ drops from 0.796 to 0.278 and $W$ from 0.514 to 0.178. The imaginary part of the limiting planar eigenvalues implies a local rotation timescale $2\pi T/\sqrt{\det-\operatorname{tr}^2/4}$ of about 57.9 time units versus 24.5 at zero drive, where $T$ is the fitted time scale. This is a local linearization at a repeller. It need not equal the nonlinear cycle period. The model permits a pronounced slowing under sustained input. The observed late peaks are only about 17.6 time units apart. The output-range stress penalty cannot detect such an error when oscillations stay largely within range. Small perturbations of the available training commands also leave the missing sustained regime untested.

### Verification and costs

The two prompts each required 26,794 optimizer evaluations over the five fits, including 8,347 direct, 4,485 synchronized and 13,962 progressive path evaluations. Combined fitting took 727 seconds with up to four CPU workers. The full fit took 5,524 evaluations per prompt. Independent DOP853 integration split at every command knot reproduced primary forecasts to within $2.7\times 10^{-7}$ fitting SD for omissions and $6.7\times 10^{-7}$ SD for full replay. The sampled local activation-to-recovery derivatives were negative in these independent replays. This does not prove the sign on arbitrary commands. The optimizer and replay checks do not establish global optimality.

The same decision, forecast and score digests were reproduced on cached, two-worker resume. The matched controls were sealed before scoring.

| Receipt | Content digest |
|---|---|
| Decisions | `c07fac45e545039b9c369ab1eb994b5cab3f61824f8461a383222892f93f32b1` |
| Predictions | `18d3232aadfa468bdb0cbe826e446862259af0bf73ce76ab37022d52ae5f7cb3` |
| Matched controls | `590fccd572674f9a9cb81d00d8a8921bb59a196fed1b9228425b246dd6c177bd` |
| Scores | `05f7b5fcd6a8a309756c93cc29f1fb6ceb61ce617e2eeb6e772ab16265623bb4` |
| Independent replay | `829b1b7fe7f26ccfb1d18574c68a2a1c0c2b674b7b8a8d7f6bf943954ae5c6c3` |

The local output directory contains `trajectories.png`, `all-events.png`, `verified.log`, `shape.json`, and `paired.json`. These are development artifacts. No official validation or test trajectory entered this work.
