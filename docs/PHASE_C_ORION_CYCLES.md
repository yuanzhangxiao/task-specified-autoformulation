# Bounded feedback with a lagged inhibitor

## Question and scope

Can one small causal model reproduce persistent cycles under both short and sustained inputs? A command can shift the response level, change the speed of the internal dynamics and displace the system to a different part of its cycle. Treating all three as a change in frequency can fit the initial response but lose later peaks.

This is a development comparison. The [first feedback study](PHASE_C_ORION_FEEDBACK.md), [nested selection](PHASE_C_ORION_SELECTION.md) and [constrained oscillator](PHASE_C_ORION_STABILITY.md) were known when designing it. The third study substantially improved the median error. It also allowed a very large slowing on a sustained command outside the fitted range of the stored drive. That finding motivated a different mathematical family with an explicitly bounded speed multiplier and a fixed direction of the opposing coupling.

Before the new panel I used the full public training packet for exploratory model development. I tried leaky activation with delayed inhibition, a saturating forcing in an oscillator with linear damping, and versions with a fixed or command-dependent equilibrium and different clock laws. In these prototypes the model with a movable equilibrium and an even speed multiplier reached about 0.069 full-training NMSE versus 0.082 for the best fixed-equilibrium version of the same search. These exploratory fits informed the choice of family and starting regimes. No fitted point was transferred. The full training packet contains the events later omitted, so these repeats measure **development performance**. The scores cannot establish prospective generalization.

The contract requires a causal pathway through input memory, persistent coupling, nonlinear feedback and output generation. The constructor supports one signed input, one signed target, a common unobserved preparation, a measured initial target, and no auxiliaries or covariates. The caller is responsible for checking the public specification. The standalone fitter does not parse prose. The panel rejects recognized incompatible sign and path restrictions. A constant command must show at least three alternating prominent extrema in one fitting trajectory, with prominence at least 0.25 pooled fitting standard deviations. Damped ringing can satisfy that screen. A system expected to settle always at a stable fixed point is a poor candidate for this family.

## Dynamics

The variables below are signed. The memory $m$ stores a filtered command in scaled input units. Activation $x$ and its lagged inhibitor $v$ are relative to unit saturation. The measured output $y$ is in fitting standard deviations. All rates are per normalized time unit. Input $u$ is the linearly interpolated command after shifting and scaling. Define

$$
\begin{aligned}
f &= \tanh(s u)/s, & q &= f-m, & R &= 1+\eta(sm)^2,\\
\beta &= 1+\nu/a+b, & W&=\beta-1+r,\\
z&=0.98\sqrt{b/\beta}\,\tanh(c+g m),&
C&=\operatorname{atanh}(z)-(1-r)z.
\end{aligned}
$$

One ODE applies throughout each trajectory and across all schedules.

$$
\begin{aligned}
\dot m &= k q,\\
\dot x &= aR\left[\tanh\left(C+\beta x-Wv+(j+j_m m)q\right)-x\right],\\
\dot v &= \nu R(x-v)+(h+h_m m)q(1-v^2),\\
\dot y &= B+A\tanh(\alpha x+\delta+o m+p v)-\ell y.
\end{aligned}
$$

The input difference $q$ reacts immediately to a changed command and fades when the command stays fixed. A pulse can therefore shift the internal phase and leave a persistent response after the pulse ends. The stored value $m$ moves the operating point, affects the output source and controls the common speed multiplier. The latter responds to magnitude alone. The equilibrium and the output still depend on sign. Even speed modulation does **not** imply identical periods at opposite commands.

The model exports all scales, equations, bounds, roles and parameters in [model.py](../scripts/orion_cycles/model.py) and [oscillator.py](../scripts/orion_cycles/oscillator.py). It has three latent states and one measured state. The 22 estimated quantities include two shared latent initials. The preparation sets $m(0)=0$ and reuses the same $x(0),v(0)$ across events. The target starts at its supplied value. No trajectory-specific offsets or resets enter the fit.

### Why the bounds hold

All $k,a,\nu,b,r,s,A,\alpha,\ell$ are strictly positive, with $-0.5\leq\eta\leq 1.5$. The first-order filter gives $|sm|\leq1$, hence $0.5\leq R\leq2.5$. At either face $x=\pm1$, its vector field points inward. At $v=\pm1$, the transient term vanishes, leaving a term pointing toward $x$. Thus the unit square for $(x,v)$ is invariant. The output satisfies $|y(t)|\leq \max(|y(0)|,(|B|+A)/\ell)$. With finite continuous input the right-hand side is smooth in the states on this bounded set, giving a unique trajectory on every finite horizon. The off-diagonal loop derivatives satisfy $\partial\dot x/\partial v<0$ and $\partial\dot v/\partial x>0$. Numerical saturation can make the first derivative indistinguishable from zero.

At a constant command the memory tends to $f$. In the limiting planar loop $q=0$, an equilibrium requires $x=v$ and $\operatorname{atanh}(x)-(1-r)x=C$. Its left side is strictly increasing, giving the unique solution $x=v=z$. The trace and determinant of the planar linearization are

$$
\operatorname{tr} = a R (b-\beta z^2)>0,\qquad
\det = a\nu R^2 \left[r(1-z^2)+z^2\right]>0 .
$$

The equilibrium repels in this plane. The memory and readout directions remain stable. These properties neither identify the underlying device nor certify a particular oscillation period, phase, observable amplitude or unique attracting cycle. For example, a trajectory initialized at the equilibrium of the limiting loop can remain there.

## Estimation and numerical checks

Use fitting rows alone to center $u$ at its average initial level and divide by the largest absolute excursion. Center $y$ by the pooled fitting mean and divide by the pooled population SD. Scale time by the ratio of that SD to RMS output derivative, bounded between 1/64 and one median event duration. Use the [earlier orientation rule](PHASE_C_ORION_SELECTION.md). The code uses empirical odd moments to orient signs. Under exact symmetry the default orientation can break sign equivariance. Input corners remain explicit on every grid.

A common schedule with different measured starts isolates $\ell$ if output differences follow the same exponential at all sampled times. Use that estimate only when positive, within bounds and consistent to $10^{-6}$ in the normalized ratio for every pair. Otherwise jointly estimate the rate. This is a consequence of the proposed readout with shared latent preparation. It does not exclude different underlying explanations.

### Extracting information about the source

Write $\dot y=S-\ell y$. Over an interval of width $h$ the integrating factor gives its exact exponentially weighted mean source

$$
\bar S_i = \ell\left(y_i+\frac{y_{i+1}-y_i}{1-\exp(-\ell h)}\right).
$$

For a given decay and exact measurements, a value outside $[B-A,B+A]$ is incompatible with an exact match by that readout. We record the excess and report residuals. Short intervals can amplify observation noise. This diagnostic does not by itself reject a model. In one initialization route we also apply the same linear operator to errors and their Jacobians, anchoring the rate at the beginning of each stage. The contribution is removed before judging an endpoint. The interval formula needs no third derivatives and does not mix successive events.

### Search and comparison

Use analytic sensitivities through knot-aligned RK4 and bounded trust-region least squares. The [search](../scripts/orion_cycles/search.py) runs 12 paths. Each begins with three secondary gains fixed to zero, gets up to 490 evaluations in that space, then up to 310 with those gains free. If the decay passes the paired-start check it stays fixed.

| Paths | Initialization and temporary fitting criterion |
|---:|---|
| 4 | Direct full-duration waveform fitting with two relative rate regimes and both transient directions |
| 4 | Same starts with a temporary activation correction proportional to the smoothed output slope discrepancy, decreased to zero |
| 2 | Progressively longer fractions of every trajectory, both transient directions |
| 2 | Progressive duration with a temporary interval-source residual and a common initial point estimated by locally inverting a provisional output law using smoothed slopes and curvature |

Only complete rollouts with both temporary corrections set to zero enter the candidate list. Up to three distinct endpoints receive 320 additional evaluations each on the doubled grid. The maximum is 10,560 optimizer evaluations per fit, excluding separate replays and reference fitting. A budget endpoint may be retained. A convergence flag for the complete model requires successful local termination with all applicable coordinates free. There is no global-optimality claim.

The primary choice uses the same training criterion as v3, the sum of equal-event normalized waveform MSE, mean squared output change under ±2.5% command rescaling, and a squared penalty for excursions beyond the fitting range padded by 0.5 SD under two synthetic constant extremes. The candidate must show a numerical effect from the command, memory, memory-to-loop path, excitation, restoration and generation. All sampled states must agree on separate fine grids within $10^{-5}$ scaled units, with the output also within $10^{-3}$ of the doubled training grid. These are numerical activity and replay checks. They do not confer scientific approval.

Controls are the lowest training MSE from the search, the lowest training MSE among direct paths alone, the independent linear predictor, and the previous frozen development forecasts. Direct-only uses fewer starts. Neither that comparison nor earlier studies isolate the effect of one component at matched total cost.

## Reuse

```python
from pathlib import Path
from scripts.orion_cycles import fit, predict
from autoformalism.research.integrated_forecast import inputs

model = fit(fitting_rows, checkpoint=Path("output/my-cycle-fit"))
predicted = predict(model, inputs(row))
```

The prediction API accepts time, inputs, measured initial targets, empty auxiliaries and empty covariates. It rejects a full target history. Use a separate checkpoint directory per independent fitting set. Restarting with the same arguments verifies saved stages. Changed input, code or bound receipts fail closed.

The panel opens the public prompt and training rows in each supplied directory. The names below locate files only. Use a fresh output directory and repeat the same commands for a cached resume.

```bash
export PYTHONPATH=src:. PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
PUBLIC=artifacts/phase-c-development-final-v2/public
P1="$PUBLIC/phase_c_alien_device_unknown_device_mechanism_canonical_functional_hard_reset_v1"
P2="$PUBLIC/phase_c_anonymous_system_task_canonical_opaque_hard_reset_v1"
ROOT=output/cycle-reproduction
.venv/bin/python -m scripts.orion_cycles fit --workers 4 --root "$ROOT" "$P1" "$P2"
.venv/bin/python -m scripts.orion_cycles freeze --root "$ROOT" "$P1" "$P2"
.venv/bin/python -m scripts.orion_cycles score --root "$ROOT" "$P1" "$P2"
```

Scores use the four earlier identifier-only folds and omit the initial reading from error. Divide each event's MSE by the population variance of the fitting outputs, then average equally over omitted events. The full fit is separate. There is no fallback or post-hoc model mixing. Every decision and forecast must be sealed before score access. The supplementary matched controls use the same procedure as v3 and were specified in the local declaration before fitting.

## Locked development results

Both prompts produced identical models and scores. They represent **16 distinct events**, each omitted exactly once per prompt. The bounded cycle gave the lowest mean of the comparisons below. Its largest error exceeded that of the linear reference. The strongest improvement was on a sustained drive, while a shorter pulse remained difficult.

| Forecast | Mean NMSE | Median NMSE | Worst NMSE | Lower than linear |
|---|---:|---:|---:|---:|
| Bounded cycle, primary | **0.39611** | **0.12575** | 2.55109 | 15/16 |
| Same search, lowest training loss | 0.41237 | 0.23669 | 2.55111 | 14/16 |
| Direct starts, lowest training loss | 0.40587 | 0.23669 | 2.55111 | 14/16 |
| V3 constrained oscillator | 0.71584 | 0.15975 | 3.67413 | 11/16 |
| Linear reference | 0.84680 | 0.77992 | **1.48698** | — |

The primary improved on v3 for 12/16 events, on the v2 nested ODE for 14/16, and on the earlier fixed additive control for 13/16. That control averaged 0.61851. The primary beat direct-only and loss-only on just six events each despite better means. The source-initialized path never supplied the winning endpoint here. The small advantage in the mean over the direct starts cannot establish that individual continuation procedures improve generic predictions.

| Fitting set | Retained path | Fitting NMSE | Omitted cycle | Omitted v3 | Omitted linear | Complete local convergence |
|---|---|---:|---:|---:|---:|---|
| Full training | Synchronized | 0.06204 | — | — | — | Yes |
| Fold 0 | Synchronized | 0.03703 | 0.28895 | 0.22292 | 0.73742 | No |
| Fold 1 | Direct | 0.04049 | 0.96043 | 2.16730 | 1.18717 | Yes |
| Fold 2 | Synchronized | 0.05645 | 0.22692 | 0.28875 | 0.73037 | No |
| Fold 3 | Direct | 0.09865 | 0.10813 | 0.18438 | 0.73225 | Restricted only |

Folds 0 and 2 retained checkpoints that reached their evaluation limit. The retained fold 3 point satisfied the optimizer's local tolerance while three secondary gains were still fixed. The full model and fold 1 reported local success with active bounds. The full model's readout range missed 20.7% of the source intervals by more than $10^{-6}$ in normalized source units. Even with a good waveform, exact interpolation by those fitted parameters is inconsistent with the interval check.

### Where the improvement came from

In fold 1, both the short and sustained negative inputs use the **same fitted equations and initial preparation**. The following numerical explanations are retrospective. No label influenced the choice between fitted endpoints in that fold.

* **Sustained drive, `train_005`.** NMSE fell from 3.67413 to 0.08392. The observation peaks occurred at 20.7, 37.0 and 54.6. V4 predicted 21.7, 38.0 and 54.4. V3 produced one prominent peak in that interval. At the sustained input of −0.75 the v4 clock multiplier approaches 1.545 and the activation rest point shifts from −0.385 to 0.430. A separate integration with the memory fixed at its limiting value gave a period of about 16.47 time units versus 24.85 at zero input. Those are simulated cycle periods measured between late upward crossings of the rest point. They agree substantially better with the observed peak spacing than the slowing in v3.
* **Short pulse, `train_002`.** NMSE rose from 2.45924 to 2.55109. This was the one loss against linear and accounted for 40% of total cycle error. The command returned to zero at time 12. The fitted activation was already positive then and the follower continued to rise. By time 18 the memory had almost returned to zero, but the follower contributed about 1.13 to the readout argument through its gain of 2.52, compared with 0.12 from activation and about −0.002 from memory. The source stayed high. The model generated a large peak at 21.7, followed by one at 46.8. The observed output had only one prominent peak after the pulse, at 39.9. The equation overstates the persistence of the pulse-triggered response.
* **First-response sign, `train_006`.** The initial downward deviation reached 0.191 training SD in the forecast, while the observation reached only 0.059 SD downward before turning upward. This changed which direction first crossed the 0.10 SD threshold. It was a response-amplitude and timing error. The two peak times were still close to the observed ones.
* **Repeated forcing, `train_008`.** Despite improving NMSE from 1.753 to 0.905, the forecast had three prominent peaks against six observed. Frequency tracking under rapid forcing remains an issue.

The first threshold direction agreed on 12/13 matched commands, versus 13/13 for v3 and 4/13 for linear. Mean absolute first-response lag errors were 0.765, 0.423 and 3.938 time units respectively. In contrast, late-half RMSE averaged 0.586 fitting SD for the bounded cycle, 0.802 for v3 and 0.995 for linear. Mean turn-sequence discrepancy fell from 0.1153 for v3 to 0.0941. The discrepancy uses the same monotone matching of prominent like-kind turns as v3. All three constant-command trajectories retained two prominent peaks and two troughs, with 97–100% of observed late span.

### Verification and handoff

The two panels took 1,600 seconds for fitting on up to four local workers. Per prompt, the five fits used 38,174 optimizer evaluations, including 13,219 direct, 12,988 synchronized, 6,601 progressive and 5,366 source-path evaluations. Diagnostic replays are additional. Each full fit used 8,426 evaluations. Independent translation into DOP853 with steps split at all input corners agreed with the primary forecasts within $4.30\times10^{-6}$ fitting SD on omitted events and $3.10\times10^{-7}$ on full replay. The independent check verified all fitting sets, ranking criteria, 32 reference predictions, denominators and scores. Cached resume on two workers reproduced the decision, forecast and score receipts.

| Artifact | Content digest |
|---|---|
| Decisions | `2c350cc74a89e20c84d5da228fdedf774975376d7ac3af474d870c555e60d5a1` |
| Predictions | `286e429ecf92573f074690bf1367c0f9c6e35a341bfd6fd683da7917fd00e17b` |
| Matched controls | `e8ff16904d7539d5528fb9e7b2b513da0f5174c741f7fec1a81357e0a9168327` |
| Scores | `ee896508d466846f14c973fce19cab9d38cffece4559e25f04e17a938c093f38` |
| Independent replay | `ceb3ba4b0448efba9a7c743f4d21473aac55c2af6359583b05473bcf86c6ddd4` |

The local development directory `output/orion-cycles-20261220/` contains `all-events.pdf`, `trajectories.pdf`, `verified.log`, `plateaus.json`, `shape.json` and `paired.json`. The all-event plot includes all failures. The four-curve example repeats the earlier study's example set. These exploratory artifacts stay outside Git. No official validation or test split was opened.
