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
