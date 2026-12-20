# Signed nonlinear feedback under a shared preparation

## Scope

This constructor proposes an interpretable family for one signed dynamic target with one external command, a common latent preparation, a measured output start, continuous piecewise-linear inputs, and a required path through memory and nonlinear feedback. A persistent opposing pair can oscillate even when the command becomes constant. A collection of independent positive-rate linear filters returns toward a fixed state under that condition. This difference motivates the experiment.

The caller is responsible for confirming the prompt contract. The direct numerical API accepts training rows alone and cannot adjudicate natural-language requirements. The panel driver rejects a recognized incompatible sign or input ban. It is intended only for packets already routed to this contract. There is no general-purpose scientific approval here. The model assumes a signed output, no supplied auxiliaries or covariates, and at least two events with at least five increasing samples each. Unknown inputs, extra channels, missing excitation, inconsistent grids within an event or constant outputs can cause rejection. Grids and lengths may differ between events.

```python
from pathlib import Path
from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release.release import packet
from scripts.orion_feedback import fit, predict

text, rows = packet(Path(public_directory))
# The caller checks the prose contract before selecting this family.
model = fit(rows, checkpoint=Path(fit_directory))
curve = predict(model, inputs(rows[0]))  # replay using the measured start only
```

The fitted dictionary is JSON serializable. Its seal binds the parameter names, values, scales, equations, roles, constraints, solver receipt and replay checks. Changing a fitted value invalidates the receipt. Prediction accepts a singleton with exactly time, inputs, initial, auxiliaries and covariates. It rejects future target arrays. No event identifier, channel spelling, packet label or input table position selects a template, initial parameter value or score. The unique declared input and target fill their roles. Training rows are put in canonical numerical order for reproducible floating-point reductions.

## Equations

Let the time unit be the ratio of pooled target standard deviation to the root mean square of the measured derivative, clipped between one sixty-fourth and one median duration. Use $s=(t-t_0)/T$. Center the command at the mean starting input, divide by the maximum absolute deviation from that center, and call the result $u$. Denote the target in pooled training standard deviation units about the training mean by $y$. These are shared scale constants. Every fitting subset recomputes them.

The latent variables are a leaky memory $m$, a signed activation $a$ and its opposing recovery $r$. Dots mean differentiation with respect to $s$.

$$
\begin{aligned}
\dot m &= k_m(u-m),\\
\dot a &= b+\ell a+q a^2-d a^3-r+g m
          + E m^2 + F m a + G(u-m),\\
\dot r &= c a-vr+j m,\\
\dot y &= B+A\tanh(a+Hr+I m)-k_y y.
\end{aligned}
$$

The **additive** candidate fixes $E,F,G,H,I$ to zero. The **modulated** candidate also estimates them. They allow curvature in stored drive, a command-dependent activation slope, a response to command changes and extra readout paths. This comparison tests the five terms as a group. Both models contain nonlinear feedback. Both use $m(0)=0$, one shared fitted pair $a(0),r(0)$, and each event's measured $y(0)$. In raw units the forecast is the training mean plus the training standard deviation times $y$. The 14 or 19 estimated constants include the two shared initials. Parameter bounds in normalized units are listed in each model and in [dynamics.py](../scripts/orion_feedback/dynamics.py).

**Why bounded trajectories are plausible.** For bounded inputs, the leaky memory is bounded. In the energy $V=(a^2+r^2/c)/2$ the cross terms cancel. Its derivative contains $-d a^4-(v/c)r^2$, with $d,v,c>0$. All remaining terms are bounded-coefficient polynomials of degree at most three in $a$ and at most one in $r$, with no mixed activation–recovery term left. Outside a sufficiently large ball the derivative is negative. A bounded saturating drive and $k_y>0$ then bound $y$. Smooth state dependence and continuous forcing give unique solutions. This permits oscillations and multiple attracting regimes. The result gives no guarantee of a particular equilibrium, global parameter identifiability or protection from numerical error.

## Fitting and diagnosis

1. For every matched pair with the same grid and input and a start difference of at least $10^{-5}$ normalized units, the family predicts $\Delta y(s)/\Delta y(0)=\exp(-k_y s)$. Fit a common log slope through the origin using positive ratios above $10^{-5}$. Retain the rate only if it lies in the allowed interval and the maximum absolute discrepancy in the ratio over **every** matched sample is at most $10^{-6}$. Otherwise estimate it jointly. The matched-start argument tests this family assumption on the available data.
2. Smooth training derivatives on regular grids or use numerical gradients otherwise. Estimate the drive from $y'+k_y y$. Invert a provisional saturating readout and integrate the memory and conditional recovery terms. A linear least-squares projection of the resulting activation derivative supplies a start for direct shooting. No derivative is provided to prediction. Activation and recovery initials are always shared.
3. Use three dimensionless recovery-rate starts (0.25, 1, 4). Each projection uses memory rate 4, then launches at rates 4 and 8. Both families receive exactly the same six starts in their common coordinates. The extended coordinates start at zero. Bounded SciPy trust-region least squares uses exact CasADi forward sensitivities of knot-aligned RK4. The objective gives each event equal weight and omits its known initial point. Each start gets at most 105 residual evaluations. The best finite point per family gets at most 235 more with twice the subdivisions. Maximum total across both families is 1,730 evaluations per fitting subset. This counts optimizer calls, excluding derivative initialization, replay and diagnostics.
4. Rank endpoints on the same finer grid. For each candidate check the actual input effect, frozen memory, and sensitivity to a 5% attenuation of either cubic damping or opposing recovery gain. Also cut every path from memory into the activator and recovery while keeping instantaneous and direct readout paths. Compare the effect of that cut with and without each attenuation. Require all seven training response RMS differences to exceed $10^{-5}$ output standard deviations. This checks that the feedback loop actually receives memory. It rules out a disconnected autonomous oscillator plus a direct command readout. These finite perturbations are diagnostics on the observed training paths, without a population guarantee.
5. Scalar replay includes every command corner. Each normalized interval uses at least one coarse step of length at most 1/32. The returned solution always uses eight subdivisions per coarse step. Check it against four, or sixteen when needed, to within $10^{-5}$ normalized units and require agreement with the finer training integration within $10^{-3}$. There is no sign clipping. Reject a nonfinite, excessively large, unresolved or structurally inactive solution. The first qualifying endpoint per family enters the comparison. Prefer the smaller family when within 5% of the best replay NMSE. Solver termination is reported separately from these numerical checks. A capped fit is a bounded search result.
6. The linear control uses the original [response reference](../scripts/forecast_all/reference.py) with its own event-omission selection of filter count and ridge strength. It supplies a forecast comparison only. It cannot substitute for the required feedback path.

## Development protocol

The family was devised using the public specification and exploratory **full training** diagnostics. Exploration compared a cubic response with a linear readout, saturating output, several initialization and continuation strategies, and additional memory interactions. The full training signatures motivated testing signed oscillatory responses, shared-start decay and readout saturation. No simulator, hidden state, reference coefficient, official validation or test set was used. The exact complement exercise measures retrospective training-event transfer after that development. It is not a new independent benchmark. The two prompts are analyzed separately and can describe the same numerical events.

Public packets enter through `release.packet`. Use `parents.manifest` and `parents.complement` for the full fit and four identifier-only folds in each packet. Parameter estimation and model selection use only the complement for each fold. The full fit never initializes a complement. Keep all choices in `decisions.json`, then seal the complete set of singleton predictions in `predictions.json` before creating `scores.json`. On each omitted event, compute the mean squared error after the known start divided by the fitting complement's pooled target population variance. Summaries report event counts and leave the mean undefined on partial coverage.

The CLI uses one to three workers. Fit checkpoints include code, source, runtime, training and stage identities. Repeat an interrupted command unchanged to resume. Existing incompatible plans or modified sealed files are rejected. Use a fresh output root for a new run. Install the repository's CasADi and development extras for the fitter and tests.

```bash
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
pub=artifacts/phase-c-development-final-v2/public
root=output/orion-feedback-20261220/panel-v1
packets=(
  "$pub/phase_c_alien_device_unknown_device_mechanism_canonical_functional_hard_reset_v1"
  "$pub/phase_c_anonymous_system_task_canonical_opaque_hard_reset_v1"
)
python -m scripts.orion_feedback fit --workers 3 --root "$root" "${packets[@]}"
python -m scripts.orion_feedback freeze --root "$root" "${packets[@]}"
python -m scripts.orion_feedback score --root "$root" "${packets[@]}"
```

## Locked development results

The full and four complement fits on each prompt produced the same fitted model dictionaries for the two prompt variants. There are 16 distinct schedules, not 32 independent observations. All fits chose the modulated model on training error. All omitted schedules were forecast by every arm.

| Model | Full fit NMSE | Omitted mean | Omitted median | Worst | Wins vs linear |
|---|---:|---:|---:|---:|---:|
| Linear reference | — | 0.84680 | 0.77992 | 1.48698 | — |
| Additive feedback | 0.2641 | 0.61851 | 0.34892 | 2.48807 | 11/16 |
| Selected modulated feedback | 0.1212 | 1.00333 | 0.50365 | 6.51026 | 11/16 |

**The automatic selector lost on mean NMSE.** The additive alternative improved the mean but was never selected. Treat its result as an ablation. Fold 1 combined a training NMSE of 0.06867 with an omitted mean of 3.05566. It contributed 76.1% of summed selected-model loss. The selected forecasts lost to linear on train_002, train_005, train_006, train_008 and train_013. All five selected fits per prompt exhausted their optimizer limits. Three of five additive fits per prompt reported convergence. An independent DOP853 integration split at each input knot agreed with selected forecasts and full-fit replays to within 9.3e-7 training standard deviations. This supports numerical replay accuracy while leaving optimization reliability unresolved.

### Response timing and oscillations

Before opening the omitted scores, a diagnostic fixed a detectable response at the first absolute output change of 0.10 training standard deviations relative to a matched constant-command event with the same measured start. Lag is measured from the start of the first changing segment with a linearly interpolated crossing. Simulate both schedules under the same complement model. Ten of the 13 controls belonged to that fitting subset, so this is a descriptive response diagnostic. Every arm crossed on all 13 pairs.

| Model | Correct first direction | Mean absolute lag error in time units | Mean last-half RMSE in training SD, all 16 |
|---|---:|---:|---:|
| Linear reference | 4/13 | 3.938 | 0.995 |
| Additive feedback | 11/13 | 1.057 | 0.792 |
| Selected feedback | 10/13 | 1.796 | 0.930 |

The selected model still missed the first direction on train_004, train_006 and train_007. Under each of three constant-command preparations, the observations showed two peaks and two troughs with prominence of at least 0.25 training standard deviations. Linear forecasts had none. The selected model recovered the repeated oscillations with final-half spans of 86–87% of the observed spans and one extra early peak on train_015. These three trajectories share a command and therefore give limited evidence of transfer.

### Inspecting the worst miss

In train_005, a sustained command drove the fitted memory to −0.742, below its minimum of −0.300 across the fitting complement. It spent about 77% of sampled times outside its fitted range. This is an extrapolation of the learned state even though the instantaneous command was within range. The coefficient of activation near zero is 0.266 − 4.230 m, and the memory readout adds −0.786 m inside the saturation. Both increase as memory becomes negative. At a constant command of −0.75, solve the stationary equations for this fit. The modulated model has a locally attracting equilibrium at output 16.59, compared with 2.79 for the additive fit. At time 60 the selected output was 16.30 against an observation of 1.66. The readout can be bounded and still be badly wrong. This diagnosis does not establish that one individual term caused the entire error.

### Reproducibility

The initial CLI attempt failed at macOS worker startup before any fit. Moving the worker function to an importable module fixed the launch. The successful three-worker campaign took 134 seconds for ten fits. Full fits took 47–50 seconds, complements 27–36 seconds. Combined optimizer evaluations per distinct full fit and four complements were 1,703, 1,508, 1,371, 1,730 and 1,487, respectively.

| Stage | Artifact SHA-256 |
|---|---|
| All decisions | fc43d8cbc934ce55cc6176e6b9c28011e8c06a18a9401b282868a3301462590f |
| Predictions | cc805c29a2448e73349e1c2c0945e20d5fda3d977c0b6f50b84713e72098205d |
| Matched control predictions | 041bfcaf80ca100480385991b73e81005559ff14d6da6bb5e9594c1883d1a993 |
| Scores | ead558f07e99859c932b2524a7a7c77f5dc6ad682662071141d15c1ce92037cb |

Local artifacts are in `output/orion-feedback-20261220/`. See `response-diagnostics.png`, `all-omissions.png`, `panel-v1/scores.json`, `shape_scores.json` and `recomputed.log`. The panel had no official validation or test access. The next comparison uses nested training folds and keeps these results fixed.
