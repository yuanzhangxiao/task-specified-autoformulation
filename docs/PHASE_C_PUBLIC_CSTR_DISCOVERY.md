# Can the procedure generate the reactant balance on CSTR-easy?

In the [previous experiment](PHASE_C_CSTR_SHAPE_REVISION.md), Codex wrote the reactant-balance option into the candidate library. The runtime generated compatible channel pairs, fitted the coefficients and chose the winning pair. Neither GPT-OSS-20B nor the search algorithm originated that operator.

This experiment starts with the public target, supplied channels, declared units and training events. The numerical constructor receives no initial equation, prior parameters, simulated reaction rates, mechanism labels, or previous fits. It builds the dependencies and the equation together. The search vocabulary was designed with knowledge of the earlier experiment. This tests automatic construction within that vocabulary on a familiar task.

## Methods

On each sampled interval, the constructor predicts the change in an observed target. Candidate columns are the duration, integrals of individual signal levels, integrals of differences between any two signals with the same declared units, and optionally the change in any supplied signal. Integrals use the trapezoidal rule at this screening step. Adding a change in an arbitrary supplied signal permits a transformed state. For example, an equation with a term multiplying the change in X can integrate Z = Y − g X and reconstruct Y from Z and current X. Initialization uses measured Y(0) and X(0). The forecast code integrates the scalar affine equation on each piecewise-linear supplied interval. It has no argument for subsequent observed target values.

The search enumerates every support of one to four columns, checks rank, and groups equivalent parameterizations. It screens by interval regression and refits six shortlisted structures per vocabulary by whole-event rollouts, with up to 30 nonlinear least-squares evaluations per structure. Coefficients are globally shared. The starting model is the one with lowest fitting rollout loss, with ties broken by size and identifier. Separate discovery, confirmation and development metrics use the target standard deviation from the corresponding fitting events. The study compares the following decisions.

- **Ordinary start.** Construct the first model from levels and same-unit differences.
- **Protected revision.** Start from the ordinary model. Give the existing revision controller either the ordinary vocabulary or the vocabulary with signal changes. Require a repeated discovery failure to adopt an edit.
- **Full vocabulary from the start.** Apply the same initial-model selection rule to the vocabulary with signal changes. This comparison was added after inspecting the training-only stopping decision and frozen before forecasting development validation. It tests generation independently of the decision to request a repair.

The public task permits the reactant concentration and jacket temperature throughout the forecast horizon. The constructor handles one observed target in a finite affine family. It neither simulates the concentration from the feed alone nor searches general nonlinear chemical kinetics.

## Revision algorithm

```text
Build and fit a starting model on eight training events.
Measure excursion, turns, timing, ending level and late change on four discovery events.
If no target-feature pair fails on at least two events, keep the starting model.
Otherwise choose the most recurrent failure and rank generated alternatives by
    repairs of that failure, preservation of earlier passes, and forecast error.
Advance up to two different equations per vocabulary and refit on twelve events.
On four separate confirmation events, require at least two repairs, zero lost passes,
    and an increase in mean NMSE of at most 0.01 per target.
Refit on all sixteen and recheck protections. Freeze the model before validation.
```

The confirmation score for each displayed model uses coefficients fitted on twelve events. The official development forecast uses the sixteen-event refit. Passing requires every applicable shape check on every event and mean NMSE ≤ 0.10 on each evaluation panel.

## Results

| Decision | Support combinations enumerated | Confirmation | Mean confirmation NMSE | Development validation | Mean validation NMSE |
|---|---:|---:|---:|---:|---:|
| Ordinary start | 1,470 | 4/4 | 0.001918 | 4/4 | 0.001192 |
| Protected revision, either vocabulary | Same starting equation retained | 4/4 | 0.001918 | 4/4 | 0.001192 |
| Full vocabulary from the start | 5,035 | 4/4 | 8.2245 × 10⁻⁸ | 4/4 | 2.8332 × 10⁻⁸ |

The ordinary starting model missed the excursion and the prominent turns on discovery event `train_013`. None of those features failed on another discovery event. Both revision policies stopped as specified. The independent full-vocabulary start generated the following equation, expressed with positive fitted gains.

```text
dT/dt = 1.00516 (Tf − T) + 2.51314 (Tj − T) + 80.41859 (Cf − C) − 80.01710 dC/dt
```

The first two terms correspond to feed transport and jacket exchange. The last two together infer heat release from reactant inflow minus accumulation. The post-selection audit verifies that the four-dimensional equation family is exactly equivalent to the previous reactant balance. Three bases of temperature differences span the same space. Naming the physical contributions relies on public channel roles. Four additional fitting runs replaced every channel name with a shuffled anonymous identifier while retaining the units. All four recovered the same equation family and signs after decoding. The physical balance remains distinguishable from a different predictor with a good fit. The ordinary model used jacket-feed temperature in its fourth term and also met the forecast criteria. These are previously used development schedules. The final test was kept closed.

An independent DOP853 integration of the direct temperature equation agreed with the coordinate-transformed forecast to within 2.2 × 10⁻¹² K on all four validation schedules. Their temperature RMSE ranged from 0.00011 to 0.00159 K. [Independent rollout receipt](../output/cstr-public-discovery-final/independent-rollout.json)

[Per-event curves and structural audit](../output/cstr-public-discovery-final/REPORT.html) · [Frozen decisions](../output/cstr-public-discovery-final/frozen.json)

## Independent 20B proposals

ACES job `2459075` completed in 3 minutes 43 seconds. The five independent seeds received the same public prompt and 14 aligned measurements from each of the eight fitting events. All five replies ended normally, passed JSON schema validation, and matched their saved request and response digests. Total reported use was 36,690 tokens.

All five proposals distinguished feed transport, reaction heat and jacket exchange in the stated temperature balance. **Zero of five** inferred reaction heat from measured reactant inflow minus accumulation. **Zero of five** evolved reactant concentration through a forward equation sharing a reaction rate with the temperature equation.

| Seeds | Proposed reaction heat | Equation-level finding |
|---|---|---|
| 101, 103, 104 | Proportional to supplied concentration, $hC$ | Seeds 101 and 103 specified positive heat release. Seed 104 allowed either sign. |
| 100 | Arrhenius rate times supplied concentration | Its stated exothermic sign makes the written reaction term cool the reactor. It also included an empty differential-state record. |
| 102 | Arrhenius rate times supplied concentration in the model explanation | Its differential equation evaluates every input and state at the initial time. The algebraic record instead gives a temperature equation driven by current values. These imply different forecasts. |

The public task permits kinetics based on supplied concentration. The more specific recovery question asks whether the proposer discovers the temperature contribution $c(C_f-C)-k\dot C$. Five draws from this prompt support a statement about the observed generation yield. The study did not fit these five replies or use their validation performance for selection. The algorithmic comparison above used every fitting interval.

[Five proposals, their exact equations and the per-seed audit](../output/cstr-public-proposals-20b-v1/REPORT.html)

## Reproduce

From the checkout, run the following.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_public_cstr_discovery --training-only
.venv/bin/python -m scripts.run_public_cstr_discovery
.venv/bin/python -m scripts.audit_public_cstr_discovery
```

The separate GPT-OSS-20B generation experiment sends the public task and aligned numerical excerpts from the same eight fitting events. Each of five independent seeds can write its own equations. The classification criterion is stored outside the messages. It distinguishes direct reconstruction of heat release from a coupled forward model that supplies its own reaction rate. This is a test of mechanism generation. The model sees a sampled numerical packet while the algorithm uses every fitting interval. The commands below prepare and submit the five requests, check the queue, and retrieve responses.

```bash
.venv/bin/python -m scripts.cstr_public_proposals submit
.venv/bin/python -m scripts.cstr_public_proposals status
.venv/bin/python -m scripts.cstr_public_proposals fetch
```

## Fitted forecasts of the five 20B proposals

The earlier researcher-supplied option bundled a concentration balance. The later scalar constructor made both of its ingredients available separately. It considered differences between **any** two same-unit channels and the change in **any** supplied channel. The winning combination had two thermal exchange terms and the following reaction-heat contribution to the temperature derivative.

```text
q = 80.41859 (Cf - C) - 80.01710 dC/dt
```

For a well-mixed tank with feed exchange rate D and disappearance rate r, the reactant balance is dC/dt = D(Cf - C) - r. Multiplying the inferred r by the heat released per unit concentration explains the two fitted coefficients of q. Rapid accumulation leaves less reactant disappearance to attribute to reaction. The constructor represents the concentration change using the transformed state Z = T + 80.01710 C, so a forecast uses current supplied C and an ODE for Z. The 20B requests contained neither a menu of terms nor this transformation.

We fitted every declared temperature equation using the public CSTR-easy training set. Seeds 101 and 103 have identical equations and parameter signs, so they share a fit. For seed 100 we retained the negative sign it called exothermic and its positive-sign alternative. For seed 102 we fitted the literal equation, which freezes all RHS arguments at their initial values, and the time-varying equation in the other record. We fixed those interpretations by matching each archived response to a reviewed numerical transcription. All candidates use one shared parameter vector across events, measured initial temperature and the supplied trajectories. No target temperatures after initialization enter a forecast.

Each interpretation used three deterministic starts and up to 30 whole-trajectory least-squares evaluations per start, plus training-only initialization and Jacobian evaluations. The confirmation fit used 12 training events and forecast the remaining four. The final fit used all 16 training events. We froze all coefficients before scoring the four public development-validation events. Fitting minimizes the equally weighted mean of event MSEs, scaled by the pooled training temperature variance. The prior algorithmic fits used per-event scaling during optimization. All rows below use identical validation events and scoring. Temperature RMSE is the arithmetic mean of the four event RMSEs.

| Equation interpretation | Seeds | Confirmation NMSE | Validation NMSE | Validation RMSE (K) | Validation events passing all shape checks |
|---|---|---:|---:|---:|---:|
| Positive heat proportional to C | 101, 103 | 0.31084 | 0.53802 | 4.228 | 0/4 |
| Signed heat proportional to C | 104 | 0.31084 | 0.53802 | 4.228 | 0/4 |
| Positive Arrhenius heat using current values | 102 and seed 100 positive-sign alternative | 0.33282 | 0.53802 | 4.228 | 0/4 |
| Negative Arrhenius heat using current values | 100, stated exothermic sign | 0.29640 | 0.46213 | 3.965 | 0/4 |
| Initial values on the entire Arrhenius RHS | 102, literal differential record | 0.30273 | 0.41164 | 3.779 | 0/4 |
| Archived algorithm, levels and differences | — | 0.001918 | 0.001192 | 0.214 | 4/4 |
| Archived algorithm, levels, differences and increments | — | 8.22 × 10⁻⁸ | 2.83 × 10⁻⁸ | 0.000836 | 4/4 |

On the two-peak schedule, `val_002`, observed temperature spanned 12.03 K. The fitted 20B models spanned 0.09–2.21 K, while the reactant-balance model reproduced a 12.03 K excursion. Allowing a signed linear heat coefficient selected the same positive gain, and the positive Arrhenius fit on all 16 events reached effectively zero temperature sensitivity. The three validation forecasts consequently coincide to plotting resolution. A training start with a stronger Arrhenius dependence fit measured increments closely and produced unstable free rollouts. The fitted results do not establish global optimality.

Two interpretations also have parameter-independent error bounds on these validation events. With negative reaction heat, a positive-temperature forecast cannot exceed the greatest initial, feed or jacket temperature reached so far when concentration is nonnegative. On `val_003` the largest violation of that upper bound is 7.68 K. Even granting the literal initial-value equation a separate optimal slope on every validation event, its straight lines cannot reproduce the observed turning points. The resulting lower bounds on mean NMSE are 0.33238 for negative heat and 0.31443 for those independently chosen lines. In fact, all four validation events have identical initial arguments. Shared coefficients force the same line on all four, which strengthens the literal equation’s lower bound to 0.38572. Independent integration reproduced every frozen validation curve within 10⁻¹⁰ K.

[Forecast plots and per-event scores](../output/cstr-20b-forecast-fits-v1/REPORT.html) · [Fitted parameters](../output/cstr-20b-forecast-fits-v1/frozen.json) · [Independent numerical audit](../output/cstr-20b-forecast-fits-v1/audit.json)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.fit_cstr_20b_forecasts --training-only
.venv/bin/python -m scripts.fit_cstr_20b_forecasts
.venv/bin/python -m scripts.audit_cstr_20b_forecasts
.venv/bin/python -m scripts.report_cstr_20b_forecasts
```
