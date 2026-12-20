# Where should a forced oscillator remember its input?

This is a bounded follow-up to the [four-state cycle study](PHASE_C_ORION_CYCLES.md). The hypothesis is that the same measured signal can require a quick reaction to a change and a slower adjustment to sustained drive. The constructor tests whether fitting errors support a single second memory and which equation should receive it. The unit of selection is an entire fitted model shared by all future requests.

This is development work. The previous training omissions, including poor extrapolation on brief commands, informed the question. I also exercised the local screen on the unpartitioned public training packet before fixing this run. No coefficients or fitting decisions flow from that fit to a complement. Reusing these events limits any claim about new data.

## Public interface

Use a public contract with one signed input, one signed target, continuous linear interpolation between input knots, a common hidden preparation, a measured initial output and no additional dynamic channels. This is a specialized family for contracts that allow that causal link. The caller must establish the contract. The CLI checks public role permission and target domain, but it does not interpret all possible prose. The fitting code requires excitation and evidence of oscillation under constant drive, with at least three alternating extrema prominent by 0.25 fitting SD.

```python
from pathlib import Path
from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release.release import packet
from scripts.orion_memory import fit, predict

prompt, rows = packet(Path(public_folder))
model = fit(rows, checkpoint=Path(new_checkpoint))
response = predict(model, inputs(request_row))
```

This runs the parent from scratch. Optional `parent_checkpoint=path` points to a completed v4 fit directory for the identical fitting rows. The loader checks the fitting row digest, runtime, source identity, policy, stage receipts and stable export. All revised stages are written under the new checkpoint. Each saved response accepts only input channels, time, measured starts, covariates and auxiliaries in the request schema. No future target is accepted. Predictors and sensitivity calculations use the same input interpolation. Parameter or equation changes invalidate the prediction seal.

## Candidate family

In the normalized signed coordinates of the parent, let \(f=\tanh(su)/s\), \(q=f-m\) and \(\dot m=kq\). The baseline contains a bounded activating state \(x\), a lagged opposing state \(v\) and a measured output \(y\). Keep its rates, scale conventions and parameter bounds. A proposal adds just

\[
\dot h=\lambda(d-h),\quad h(0)=0,\qquad d\in\{m,m^2,q^2\}.
\]

The candidate driver represents the signed store, stored intensity or squared input mismatch. The added coefficient is \(g\in[-8,8]\) and \(\lambda\in[0.04,12]\) in normalized inverse time. An additional rate can coincide with another one. The procedure does not assert two separately identified physical time constants.

| Attachment | Single change |
| --- | --- |
| Activation | Add \(L\) to the drive inside the activation nonlinearity |
| Inhibition | Add \(L(1-v^2)\) to the opposing state's derivative |
| Clock | Multiply both terms containing the common loop speed by \(1+\tfrac12\tanh L\) |
| Production | Add \(L\) inside the saturating output source |

Here \(L=gh\) for the clock and for all squared-mismatch proposals. Otherwise \(L=g(d-h)\). Constant input removes the innovation and the mismatch after relaxation. A stored clock can still change the steady cycle speed. Setting \(g=0\) recovers the parent's input-output map exactly. There is no extra independent start, instantaneous state reset or event-specific readout.

The filter is a positive exponential average with a shared zero start. Its value stays inside the convex hull of zero and past driver values. The existing box \(|sm|,|x|,|v|\le 1\) is forward invariant because the activation saturates, the added inhibitor flux vanishes on the boundary and clock factors remain positive. The output has a bounded source and positive decay. Under a constant command the limiting planar loop retains the parent's unique repelling equilibrium. At that point the extra clock multiplies the trace by a positive factor and determinant by its square. Both memory directions and the output have negative diagonal rates in block order. This does not establish a unique stable limit cycle, correct phase or identifiability.

## How the revision is proposed

1. Take the unchanged stable fit and at most one alternative from a different numerical start, ranked by the earlier command-perturbation risk. Only complete, free, fitting-set trajectories can be starts. Preserve the measured-start decay if public matched starts determined it.
2. Detect repeated discrepancies on at least two distinct fitting schedules. On each waveform, measure the RMS residual on the faster half of observations ranked by absolute observed slope, and its component along the observed slope vector. Trigger if the former exceeds 0.10 SD or the latter exceeds 0.05 SD. This can trigger on magnitude errors too. It does not diagnose phase error uniquely.
3. Evaluate 12 attachment choices at rates \(k/8,k/2,2k\), clipped to the declared interval. At zero new gain compute the output derivative \(h_g\) with respect to gain, the old free-parameter Jacobian \(J\) and residual \(r\). All use the square roots of equal-event, equal-sample-within-event weights. Scale the columns of \(J\) to one tenth of each allowed coordinate width. Remove locally reproducible change with
   \[
   c=(J^\top J+0.02^2 I)^{-1}J^\top h_g,\qquad z=h_g-Jc.
   \]
   The implementation uses a thin SVD. The lag-rate derivative is zero at zero gain. Initialize a nonzero gain and compensate old coordinates before nonlinear refinement.
4. Combine equal-grid, identical-command events into groups including distinct measured starts. For group \(i\), estimate a scalar correction from every other group,
   \[
   g_{-i}=\operatorname{clip}_{[-4,4]}\frac{-\sum_{j\ne i}r_j^\top z_j}{10^{-4}+\sum_{j\ne i}\|z_j\|^2},
   \qquad D_i=\|r_i\|^2-\|r_i+z_i g_{-i}\|^2.
   \]
   Require positive total and at least two positive group improvements, each beyond \(\max(10^{-10},10^{-5}\|r\|^2)\), and a nonnegligible pooled gain. The parent and projection already saw all fitting rows. This is a local consistency diagnostic, with no independent validation interpretation. Keep the best rate per edge and up to four distinct edges by total improvement per start.
5. Jointly refit each proposed graph by box-constrained trust-region least squares on complete free trajectories. Include a soft penalty on already-good events. Cap each edit at 240 evaluations. A separate continuation of the unchanged graph gets up to 960 evaluations per start. Equal ceilings permit different realized costs. The two-stage automatic policy considers both pools, so its total work includes both. The original v4 fitting work is shared. New optimization costs exclude derivative screening, additional replay and certification.
6. Compare with the unchanged parent on fitting responses. Whenever parent event NMSE is at most 0.10, require the new event error to stay at most \(1.25 E+0.01\). For every same-grid, same-measured-start fitting pair with equal initial command and different waveforms, protect a correct first contrast exceeding 0.10 SD within 5% horizon timing error. Keep the direction and allow at most 2.5% horizon additional timing error. The soft penalty starts at \(1.15 E+0.006\) on good event MSE, with weight nine on squared excess RMS. The final checks run on two grids. These protections cover the designated training conditions only.
7. Reuse v4 risk, the sum of mean training NMSE, output sensitivity to ±2.5% command rescaling, and squared excess outside the training output range padded by half an SD under constant signed extremes. Continue the old graph only if both risk and training error improve. Add a state only if a qualified proposal also beats that protected incumbent in training error and reduces its risk by more than 5%. Keep an independent diagnostic of the lowest-risk numerically qualified edit before the final protection and margin vetoes. It shares the penalty during fitting. Never substitute this diagnostic for the primary forecast.

The estimator uses one RK4 interval per supplied segment or finer steps at most 1/32 normalized time. Screening derivatives propagate through the integrator. Finalists undergo numerical checks of command, memory, loop and production effects, and the new edge where applicable. Sampled effects above the threshold are local numerical evidence only. Refined forecasts use eight subdivisions with a four- or sixteen-subdivision check of all modeled states within \(10^{-5}\). A discrepancy above \(10^{-3}\) in the target between the risk grid and refined fitting replay disqualifies the finalist. A numerical convergence flag is recorded independently of selection. It is possible to select a qualified, capped fit.

## Reproduction

Use the same public packets and the same identifier-only whole-event complements as v4. From a project environment with CasADi and SciPy, select two public directories in `P1` and `P2`, then run

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ROOT=output/orion-memory-20261220/panel
BASE=output/orion-cycles-20261220/panel
python -m scripts.orion_memory fit --root "$ROOT" --base "$BASE" --workers 2 "$P1" "$P2"
python -m scripts.orion_memory freeze --root "$ROOT" --base "$BASE" "$P1" "$P2"
python -m scripts.orion_memory score --root "$ROOT" --base "$BASE" "$P1" "$P2"
```

Omit `--base` in all stages and choose a fresh root to regenerate v4 first. With verified parents, the study opens only their fitting receipts. The CLI requires all decisions before forecasts and all issued or failed forecasts before scoring. The local study additionally locks same-start constant-input controls with a separate script between freeze and score. That local check and the independent DOP853 audit are supplementary to the CLI. The primary loss is the mean post-start sample MSE per omitted event divided by the population variance of all fitting target observations. A missing forecast prevents an all-event mean. No official validation, test, private model or external data enter this procedure.

## Locked development results

Both public variants completed all five independent fits. Their numerical training packets agree after role renaming. All five arms produced exactly equal numerical forecast arrays between variants. Count 16 distinct omitted training events once. No official splits were opened. Lower error is better.

| Procedure | Covered | Mean NMSE | Median | Worst | Better / worse / tied vs parent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged v4 | 16 | **0.39611** | 0.12575 | 2.55109 | 0 / 0 / 16 |
| Continue v4 | 16 | 0.40457 | **0.11676** | 2.55109 | 3 / 1 / 12 |
| Automatic memory policy | 16 | 0.40411 | 0.12485 | 2.50892 | 8 / 4 / 4 |
| Edit before final vetoes | 16 | 0.51371 | 0.21023 | 2.50892 | 10 / 6 / 0 |
| Linear reference | 16 | 0.84680 | 0.77992 | **1.48698** | 1 / 15 / 0 |

Retain v4 for this comparison. The new policy's mean increased by 2.0%. Its small improvements in median and maximum did not resolve the largest failure. More training optimization alone gave nearly the same mean. Always taking the best numerically qualified edit increased the error, despite improving more individual events. In particular the timing check rejected an intensity-to-activation edit in fold 2. It would have increased the omitted error of `train_001` from 0.108 to 1.899.

| Fit | Chosen edit | Original training | Revised training | Original omitted mean | Revised omitted mean | Protected events / pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fold 0 | Intensity to inhibition | 0.03703 | 0.02357 | 0.28895 | 0.25812 | 12 / 43 |
| Fold 1 | Intensity to production | 0.04049 | 0.03953 | 0.96043 | 0.99274 | 11 / 43 |
| Fold 2 | Unchanged | 0.05645 | 0.05645 | 0.22692 | 0.22692 | 10 / 45 |
| Fold 3 | Store to activation | 0.09865 | 0.03831 | 0.10813 | 0.13864 | 10 / 56 |
| Complete | Store to clock | 0.06204 | 0.05444 | — | — | 13 / 87 |

The attachment changes from fold to fold. Fold 0 exhausted its 240 evaluations and fitted a second time constant of 112.2 in a 60-unit window, close to the slow bound. Fold 2 retained a capped parent. Fold 3 learned two close time constants of 2.29 and 2.50. The complete-data fit also has close rates of 2.21 and 2.68 per normalized time. These issues weaken physical interpretation of a separate slow process. High-resolution removal of the new gain at the final coefficients changed training predictions by RMS 0.2021, 0.0469, 0.7677 and 0.1535 fitting SD in folds 0, 1, 3 and the complete fit, respectively. These are conditional effects of the fitted equation, with no causal identification claim.

### Shape and timing

The prespecified command groups by endpoint were constant (3 events, 0.0440 to 0.0230), returning to the initial level (10, 0.5475 to 0.5426), and ending away from the initial level (3, 0.2435 to 0.3237). Some long plateaus return at the final knot, so endpoint categories do not isolate sustained drive. A secondary descriptive breakdown after scoring clarifies the behavior.

| Waveform in the public rows | Count | Parent mean | Automatic mean |
| --- | ---: | ---: | ---: |
| Constant | 3 | 0.0440 | 0.0230 |
| Single short pulse | 4 | 0.6877 | 0.6724 |
| Sustained step | 3 | 0.3251 | 0.3249 |
| Reversing pulses | 2 | 0.4220 | 0.3441 |
| Smooth varying command | 4 | 0.4089 | 0.5111 |

The breakdown groups the two-level records by whether the noninitial level occupies over half the samples. Three levels indicate reversals in this panel. The remaining varying inputs have many sampled levels. This descriptive grouping never enters a fitting decision.

Against equal-start constant controls the first 0.10 SD contrast had the right sign in 12/13 changing records for both methods. Mean absolute lag error fell from 0.7650 to 0.7069 time units. The exception, `train_006`, still predicted an early downward deviation. The matched control can be a fitting event. Late-half RMSE averaged 0.5863 fitting SD for both, while prominent turn discrepancy increased from 0.0941 to 0.1108. The latter uses the earlier ordered matching rule with 0.25 SD prominence, unit missing-turn cost and twice the timing displacement as a fraction of duration for same-kind matches, divided by total turns.

The worst pulse, `train_002`, illustrates the limitation. The extra term in this fold, \(-2.145(m^2-h)\), enters the output nonlinearity only. At fixed other coefficients it cannot move the internal cycle. The original store and added lag have time constants 1.28 and 8.03. After command release the added term falls in absolute size from 0.137 at time 12 to 0.020 at 21.8 and 0.0021 at 39.9. The measured response has one prominent maximum at 39.9. The parent gave two at 21.7 and 46.8 and the revision gave 21.8 and 46.8. The first contrast improved but the missed phase persisted. The same fold reproduced three of six prominent maxima under the faster varying command `train_008`. In `train_010`, changing the internal activation instead produced an additional turn at 36.8, raising NMSE from 0.144 to 0.351. Adding a second timescale neither ensured phase recovery nor preserved all unseen response shapes.

### Cost and verification

Each prompt reused 38,174 v4 optimizer evaluations over five fitting sets. Additional work was 4,339 evaluations of the old graph and 7,234 of edited graphs, plus 360 zero-gain directional probes, certification and replay. Of 50 added solver calls per prompt, 30 reached their cap and 27 failed a fitting protection on the risk grid. These categories can overlap. Six attempted numerical certifications failed, all in fold 1. Four did not resolve the state histories and two disagreed with refined trajectories. An independent post-score fitting-only DOP853 check found peak output errors up to 0.350 SD on the optimization mesh and 0.0352 SD on the two-substep risk mesh for these discarded endpoints. Sixteen substeps reduced the output errors below \(5\times10^{-6}\) SD. All six still failed paired protection on the independent integration. This check never re-admitted or scored a rejected graph.

An independent transcription integrated with DOP853, restarted at every supplied knot, agreed with all selected omitted predictions and both complete-data training fits within \(2.73\times10^{-6}\) fitting SD. The 32 parent and 32 linear curves matched the earlier sealed baselines exactly. Every selected model passed the refined fitting checks. Independent post-score recomputation verified the denominators, scores, exact response replay and role-equivalence. Resuming with a different worker count reproduced all three primary digests. The initial two-worker fit including both variants lasted 16 minutes 48 seconds, excluding earlier parent fitting.

| Receipt | SHA-256 |
| --- | --- |
| Protocol before fitting | `cc088b73f065a6aa7b2d88102f9434651452004ea45dca88cbf00979d116542a` |
| Decisions | `cf9934bdea2f865b7c634fd7630051f634f196c5547448f6987bf017a3d3d8ba` |
| Predictions | `0cd088587ecfc15ebbd31efa367aa0b1ab251e7c6385160bf7b819cf44b84a99` |
| Matched commands | `f71f6a3b3c2ef6be323727e71eb67e02029fe87b4c202a3605f97cc482da6b78` |
| Scores | `b5fab6e18e05fcb702b7344f63b3659ffea64fae5d47afe3e2f6319edddc3ec8` |

Local review files in `output/orion-memory-20261220/` include the protocol, digests, CLI logs, all issued trajectories, independent replay audit, control comparisons, mesh audit and `all-events.pdf` and `trajectories.pdf`. These are local experiment outputs. The reusable package and focused tests contain no fitted benchmark constants.
