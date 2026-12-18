# How two inaccurate trajectories can give an accurate difference

December 17, 2026 · [Shared errors](../output/orion-paired-levels-20261217/report/cancellation.pdf) · [Removing an input path](../output/orion-paired-levels-20261217/report/routes.pdf) · [Reducing the path under constraints](../output/orion-paired-levels-20261217/report/shrink.pdf) · [Numerical record](../output/orion-paired-levels-20261217/final/summary.json)

**The model predicts the incremental insulin response much better than it captures some parts of the shared meal response. It also gets part of that increment through an inaccurate glucose response.** These are two distinct problems. The first is visible from subtraction. The second requires looking at other outputs and rerunning the equations.

This is a training-only follow-up to [protected refitting](PHASE_C_GUARDED_EFFECTS.md). It uses the final four vectors from two starting solutions of one T2-easy equation family, each continued from two starts. All four reuse the same 16 trajectories and the same single administration schedule. No vector was selected for export. This analysis leaves the five-task rehearsal, official validation and test untouched.

## What cancels

Both train_003 and train_015 have a 90 g meal. Only train_015 has administered insulin. Tissue glucose and endogenous production also differ, so the subtraction measures a difference between observed schedules. It does not isolate a causal effect of infusion.

At minute 60, in pmol/L, p00 start 0 gives the following values.

| Series | Observed | Fitted | Error |
|---|---:|---:|---:|
| Control, train_003 | 239.891 | 270.533 | +30.642 |
| Exposed, train_015 | 238.235 | 269.291 | +31.056 |
| Exposed minus control | −1.656 | −1.242 | +0.414 |

For errors \(e_+\) and \(e_-\) at each sample, define \(m=(e_++e_-)/2\) and \(d=e_+-e_-\). Then

\[
\tfrac12(e_+^2+e_-^2)=m^2+\tfrac14 d^2.
\]

The error in a predicted difference is exactly \(d\). A shared error \(m\) can vary sharply over time and still cancel. Over minutes 30–300 the two insulin errors have correlation 0.99943. Across four fits, \(\sum m^2\) accounts for about **99.97% of the paired squared level error**. This fraction is descriptive. A model with a tiny shared bias could also have a high fraction.

The following errors use the same time window and equal sample weights. Each relative RMSE divides by the RMS of its own observed signal, pooled over both events for levels. Small differences can have large relative errors.

| Target | Level error relative to level | Difference error relative to difference |
|---|---:|---:|
| Plasma glucose mass | 1.74–1.76% | 332–395% |
| Plasma insulin | 7.17–7.19% | 11.84–11.86% |
| Glucose disposal | 3.26–3.27% | 68.7–76.4% |

The insulin difference has RMSE 0.445–0.446 pmol/L against 12.75–12.80 for paired levels. Its peak is well reproduced, yet its fractional waveform error is actually higher. Protection during fitting focused on the rare insulin difference, including its reversal. Absolute-error limits constrain deterioration from earlier imperfect fits. They cannot require an accurate shared response on their own.

## Which equations to investigate

In compact notation the insulin equation has the form

\[
\dot I=\lambda\{[F(G_p,m,h)]_+-I\}+a u+b z,\qquad
\dot z=\rho(u-z),\qquad z(0)=0.
\]

Here \(u\) is administered insulin, \(m\) tracks the meal and \(h\) tracks insulin history. The equilibrium term combines an intercept, glucose, meal memory, insulin memory and its square. In the paired subtraction, the meal histories agree and most of the shared response disappears. The input terms can learn an increment without changing any of the 15 unexposed trajectories.

**Check the shared response first.** All four vectors produce the following errors in the time of maximum insulin on the unexposed single-meal events. Positive values would mean a late prediction. The diagnostic in the last column feeds measured glucose only to the insulin equation while retaining the fitted parameters and simulated memories.

| Events | Meal (g) | Observed peak (min) | Free prediction error (min) | With observed glucose (min) |
|---|---:|---:|---:|---:|
| 001 | 30 | 111 | −12 | −21 |
| 002 | 60 | 106 | −10 | −19 |
| 003 | 90 | 101 | −8 | −15 |
| 004 | 120 | 98 | −7 | −13 |
| 005 | 150 | 95 | −11 | −9 |
| 006, 007 | 90, shifted in time | 161, 221 | −8 | −15 |

For a control we instead fed back the model's own glucose samples using the same linear interpolation. Peak times agreed with free prediction on all seven events. Across all 16 events and samples after time zero, insulin RMSE was 15.99–16.00 pmol/L with that control and 19.01–19.03 with measured glucose. Measured glucose helps event 012 near minute 20 and worsens 011 near minute 8. It also pushes the minute-44 insulin difference down to 5.73–7.34. Correcting glucose alone at these parameters cannot resolve the system. This probe uses future training observations and must never serve as a forecast.

**Check for compensation across outputs.** The plasma glucose equation includes a direct term \(p_{b4}u\), with a positive fitted gain of 69.35–75.32. Glucose enters the insulin equilibrium with a positive coefficient of 3.32–3.34 before clipping. The input can therefore change insulin through glucose as well as through \(a u+bz\). The fitted glucose difference at the observed insulin peak is +8.75 to +10.54 mg/kg against −0.134 observed. The public task does not prescribe the sign of this coefficient. The evidence for further investigation is the magnitude and timing of the mismatch.

For p00 start 0, all values below are exposed minus control at minute 44. The separate interventions are conditional model checks. Their effects need not add because of feedback and clipping.

| Condition | Glucose (mg/kg) | Insulin (pmol/L) | Disposal (mg/kg/min) |
|---|---:|---:|---:|
| Observed | −0.134 | +15.992 | +0.098 |
| Protected | +9.927 | +15.827 | +0.085 |
| Remove only input to glucose | −0.582 | +6.104 | +0.118 |
| Remove only direct and filtered insulin gains | +9.927 | +9.535 | −0.030 |
| Remove both sets | −0.582 | −0.180 | +0.003 |
| Remove input to glucose and refit insulin | −0.582 | +15.723 | +0.209 |
| Reduce input to glucose under constraints | +0.371 | +15.721 | +0.197 |

**Why disposal rises.** Its readout contains a positive insulin-memory term and a negative fitted glucose term. In this vector the latter contributes \(1.93910(-0.30736)/49.91609=-0.01194\) units of disposal per unit of glucose. Removing the direct glucose path and refitting insulin changes the glucose difference by −10.509. The readout alone therefore adds +0.1255 to the disposal difference. The actual increase is +0.1241. The remaining difference reflects changed insulin memory. The originally inflated glucose was masking an excessive disposal response.

## Controlled refitting

The [diagnostic](../scripts/audit_paired_levels.py) verifies the earlier sealed receipts, both starts and training replays. Its graph check requires exclusive additive gains, an active upstream edge and one recognized first-order filter with zero initialization. The caller nominates an upstream channel. The episode, driver, target, comparison window and observed peak are taken from the verified response. This pilot supports one informative mandatory training pair with a single exposed event.

1. Fit only \(a,b,\log\rho\) by least squares on the whole observed insulin difference, keeping or removing the direct glucose input. The time constant lies between the largest sample interval and median trajectory length. Each arm starts from the protected insulin coefficients and independently from zero gains with a geometric midpoint time constant. The initial 40-evaluation budget left the four zero-gain removal starts unresolved. Repeating both arms at 160 solver evaluations per start resolved all 16 fits. Counts include finite differences separately. The two starts within each comparison agreed in replayed difference RMSE to better than \(10^{-8}\) pmol/L.
2. With the direct glucose input removed, the insulin difference RMSE fell to about 0.441 pmol/L. All eight removal refits failed the original exposed-event disposal limit. Six also failed the insulin tail limit. Even the eight kept-path controls failed the insulin peak limit. Whole-waveform least squares alone is insufficient for preserving specific features.
3. [Reduce the upstream gain](../scripts/paired_route_shrink.py) continuously from each protected vector using SLSQP. Allow the other three coordinates to change. Minimize the retained fraction in [0, 1] subject to the five existing insulin phase limits, the stricter exposed-event target limits and a 10% MSE allowance on each output difference relative to the protected fit, plus the existing roundoff tolerance in scaled units. A trial with a 0.001% internal margin exceeded the fine-grid tail cap by 0.0013% in one case. The final search keeps 0.1% inside its limits. Replay thresholds remain unchanged.
4. Replay all 16 events on the original integration scheme and at double resolution. For the constrained trials, also verify the initial search grid after any earlier escalation. Recheck prior event, target, parent, pathway, response and domain protections. Require exact equality of all outputs on every unexposed event. The between-sample domain check is numerical for coupled systems.

All four constrained trials terminated successfully and passed these replay checks. The table gives the retained upstream gain and the change in difference RMSE over minutes 30–300. Each row is a local feasibility result from one protected vector. There is no claim of a minimum necessary gain.

| Vector | Gain retained | Glucose difference RMSE (mg/kg) | Insulin difference RMSE (pmol/L) | Disposal difference RMSE (mg/kg/min) |
|---|---:|---:|---:|---:|
| p00 start 0 | 9.07% | 2.413 → 0.382 | 0.446 → 0.442 | 0.02680 → 0.02559 |
| p00 start 1 | 7.99% | 2.146 → 0.361 | 0.446 → 0.443 | 0.02507 → 0.02577 |
| p01 start 0 | 10.68% | 2.551 → 0.409 | 0.446 → 0.443 | 0.02784 → 0.02512 |
| p01 start 1 | 14.26% | 2.239 → 0.441 | 0.445 → 0.444 | 0.02503 → 0.02458 |

The reduction improves the glucose difference RMSE by **80–84%** at a relative increase in overall training NMSE of 0.068–0.103%. It leaves all 15 unexposed trajectories exactly unchanged, including their timing errors. At minute 44 the residual glucose difference still has the wrong sign. The two fits also have different disposal errors early in the response. The original large glucose rise pulls disposal too low at the beginning. Reducing that rise improves this region but reveals excessive disposal by minute 44. **The maximum disposal difference was already about twice the observed maximum** (0.219–0.221 versus 0.110 mg/kg/min). It remains 0.219–0.222 after constrained reduction. The measured maximum occurs at minute 48.

## What to try before freezing the pipeline

Keep the current rehearsal fixed. In the next development run, use the [level and difference decomposition](../src/autoformalism/research/paired_levels.py) for each supported pair. For every measured output, report the absolute errors and the size of the signal being subtracted. Check both the primary peak and each secondary channel's own peak when supported by a measurable response. Tiny signals warrant a scale warning. A large shared fraction by itself says nothing about error size.

For these models, first test a constrained adjustment to the shared meal and insulin feedback dynamics on unexposed events. Protect the paired insulin waveform. If the repeated early peaks persist across feasible starts, propose an alternative delay or response shape. Refit the glucose dependence of disposal jointly with its insulin memory, and check the rise and peak of disposal separately. The [measured-driver experiment](../scripts/paired_upstream_probe.py) is a diagnostic within the fitting subset only. It cannot authorize an equation deletion, forecast, or change to the public contract.

## Reproduction

Use the three earlier training artifacts and the repository environment. The recorded run used the preceding fitting revision in an isolated runtime to avoid concurrent changes to the five-task rehearsal. The commands below recreate that arrangement. An unchanged command resumes from a verified checkpoint per protected vector. Use a new output location if any source or upstream receipt changes.

```bash
set -euo pipefail
export PATH="$PWD/.venv/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
out=output/orion-paired-levels-repeat
runtime="$PWD/$out/runtime"
if [[ ! -d "$runtime" ]]; then
  mkdir -p "$runtime"
  git archive 84ecfa4e scripts src | tar -xf - -C "$runtime"
  cp scripts/{audit_paired_levels,paired_upstream_probe,paired_route_shrink}.py "$runtime/scripts/"
  cp src/autoformalism/research/paired_levels.py "$runtime/src/autoformalism/research/"
fi
PYTHONPATH="$runtime/src:$runtime" python -P -m scripts.audit_paired_levels \
  --source output/response-rehearsal-20261217/diagnostics/t2-easy.json \
  --joint output/joint-training-20261217 \
  --effects output/orion-guarded-effects-20261217/with-parent/effects \
  --upstream Gp --out "$out/final"
PYTHONPATH=src:. python -m scripts.plot_paired_levels \
  --source output/orion-guarded-effects-20261217/report/absolute.csv --out "$out/report"
PYTHONPATH=src:. python -m scripts.plot_paired_routes \
  --source "$out/final/summary.json" --out "$out/report"
```

The recorded summary digest is `6a4a251fc70407042bcd4f4de83b067fe72f179070cc3a47c10141fb1b7c00c2`. A second invocation produced the same receipt on resume. The exploratory controls and fit budgets are development choices. The family and the upstream variable were chosen after earlier T2-easy inspection.
