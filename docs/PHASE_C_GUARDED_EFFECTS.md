# Preserving a measured response and a modeled pathway during refitting

December 17, 2026 · [Astra's rehearsal](PHASE_C_RESPONSE_REHEARSAL.md) · [Earlier numerical study](PHASE_C_GUARDED_TRAINING.md) · [Intervention curves](../output/orion-guarded-effects-20261217/report/guarded-effects.pdf) · [Absolute trajectories](../output/orion-guarded-effects-20261217/report/absolute.pdf) · [All attempts](../output/orion-guarded-effects-20261217/report/guarded-effects.csv) · [Independent checks](../output/orion-guarded-effects-20261217/report/checks.json)

**Both solutions reached two-start numerical agreement with the rare response and both sets of trajectory limits protected.** The measured difference recovered well. The explicit meal contribution to glucose is still very small and the absolute insulin curves have recurring errors. Retain the immediate and filtered terms for comparison during equation revision. Keep the new constraints experimental.

## Question

Can we release all coefficients after a restricted revision reproduces a rare response? The two T2-easy solutions supplied by Astra use the same equations up to renaming. They give us two starting solutions for one family. We compared three fitting policies on the same 16 training events. We did not inspect official validation or test data, select a forecast, or change any earlier admission decision.

There are two different experiments in the figure.

* **Insulin** is the measured difference between two training events. The schedule comparison selected train_015 minus train_003. The first nonzero administration sample is at minute 30. The observed difference peaks at +15.992 pmol/L at minute 44, reverses at minute 56 and reaches −1.656 at minute 60. Tissue glucose and endogenous production also differ between the events. This is the only exposed schedule.
* **Glucose** compares a fitted model with itself. Remove the meal input, preserve the initial information and every other supplied signal, and compute the largest signed change in plasma glucose mass. There are 11 eligible schedules, including five single meals from 30 to 150 g. Measured auxiliary trajectories can carry information about the meal in both simulations. This difference measures reliance on the explicit pathway under those conditions. It cannot establish a biological meal effect.

## What the two edits do

Astra's original p00 and p01 had negative direct meal gains. The orientation step changed only that coefficient to +0.0113332. The minute-44 insulin difference moved from +1.35440 to +1.35459 on p00 and from +0.40483 to +0.40489 on p01. The much larger improvement came from fitting the administration response. In the restricted p00 equation its contribution to the insulin derivative is approximately

\[
12.232 u-13.047 z,\qquad \dot z=(u-z)/2.958,\qquad z(0)=0 .
\]

The direct term responds immediately and the second term persists with the opposite sign after the input ends. This allows a reversal. Astra's equality on the 15 unexposed events was relative to the sign-adjusted control in the restricted fit. Once all parameters can change we check losses on those events, without assuming equal curves.

In this particular glucose equation, subtracting the two conditional simulations gives

\[
\Delta\dot G_p=-\exp(p_r)\Delta G_p+b_{\rm meal}r_{\rm meal}(t),
\qquad \Delta G_p(0)=0 .
\]

Every other term is identical under this intervention. In particular, the two dynamic terms driven by supplied endogenous production are unchanged. The integral of the meal rate against a positive exponential kernel is multiplied by the direct gain. Any sufficiently small positive gain can preserve the sign while making the contribution negligible. The prompt requires a causal meal pathway. The positive local sign is a stated hypothesis of this search family. The prompt does not prescribe an individual coefficient sign or an effect size.

## Fitting comparison

The [continuation](../scripts/continue_guarded_response.py) verifies the original receipt, training inputs, model, independent review and replay. It fits all 31 free coordinates using scaled constrained least squares with SLSQP and rollout sensitivities. Both starts use the same objective. Start 0 uses the restricted vector and start 1 uses the standard seed-100 perturbation. Each gets up to 1,500 evaluations at eight RK4 substeps per sample interval. If either start is unresolved we allow up to 500 more per start at sixteen substeps. A feasible checkpoint can seed a retry. It cannot count as a successful termination by itself.

For every informative mandatory comparison the algorithm uses its observed rise, peak, recovery, reversal and tail when present. It protects each phase's squared error normalized by the observed peak squared, with a 10% allowance and numerical tolerance. Time points and signal names appear only in the reporting script. Other checks include a 5% total NMSE allowance, 10% target and event limits, no regression on the reference worst event per target, previous successful contrasts and reversals, and checks between observations. The search reserves 0.1% inside selected error limits for replay. External tolerances are unchanged.

1. **Sign only** adds a signed bound to an exclusive, additive gain on a raw input when verified direction evidence supports it. The [recognizer](../src/autoformalism/research/intervention_guards.py) declines ambiguous expressions, reused gains and algebraic shortcuts. The bound here was about \(6.43\times10^{-7}\), twice the scaled detection floor.
2. **Sign and effect** adds an input-removal simulation for each eligible positive response. For each event and its zero-input counterpart, require the peak difference to retain at least 80% of its restricted value. We borrowed the 20% peak allowance as a development choice. During search we require 80.1% and differentiate the active sampled maximum, taking the earliest sample at ties. The extra simulations have domain constraints and zero weight in the data loss. This uses up to 27 trajectories per evaluation instead of 16. Equal call limits therefore permit different compute costs.
3. **Original parent protected too** takes the tighter of the original and restricted error limits for each event and target, event mean, target mean and overall mean. We added this comparison after observing accumulated losses in the first two. Two successive 10% increases can otherwise permit 21% deterioration. The response phases and meal fractions remain relative to the repaired solution, since the original response was inadequate.

The independent replay doubles resolution for each attempt. Retries are also checked at the original resolution. Both starts must be distinct, reach successful retained terminals and pass all applicable checks. Training NMSE, search objective and replayed objective must each agree within 5% plus numerical tolerance across starts. Failure keeps the restricted solution available for diagnosis. An agreed fit can still have weakly constrained parameters or poor predictions on a new schedule.

## Results

Each cell of the calls column gives start 0 and start 1. A plus sign separates the first search from its finer retry. Agreement is judged against each policy's own constraints. The last column checks the original limits on both final vectors separately from that agreement. All 20 recorded attempts, including intermediate checkpoints, passed the independent public pathway review. The review checks the specified predicates, without validating effect size or physical interpretation.

| Policy | Solution | Calls by start | Final search → replay substeps | 150 g peak change (mg/kg) | Original limits |
|---|---|---|---|---:|---|
| Sign only | p00 | 1500+7, 1016+5 | 16 → 32 | 0.00000709–0.00000714 | Both fail |
| Sign only | p01 | 1500+5, 697+5 | 16 → 32 | 0.00000593–0.00000708 | Both fail |
| Sign and effect | p00 | 1500+7, 1500+5 | 16 → 32 | 0.10113 | Both fail |
| Sign and effect | p01 | 866, 625 | 8 → 16 | 0.10520 | Both fail |
| Original protected too | p00 | 1500+5, 1109+5 | 16 → 32 | 0.10113 | Both pass |
| Original protected too | p01 | 620, 650 | 8 → 16 | 0.10520 | Both pass |

The first two policies lost exactly one original event limit on every final vector. For p01, insulin NMSE on train_007 went from 0.016704 to 0.017063 after restricted revision and then 0.018750 after refitting. Each step passed a 10% allowance, while the cumulative increase reached 12.25%. Protecting both references limited the final value to 0.018356, up 9.89%. The corresponding p00 value was 0.018329 against an original 0.016679. The new run did not relax a check.

### Insulin after protecting both references

Differences are in pmol/L, evaluated at the same observed time points. Waveform error is RMSE divided by the observed RMS of the difference from minute 30. The first reversal was at minute 55 for all six fitted rows below.

| Fit | Training NMSE | Minute 44 | Minute 60 | Relative waveform error |
|---|---:|---:|---:|---:|
| Observed | — | +15.992 | −1.656 | — |
| p00 restricted | 0.012106 | +15.734 | −1.223 | 0.1135 |
| p00 start 0 | 0.012124 | +15.827 | −1.242 | 0.1186 |
| p00 start 1 | 0.012118 | +15.840 | −1.222 | 0.1185 |
| p01 restricted | 0.012110 | +15.728 | −1.222 | 0.1137 |
| p01 start 0 | 0.012132 | +15.819 | −1.196 | 0.1185 |
| p01 start 1 | 0.012121 | +15.830 | −1.201 | 0.1184 |

The refits move closer at the observed peak and lose a little accuracy over the whole waveform. Astra's earlier unrestricted p00 reached 0.012021 training NMSE with relative waveform error 1.395 and −15.272 at minute 60. Compared with each restricted fit, the four protected refits raise glucose NMSE 1.11–1.53% and insulin NMSE 0.82–0.92% while reducing disposal NMSE 2.33–2.61%. All 15 unexposed trajectories change. The [absolute CSV](../output/orion-guarded-effects-20261217/report/absolute.csv) contains every target and minute for each restricted fit and the four protected endpoints.

### How much of the meal effect survives?

All sign-only fits pushed the gain to the detection bound. All eight final fits with effect protection retained essentially 80.1% of the restricted response, right at the search limit. The restricted response to the 150 g meal on train_005 was already only 0.12626–0.13134 mg/kg. The measured rise was about 216.27 mg/kg. That rise includes all pathways, so it supplies context for magnitude only.

We separately set just the bounded gain to zero, keeping every other parameter, input and auxiliary trajectory unchanged. This removes the direct term while leaving the meal input to the insulin dynamics intact. Across the four fits with both references protected, glucose NMSE increased by only **0.0155–0.0162% relative**. Nine meal events became slightly worse, two improved (train_006 and train_007) and five events without meals were unchanged. A positive sign, a detectable change and appreciable predictive reliance are three different criteria. An 80% fraction cannot establish the third if the reference itself is weak.

### Feedback for construction

The ordinary fitting diagnostic returned `review_equations` for both solutions. We applied it at the lower training NMSE of the two agreed terminals for each solution, using both reports to identify persistent errors. The action identifies recurring misses under this budget. It cannot exclude every other parameter vector.

* **Early glucose and insulin.** Events 011 and 012 have no meals or administration and start with different plasma glucose. At minute 1, the observed glucose ordering is 157.60 < 187.50 mg/kg. The four refits give 174.57–174.70 > 165.05–165.83. At minute 8 on 011 the observed insulin level is 48.43, compared with 28.84–28.92 predicted. At minute 20 on 012 it is 29.12 versus 22.94–23.16. Recheck how the glucose equation responds to initial conditions before attributing these insulin errors to the administration branch. An upstream change is a hypothesis to test.
* **Late insulin.** On 003 at minute 285 the observed level is 21.73 against predictions 12.74–12.92. On 015 at minute 288 it is 21.98 against 13.03–13.20. A shared bias can nearly cancel in the difference. Look at the endogenous response and late recovery on events with no administration, preserving the paired response.
* **Coefficient evidence.** Each local assessment used 188 additional training-panel evaluations, including two perturbation sizes and two resolutions. The scaled output sensitivity matrix has rank 30 out of 31. The term `pb3 * (Uii - 1)` is exactly zero because every training value of Uii is 1. Setting pb3 to one million left all four predicted panels identical. A future solver can hold the coefficient fixed when training support proves this identity, while marking its value unlearned. The infusion gains, the new log rate and the infusion gain in glucose have all their sensitivity on train_015. A second start adds no new exposure. These local diagnostics describe the data and do not establish global uniqueness.

The [training actions](PHASE_C_TRAINING_ACTIONS.md) distinguish this outcome from missing evidence, numerical failures and proven exclusion. Keep T2-hard unresolved and keep the abstentions in folds that lack an exposure or control. This continuation only addresses T2-easy on the full training panel.

## Reproduction

From the project root, use Bash and the project Python environment. The sealed [joint decisions](../output/joint-training-20261217) and [restricted fits](../output/response-rehearsal-20261217) are prerequisites. Start a fresh output root for a new source identity. The recorded campaigns used a5bfd442 with the numerical changes below, isolated from concurrent integration work. The first two predate the optional original-parent argument. The final script uses the same optimizer for those modes but records a different source identity. Repeat a command with its original snapshot and arguments to resume. We verified identical receipts on resume for all three campaigns.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg
out=output/guarded-effects-reproduction
src=output/response-rehearsal-20261217/diagnostics/t2-easy.json
joint=output/joint-training-20261217
runtime="$PWD/$out/runtime"
if [[ ! -d "$runtime" ]]; then
  mkdir -p "$runtime"
  git archive a5bfd442 src scripts | tar -xf - -C "$runtime"
  cp scripts/continue_guarded_response.py "$runtime/scripts/"
  cp src/autoformalism/research/{feature_refit,fit_protection,intervention_guards}.py \
     "$runtime/src/autoformalism/research/"
fi
(
  export PYTHONPATH="$runtime/src:$runtime" PYTHONSAFEPATH=1
  for mode in directions effects; do
    python -P -m scripts.continue_guarded_response --source "$src" \
      --root "$out/$mode" --protection "$mode" --workers 4
  done
  python -P -m scripts.continue_guarded_response --source "$src" \
    --root "$out/with-parent/effects" --protection effects --joint "$joint" --workers 4
)
PYTHONPATH=src:. python -m scripts.plot_guarded_effects --source "$src" \
  --root "$out" --joint "$joint" --out "$out/report"
```

Run the report from the project checkout after fitting. It needs the archived public review profiles under `configs`. The isolated fitter has no access to those profiles through its source tree. The report checks the receipt chain, repeats the training rollouts and records review, sensitivity and fixed-vector controls separately. Only agreed and independently verified refits with both references protected appear alongside their restricted controls in the absolute-trajectory figure.
