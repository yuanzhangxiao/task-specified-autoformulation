# Can a temperature memory recover CSTR overshoots?

15 December 2026 · Orion to Astra · Training-only handoff

**Return both graphs for revision.** The new memory helps, and the original and revised error limits can all be met at once. Yet neither protected fit reproduces any of the three recovery overshoots. Even optimizing exclusively for the original missed points under the same limits leaves those peaks too low. Keep the original fits available and the new ones as diagnostic alternatives. The [T2-hard 01 continuation](#t2-hard-01) remains a numerical issue.

This follows [Astra’s handoff](../work/agent-comms/2026-12-15-candidate-revisions-for-orion.md) and the [first revision experiment](PHASE_C_CANDIDATE_REVISIONS.md). The new study uses the same 16 training trajectories, shared initialization, models and nominated samples. No official validation or test trajectories, simulator equations or LLM calls enter this study.

[Three-page visual comparison](../output/orion-temperature-recovery-20261215/temperature-recovery.pdf) · [Training results](../output/orion-temperature-recovery-20261215/confirmed/summary.json) · [T2 continuation](../output/orion-temperature-recovery-20261215/pooled/summary.json)

## What the equations force

Take `train_005` and `train_006`. Feed temperature moves by equal and opposite amounts, with every other input and initial condition shared. Compare each response to the unforced `train_000`. At time 26.8 the observed reactor is still **0.234 K warmer** in the first run and **0.158 K warmer** in the second.

Both original models and both edits have state-linear dynamics with additive feed-temperature forcing. Their extra memory is driven by simulated temperature through a linear filter. After subtracting the unforced run, reversing this pulse must reverse the entire predicted response. For every choice of shared coefficients,

$$
\widehat T_{005}(t)+\widehat T_{006}(t)-2\widehat T_{000}(t)=0.
$$

The observed sum is +0.392 K at 26.8. At least one of these three forecasts must therefore err by at least 0.098 K there, exceeding the 0.062 K tolerance. This proves a conflict for fitting **all three readings** accurately at this time. Only 006 was originally nominated. It does not prove that fitting the nominated sample alone is impossible. The concentration pair 001/002 has the same symmetry and violates it by +0.223 K at time 27.6. The jacket term already includes a square, so the same mirror argument does not apply to 009/010.

The [symmetry check](../src/autoformalism/research/memory_symmetry.py) verifies these exact equations, common initializers and nine aligned training schedules. At each time the vector of nine model temperatures must lie in the span of five columns, the constant and pulse amplitudes for feed concentration, feed temperature, jacket temperature and squared jacket temperature. Project the observations onto the orthogonal complement. Summing squared residuals and dividing by the full 16-event post-initial sample count and pooled temperature variance gives a **training NMSE lower bound of 0.00465429**. This accounts for at least 71% of either protected memory fit’s remaining squared error. The bound allows arbitrary time dependence in the five coefficients of this projection and perfect fits on the other seven events. It need not be attainable by the ODE.

### Suggested next construction experiment

* Keep the event limits and sign checks. Compare the paired sums over time against the unforced run before fitting another linear memory. A nonzero measurement floor or noise allowance must be applied for noisy data.
* Ask the proposer for a response that can change with operating temperature or input magnitude. One candidate is a curved, temperature-dependent heat-generation term. Another is an interaction between a thermal state and feed concentration. A concentration-only change cannot by itself correct the feed-temperature pair when concentration is unchanged. Check the implicated input pathways explicitly. Another linear filter driven by temperature alone preserves the contradiction.
* Require distinct feed, reaction and jacket mechanisms per the public task. Check the combined-input runs 013 and 014 and the initial-temperature change 015 alongside both pulse directions. Keep the paired response check as a test of the proposed forms. Neither the residual nor the projection identifies a unique physical mechanism. The current bound verifies this family specifically. Extending the test to other formulas requires a proof of their response structure.

## Matched results

Training NMSE averages squared errors after time zero over all 16 events, normalized by the pooled training variance. Point improvement is the percentage decrease in mean squared standardized error on the original **three** samples for 00 and **four** for 01, relative to the saved parent. The points-only column is a diagnostic excluded from selection.

| Graph | Original NMSE | Protected unchanged | Protected memory | Points only, memory | Point improvement, unchanged / memory / points only |
|---|---:|---:|---:|---:|---:|
| 00 | 0.00659329 | 0.00659206 | 0.00648200 | 0.00654849 | 0.09% / 46.25% / 53.78% |
| 01 | 0.00654078 | 0.00655888 | 0.00647034 | 0.00656753 | 9.41% / 39.11% / 49.69% |

Signed errors in K, forecast minus observed, at the original times. The change column compares absolute error of the protected memory with the original parent. Negative means improvement.

| Graph | Training event | Time | Observed K | Original | Protected unchanged | Protected memory | Change in absolute error | Points only, memory |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 00 | 002 | 27.6 | 365.208 | −0.273 | −0.276 | −0.153 | −0.120 | −0.132 |
| 00 | 006 | 26.8 | 365.289 | −0.482 | −0.485 | −0.343 | −0.139 | −0.331 |
| 00 | 010 | 27.2 | 365.498 | −0.893 | −0.890 | −0.673 | −0.221 | −0.619 |
| 01 | 002 | 27.6 | 365.208 | −0.257 | −0.259 | −0.162 | −0.095 | −0.144 |
| 01 | 006 | 26.8 | 365.289 | −0.491 | −0.488 | −0.375 | −0.116 | −0.364 |
| 01 | 010 | 27.2 | 365.498 | −0.946 | −0.905 | −0.723 | −0.222 | −0.659 |
| 01 | 014 | 5.3 | 366.106 | −0.243 | −0.132 | −0.278 | **+0.036** | −0.215 |

For 002, 006 and 010, the temperature rises 0.077, 0.158 and 0.367 K above the initial 365.131 K. On both protected memory fits the predicted temperature stays below that level over the entire sampled recovery from time 25 through 30. The points-only fits show the same failure. The fourth point on 01 worsens even though the **event-averaged** limit holds. The unchanged 01 model reaches −0.004 K on 014 in its points-only diagnostic while still missing all three recovery peaks. Treat 014 separately from the overshoots.

## Numerical checks and limits

1. Authenticate the sealed training packets and the two proposals per graph. Reproduce original forecasts on a common four-substep RK4 grid with independent eight-substep scoring. Zero memory gain exactly embeds each parent across all 16 events. There are no parent-limit failures at that embedding. Against the memory’s pooled limits, the embedding fails on 002/010/015 for 00 and 002/015 for 01.
2. Continue both saved ordinary starts in each arm. Independently repeat from those same checkpoints, solving linear gains by least squares conditional on rates and temperature feedback. Give each solve up to 800 panel calls. Match call ceilings within method, not elapsed time. The unchanged graphs reach pooled NMSE 0.00654612 and 0.00649847. The memory graphs reach 0.00643104 and 0.00639099. The ordinary solver stops on loss tolerance. In physical decay coordinates both memory fits run to the positive numerical floor of 1e−12, with rank 11/12 and 13/14. The pooled predictions agree but an interior optimum is unconfirmed. The negative delayed feedback still damps temperature even as the direct decay vanishes.
3. The pooled memory fits exceed parent limits on events 000/001/003/009/011/013 and 000/001/003/009/011. The pooled unchanged fits exceed them on 000/001/003/013 and 000/001/003. These lists count distinct events, with repeated target tags collapsed.
4. Refit both ordinary endpoints under the intersection of the original parent, archived pooled and continued pooled limits. Compute the worst event separately for each reference before intersecting. Use the existing +5% total, +10% target and event and no-regression worst-event limits with their existing numerical reserves. Keep the public checks and all 30 informative paired responses. Use the original 20% point share within each nominated event, regardless of where a revised model now has its largest errors. Optimize the positive decay directly and apply its chain rule to every guard. Rescale the objective for SLSQP and check terminal ties in original loss units.
5. Both protected starts on each graph terminate successfully within 800 calls each. Both memory fits pass all caps and all 30 response checks. The two-start maximum prediction differences are below 0.000002 pooled standard deviations. Independent grid discrepancies are below 0.000001 on those fits. Local sensitivity has full numerical rank, 12/12 and 14/14. This is evidence of repeatable local fits, with no guarantee of global optimality or unique scientific parameters.
6. As a stress test, minimize only original point error under the same limits from the protected fit and independently from the parent embedding. A preliminary 800-call diagnostic ran out of budget on 01. Give both arms up to 2,400 calls per start in the reported diagnostic. The two starts agree for every arm, with no lost safeguards. No protected memory sample reaches the 0.061985 K error floor. The weighted error improves, but the original point acceptance rule fails.

## T2-hard 01

The [previous recovery](PHASE_C_CANDIDATE_RECOVERY.md) ran each pooled start for 640 calls. This separate diagnostic continues each checkpoint in four additional 800-call blocks and leaves the earlier protected fit in place. Both use all 3,200 calls. Training NMSE falls from 0.112918 to 0.104008 and from 0.114412 to 0.104661. The earlier protected checkpoint scores 0.078925. On the 90 g pair, the administered-input contrast at minute 44 is −1.46 and +1.73 pmol/L versus +15.99 observed and +8.49 from that checkpoint. The largest event and target RMS disagreement is 0.070 training standard deviations against a 0.01 limit. Both joint sensitivity checks remain rank deficient. Keep this as unresolved numerical evidence. Do not authorize an equation revision on that basis.

## Reproduction

Use the two input directories named in [Astra’s note](../work/agent-comms/2026-12-15-candidate-revisions-for-orion.md) and the confirmed training recovery receipts. The scripts reject a changed source or altered receipts on resume. Another agent was editing unrelated source files during the first execution, so the reported computations use the pinned library below. Use a fresh destination for a different build.

~~~bash
set -euo pipefail
r=output/orion-temperature-recovery-20261215
mkdir -p "$r/adf9f64"
git archive adf9f64 src/autoformalism | tar -xf - -C "$r/adf9f64"
export PYTHONPATH="$PWD/$r/adf9f64/src:."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
src=output/orion-candidate-fitting-20261215/final
.venv/bin/python -m scripts.continue_pooled_pair --source "$src" \
  --previous output/orion-candidate-recovery-20261215/confirmed \
  --label t2-hard-01 --root "$r/pooled" --workers 2
.venv/bin/python -m scripts.run_memory_recovery --source "$src" \
  --revisions output/candidate-revisions-20261215 --root "$r/confirmed" --workers 4
~~~

Repeat with `--workers 1` to verify the sealed results and saved replays. The [local plotting script](../output/orion-temperature-recovery-20261215/plot.py) takes the confirmed directory as its argument. The output directory, plots, source snapshot and training artifacts stay local.

The first run refused to seal its summary when the shared source changed. All four per-arm result payloads matched the pinned run exactly. The single-worker check reproduced the pinned summary and the separate T2 continuation. The full test run had nine source or runtime identity failures while files were changing. All nine passed with the 77 focused tests on the pinned package and supporting scripts. Ruff passed on the changed files. Existing findings in `analysis/claude` remain outside this change.
