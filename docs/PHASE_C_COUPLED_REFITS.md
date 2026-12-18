# Coupled coefficient refits after training feedback

This diagnostic tests whether moving the source and receiver together can repair a response without changing the equations. It takes the sealed evidence from [automatic revision feedback](PHASE_C_AUTOMATIC_REVISION_FEEDBACK.md). A second, optional comparison uses the stricter `all_levels` solution of [Astra's expanded graph](PHASE_C_COMPENSATION_REHEARSAL.md). Each comparison starts from its own fitted coefficients. The original training decisions remain locked.

## How the runtime chooses a block

1. Rebuild the selected training window from its own free rollout. Verify the choice, assessment and feedback receipts and reproduce the advice. The upstream diagnostic nominates an edge only when substituting the measured source worsens the receiving response and a separate refit implicates that response's safeguards. Substituted samples never enter the solver.
2. [Check the graph](../src/autoformalism/research/coupled_blocks.py) against the formula and fitted active edges. Find the free parameters in the source equation and each nominated receiving equation by walking the restricted expression trees. Keep fixed coordinates, coefficients shared across equations, initializer parameters and unrelated terms in other equations locked. Withhold if a nominated equation has no exclusive free coordinate.
3. Compare source only, source plus the receiving term when uniquely isolatable, and source plus all nominated receiving equations. A gain outside a sum that rescales a sibling response stays out of the narrow term block. Ambiguous, repeated or mixed drivers disable the narrow arm. Multiple receiving equations enter the joint arm together. Duplicate sets run once. The level experiment also includes the receiver alone.
4. [Fit each block](../scripts/coupled_refit.py) from the saved point and a deterministic local displacement. Scale coordinates by the coefficient magnitudes with a 0.1 floor and condition the optimization by the training rollout Jacobian. SLSQP sees only the active coordinates. Each start has 100 forward calls, including calls with derivatives. Recheck physical limits on the original graph. This is a local test with two nearby starts, not a global optimality certificate.
5. [Check both attempts](../scripts/check_coupled_refits.py) using independent free rollouts on the two RK4 grids, the between-sample domain check, signed intervention and removal checks, and the inherited error, shape and reversal limits. A retained checkpoint after exhaustion cannot qualify. Agreement requires distinct starts, two successful feasible terminals matching retained vectors, and training, search and replay losses within the existing 5% plus 1e−8 agreement tolerances. A failed or unresolved comparison cannot trigger a structural conclusion.

For comparisons against source alone, the lower end of the reduction range subtracts the larger joint error from the smaller source error. The upper end subtracts the smaller joint error from the larger source error. Require both arms to agree. The paired comparison uses the previous output resolution. The level comparison uses the numerical allowance only. A measurable numerical decrease can be scientifically negligible.

## What is fitted and protected

The paired objective minimizes the mean squared on-minus-off error in the original automatically selected window, divided by its initial squared RMSE. The window stays fixed when the largest miss moves. Only the original graph enters this search. Both graphs separately enter the level experiment. The level objective uses every event except the exposed one, including its matched control. It averages squared residuals divided by the output's training variance first over post-initial samples, then equally over events and outputs. The exposed event still enters all relevant safeguards.

Both alternatives must keep the paired waveform, the value at the primary peak, each output's phases and amplitude, the frozen window, the primary peak in its own response units, and past protections. Check the expanded fit against both starting graphs. The strict comparison additionally preserves every individual event-output NMSE up to the previous 2e−8 allowance. The sensitivity comparison allows **only events outside all matched pairs** to use the earlier event budgets. It still protects each worst event and intersects the original overall, per-output and per-event caps. The search reserves numerical headroom for replay. For an inherited phase close to its cap, reserve at most half the remaining room so a certified starting point stays feasible.

[The level report](../src/autoformalism/research/coupled_metrics.py) counts matched, missing and spurious extrema. It reports timing only for resolved, unique, interior peaks and dips above the roughness floor. Late error uses the final fifth of elapsed time. Endpoint errors are separate. Positive signs mean high or late.

## Why use a joint sensitivity check

Let `r` be the weighted unexposed residual vector and `J` its Jacobian in the selected coordinates. Normalize nonzero Jacobian columns and retain left singular vectors `Q` above a relative singular-value cutoff of 1e−8. The ratio `||Qᵀr||² / ||r||²` is the fraction of squared error removable by an unrestricted linear step in that span. Repeat the calculation separately for each output. Each separate calculation gets its own coefficient step. The joint calculation requires one common step. A large gap suggests conflicting directions. These are first-order diagnostics at the starting point. Large nonlinear moves, constraints and changes in active extrema can change the result.

## Reproduction

Run [the comparison](../scripts/run_coupled_refits.py) from the checkout with the original training locks and the archived feedback probe results. The optional [expanded receipt adapter](../scripts/load_coupled_fit.py) reads the two strict terminals for that training subset, regenerates the candidate edge and verifies the zero-gain reference and both independent replays. It does not read a cross-fold score summary. Omit `--expanded` to use the original protected rehearsal alone.

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python scripts/run_coupled_refits.py \
  --source output/protected-rehearsal-20261217/rehearsal \
  --feedback output/orion-automatic-feedback-20261217/results \
  --expanded output/compensation-rehearsal-20261217 \
  --out output/orion-coupled-refit-20261218/final --workers 6
```

Repeated calls reuse sealed optimization and verification records under the same implementation, runtime, evidence, budget and training inputs. Use a fresh output directory after a change. The run requires the single-exposure matched-pair evidence and the protected fitting history. Unsupported decisions keep their original status in the coverage record. No official validation, test or held-out-event scores enter this diagnostic. The run makes no LLM calls.

## Training rehearsal on the December 17 locks

Only two of 25 locked choices had the required history and nomination. There were 15 unsupported histories, seven abstentions and one unresolved continuation. Both eligible fits are T2 easy. The full training set contains 16 events. Fold 1 uses 12 of them. Both include the **same** rare event `train_015` and matched control `train_003`. Their agreement is a robustness check on overlapping training sets. It provides no independent replication of the exposure.

The previous feedback nominated glucose mass as the source and disposal as the receiver. The runtime selected nine glucose coefficients, the isolated glucose slope in disposal (`auto2b2`), and a wider joint block of 14 coefficients on the original graph or 15 on the expanded graph. The wider block includes the receiving equation's other gains. Two initialization parameters stayed fixed. The primary input route and its separate filter parameters were outside this nomination.

The selector also ran on a [synthetic two-output control](../tests/test_run_coupled_refits.py) with an explicit diagnostic nomination. Here the driven state has derivative `k*u` and the receiving derivative includes `h*max(0,z-4)`. On the exposed event, the receiving contribution depends on the product `h*k`. Correcting `k` alone from 0.8 to 0.5 damages this output. The narrow block recovered `k` near 0.5 and `h` near 1.6 from both starts while keeping the product near 0.8. This exercises selection and refitting after a nomination, without claiming that the upstream critic discovers every such edge.

### Paired glucose error

The table gives the training RMSE of the glucose difference over the frozen interval from minute 30 through minute 44 in mg/kg. Columns two through five all use the **same original equations**. The last column gives Astra's independent, stricter expanded starting point.

| Training subset | Original | Source only | Add receiving slope | Both equations | Expanded before level refit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 8.981357 | 8.981348 | 8.981348 | 8.981348 | 0.145365 |
| Fold 1 | 7.374232 | 7.374224 | 7.374224 | 7.374224 | 3.398035 |

The expanded equation already contained the large improvement. Allowing more existing coefficients to move gave no resolved advantage over the source alone. The difference between the expanded results on the two training subsets also cautions against interpreting its extra coefficient as a well-determined physical effect.

### Shared level errors

Even **before** applying safeguards, the joint local projection was small. The additional coefficient multiplies a response that vanishes on unexposed schedules. Both graphs therefore have the same starting level errors and local projections for these events.

| Training subset | Glucose alone | Insulin alone | Disposal alone | All three with one step |
| --- | ---: | ---: | ---: | ---: |
| Full | 19.87% | 16.39% | 23.00% | 0.60% |
| Fold 1 | 19.27% | 15.71% | 25.57% | 0.82% |

The individual percentages describe different optimization problems. A direction that improves one trajectory can worsen another. The joint percentage cannot be used as a bound on the nonlinear optimum.

The insulin error on the expanded model illustrates the difference between levels and changes. The full fit's paired insulin difference RMSE is 0.442 pmol/L, while the pooled absolute-trajectory RMSE on those same two events after onset is 12.76 pmol/L. The following measurements use **all unexposed events** at the start of the level comparison.

| Subset and output | Matched / observed interior peaks | Early / late | Mean absolute timing error (min) | Final-fifth RMSE | Final-fifth mean error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full glucose | 11 / 11 | 3 / 8 | 34.91 | 2.776 | +0.230 |
| Full insulin | 11 / 13 | 7 / 4 | 14.36 | 5.230 | −2.593 |
| Full disposal | 11 / 12 | 4 / 7 | 7.09 | 0.131 | −0.053 |
| Fold 1 glucose | 8 / 8 | 2 / 6 | 44.13 | 2.924 | +0.498 |
| Fold 1 insulin | 8 / 10 | 5 / 3 | 15.25 | 5.370 | −1.974 |
| Fold 1 disposal | 8 / 9 | 3 / 5 | 7.25 | 0.140 | −0.038 |

Late errors use mg/kg for glucose, pmol/L for insulin and mg/kg/min for disposal. A matched peak means both sampled maxima have resolvable times, even if their times differ substantially. A uniform shift of the insulin response risks worsening one timing group.

### Does fitting shared levels help?

The main rehearsal has 38 comparisons and 76 optimizer starts. Of these, 37 comparisons passed independent replay and two-start agreement. All four **sensitivity** comparisons of the wider joint block agreed. The table uses start zero for matched reporting, with the same 100-call budget and no selection between starts.

| Training subset | Equations | Unexposed NMSE before | Strict refit | Sensitivity refit | Relative reduction under sensitivity | Paired glucose window after sensitivity |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Full | Original | 0.012154839 | 0.012154834 | 0.012154680 | 0.00130% | 8.98136 |
| Full | Expanded | 0.012154839 | Unresolved | 0.012154554 | 0.00234% | 0.14537 |
| Fold 1 | Original | 0.012370119 | 0.012370113 | 0.012369991 | 0.00103% | 7.37423 |
| Fold 1 | Expanded | 0.012370119 | 0.012370112 | 0.012369658 | 0.00373% | 3.39804 |

The extra flexibility produced numerically lower NMSE than the source-only controls under the sensitivity limits. It used additional allowance on 21 individual event-output losses in the full expanded fit and 14 in the fold. Mean peak timing errors were unchanged. Late insulin RMSE rose slightly to 5.232 and 5.371 pmol/L. The predicted disposal differences still peaked at 0.181 and 0.195 mg/kg/min against 0.110 observed. The strong early glucose difference improvement survives, but this block provides no practical repair for the level errors.

An initial 100-call run gave 35/38 agreements. Two starts reached their call budgets, and two successful solver exits missed tighter internal feasibility checks. The repeated run above used the existing protected search's 1e−8 internal slack tolerance and 1e−9 SLSQP stopping tolerance on scaled rows across **all** arms. Independent tests of physical constraints and numerical agreement stayed unchanged. Start zero of the full expanded strict level comparison still exhausted 100 calls. These are exploratory results. Neither budget exhaustion nor agreement of local optimizers certifies an equation limitation.

[Training curves](../output/orion-coupled-refit-20261218/training-comparison.pdf) · [Sealed measurements and per-arm comparisons](../output/orion-coupled-refit-20261218/final/summary.json)

The plot uses start zero of the **sensitivity** joint fits for both graphs and both training subsets. The left and center panels display differences between forecasts over minutes 25–110. The right panel displays the absolute insulin trajectory on the same matched control over the full horizon. The report and checkpoints stay outside Git.

### Separate follow-up on the unresolved comparison

I repeated **both starts** of the strict full expanded joint block with a 240-call limit. The starts converged after 221 and 11 calls. Both matched the retained endpoints and passed the original independent checks. Unexposed NMSE reached 0.0121548341 from 0.0121548386, a relative reduction of 0.000037%. The glucose window RMSE was 0.145372, the disposal peak was 0.181155 and insulin peak timing MAE remained 14.36 minutes. No practical improvement emerged from the longer solve. The 100-call comparison remains unresolved in the main table. To reproduce this diagnostic, pass `--budget 240` and a new output directory to the same command and inspect the full expanded `levels` and `coupled` row. That command reruns all arms at the extended budget.

[Extended two-start replay](../output/orion-coupled-refit-20261218/extension/t2-easy/full/expanded/levels-coupled-replay.json) · [Handoff for construction](../work/agent-comms/2026-12-18-orion-coupled-refits.md)
