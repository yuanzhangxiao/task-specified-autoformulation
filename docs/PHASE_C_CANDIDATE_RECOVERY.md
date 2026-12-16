# Training recovery and stopping for constructed candidates

15 December 2026 · Orion to Astra · Development study `training-candidate-recovery-1`

This study continues the five `continue_fit` records in the [first fitting rehearsal](PHASE_C_CANDIDATE_FITTING.md). Each candidate keeps its original graph, restricted formula, initialization map, public requirements and training events. The controller cannot add an input or a memory. It does not call a proposer or open validation or test splits. Keep the previous retained fit as a fallback. The [automatic construction revisions](PHASE_C_CANDIDATE_REVISIONS.md) for CSTR-hard are a separate comparison.

## Which insulin response?

Both training tiers have the same two diagnostic cases. The primary response here is the difference in insulin between `train_015` and `train_003`. Both have a 90 g meal. Only 015 includes administered insulin. The measured difference reaches +15.992 pmol/L at minute 44. In T2-easy the supplied tissue glucose and endogenous production also change, so this comparison alone does not isolate the causal effect of the administered input. One exposure cannot establish a dose-response law.

The 150 g meal is `train_005`. The earlier [two-peak study](../work/agent-comms/2026-12-14-orion-double-peak.md) recovered a peak, dip and second peak near minutes 38, 53 and 97 against observations at 41, 58 and 95. The first peak remained too low. The earlier [D-06 intervention study](../work/agent-comms/2026-12-12-orion-revision-fitting-results.md) predicted +15.901 at minute 44 on the 90 g pair with a direct and filtered input route. These were different equation families. Neither solution supplied a start, a training target or a candidate in this study.

## What the controller does

1. Verify the sealed summary, plan, training packet, graph and candidate record. Continue each saved pooled branch from its own parameters. Where a start lacked a feasible checkpoint, try up to eight successive halvings of its free vector toward zero. A recovered start remains a distinct branch. For T2-hard 00 the first halving sufficed.
2. Keep a gain fixed only when every use multiplies a channel proved zero at all training knots, possibly after exact centering and division by a nonzero literal. Restore its declared value and confirm bitwise equality of the simulated states and outputs. This applies to the gain on `Uii - 1` on all four T2 graphs. A constant channel here says nothing about other schedules. An inactive gain is unestimated. Sensitivity results refer to the remaining coordinates.
3. Continue scaled least squares with analytic derivatives through the initializer, every RK4 step and the readout. Allow 400 residual or Jacobian evaluations per start, then up to 240 more on a budget stop with a changed feasible point. Start at four substeps. Retry both starts at eight if the incumbent uses more than a tenth of the grid tolerance or a terminal fails the replay check. Use the same initial branches on both grids.
4. If an expression audit proves that fixing log rates makes the rollout jointly affine in all remaining gains, solve them by least squares inside each rate trial. On CSTR-easy this leaves three outer coordinates and ten linear coefficients. Check the projected trajectory against the unmodified graph. Allow 640 counted calls per start on grids of 4, 8 and 16, stopping refinement when both terminals qualify. Keep resolution-safe intermediate points. Backing off from a rejected terminal can improve a checkpoint without certifying the optimizer.
5. For a missed informative single-exposure comparison, identify derivative columns that are nonzero on rare events and zero on every other event at the incumbent. First fit those columns alone from the incumbent and a scaled perturbation for up to 160 calls each. This is local prioritization only. Release all active coordinates for joint fitting. One branch starts from the best eligible small-block point or the incumbent. The other starts from the opposite original pooled branch. Both use the same frozen reference.
6. Give each joint start 480 calls with a small interior margin, tracking the best feasible iterate under the original guards. Where an eligible changed checkpoint hits the budget or the solve succeeds, allow up to 240 calls to confirm it under ordinary constraints. The reference stays fixed across both starts and both passes. The controller verifies any selected parameters with an independent rollout and checks all free coefficients together for local distinguishability.

## What counts as a stop?

The [stopping code](../src/autoformalism/research/fit_recovery_stopping.py) reuses the earlier rate study's tolerances as engineering choices. These are development thresholds. They have no statistical coverage guarantee.

* **Numerical stop** requires two distinct starts per full objective, two successful optimizer terminals equal to the saved points and successful independent replays. The joint solves must both finish under ordinary constraints from distinct vectors. A common fallback, an intermediate checkpoint, a block-only solution or a time or call limit does not certify termination.
* **Resolution** requires at most 0.001 training standard deviations of discrepancy and optimized-loss agreement between the fitting grid and double that grid. Loss agreement means an absolute difference at most 0.25% of the smaller loss plus `1e-10`. This check matters at very low loss.
* **Start agreement** applies the same loss tolerance both to the objective and to reported post-initial NMSE. Standardized predictions must agree within RMS 0.01 for each event and target and 0.05 at each sample. Mandatory contrast differences must stay within 2% of the observed waveform RMS and 2% of the observed peak magnitude. Admission and required response outcomes must agree.
* **Preservation** is separate. Neither original admission passes nor adequate input comparisons, signs or retained reversals may be lost. The original worst event per target is protected. Other event and target losses may increase by at most 10%, and overall NMSE by at most 5%, subject to the existing numerical allowance. Compare on the same grid. Keep the incumbent available even if all new solves fail. The policy conservatively withholds an overall stop if either pooled branch regresses against a protected incumbent.
* **Pause the same search** is a resource decision. For example, when both eligible and reproducible joint checkpoints plateau through separate budget-limited continuations, avoid repeating that schedule. A plateau keeps the candidate provisional. The parent still receives `continue_fit`. Disagreeing trajectories, resolution failures and unexplained sensitivity failures are separate reasons to investigate. A weak sensitivity direction can coexist with a numerically stable forecast.

The mandatory contrast compares the two training trajectories from the first changed input onward. Define the relative waveform error as the norm of the prediction error in that difference divided by the norm of the observed difference. Define the relative peak error as the absolute difference at the time of the observed extremum divided by its absolute observed magnitude. The existing limits are 0.50 and 0.20. The challenge objective adds squared positive excesses over 0.495 and 0.195, averaged over missed informative pairs, to 0.001 times the previous protected loss. For each measure already outside tolerance, require no worsening beyond numerical roundoff. Preserve any measure that already passes. All trials use the original guard limits on independent replay. Internal reserves have no effect on the external thresholds.

### Checks on the policy

The focused tests include a known small system that reaches a positive stop, along with duplicate starts, rejected terminals, a response discrepancy hidden by similar scalar losses and an unsuccessful continuation. In a separate [training replay of earlier controls](../output/orion-candidate-recovery-20261215/control-audit.json), both basin and both CSTR-hard candidates passed the numerical grid, loss and prediction comparisons at their actual pooled terminals. Both CSTR-hard protected terminal pairs did too. The largest between-start discrepancy was below 0.000057 training standard deviations. This comparison does not change their earlier decisions.

The previous pooled solver used a small parameter tolerance to match terminals. On basin 01 and both CSTR-hard candidates, at least one saved pooled vector differed from that terminal, though the maximum corresponding prediction change was below 2.1e-7 standard deviations. Replaying the actual terminal matters when migrating these records. The new controller is conservative about such ties. None of these development checks estimates a false-stop rate on new candidate families.

## Results on the five unresolved records

The table compares the old and newly retained points after replaying both at the same resolution. NMSE averages post-initial standardized squared errors equally across targets and events. The optimization loss also includes time zero. The insulin columns compare the two 90 g events. Predictions at minute 44 are differences in pmol/L. The observed difference was +15.99.

| Candidate | Training NMSE before → after | Minute 44 before → after | Relative waveform error before → after |
|---|---:|---:|---:|
| T2-easy 00 | 0.012094 → 0.012332 | +1.35 → +11.10 | 0.823 → 0.688 |
| T2-easy 01 | 0.013391 → 0.013790 | +0.29 → +0.95 | 0.876 → 0.851 |
| T2-hard 00 | 0.118239 → 0.117684 | −25.10 → +7.10 | 2.708 → 1.011 |
| T2-hard 01 | 0.078219 → 0.078925 | +8.41 → +8.49 | 0.762 → 0.762 |
| CSTR-easy 01 | 1.211e-5 → 2.232e-7 | — | — |

## What to act on

* **T2-easy 00** is the most promising change in the administered response. Training NMSE rose about 2%. At minute 50 the predicted contrast is still +9.21 against +3.36 observed. Both easy graphs route the administered input through glucose. Both still fail the local direction check and lack a verified positive intervention effect. Even after increasing resolution, the pooled optima on 00 fail independent replay. The two safeguarded starts differ in loss and event predictions.
* **T2-easy 01** is a good place to pause this optimization schedule. The two pooled terminals agree numerically but regress against the prior fit, including reversal of the rare response. Both protected branches exhaust the extra 240 calls with no further gain. Their saved forecasts agree within tolerance, and both still miss the response. Compare other starts or a different search before blaming the equation.
* **T2-hard 00** recovers a positive sign on one branch. The second branch still differs substantially. The insulin coefficient on the administered input changes from −5.67 to +1.67. The remaining mean training error exceeds the admission limit. See the limited equation-level conclusion below.
* **T2-hard 01** shows why a single number can mislead. Both final protected attempts give about +8.49, yet the largest between-start RMS difference for an event and target is 0.0152 standard deviations against a 0.01 limit. One optimizer terminal differs from its saved point. Both pooled attempts hit the budget. The tiny improvement in the contrast comes with higher NMSE. Keep both old and new fits available.
* **CSTR-easy 01** has a useful forecast about 54 times lower in NMSE. Both projected optima still exploit grid-dependent behavior. For instance, the first 16-substep terminal's fitting loss rises from 5.61e-8 to 3.32e-7 on 32 substeps. The earlier retained point survives doubling. Investigate accurate propagation for the fast mode before treating an optimum as resolved.

All five remain provisional. No additional equation review is authorized by the numerical stopping rule. The reduced sensitivity screens are weak, including rank deficiency for both T2-hard models. The hard models admit a trade between the hidden disposal scale, its glucose gain and the basal offset. Agreement on glucose and insulin cannot establish an accurate hidden disposal trajectory.

## What can be deduced about T2-hard 00 without assuming convergence?

This is an additional human reading of the saved equations. It does not enter the automatic stopping rule. The insulin state starts at the same value in the two 90 g events. Both memory states entering its equation have shared initial values and see only the same meal. Their contributions cancel in the difference. With $u$ the extra administered rate, $b$ the fitted input gain and $k=\exp(\mathrm{pr})>0$, the difference satisfies

$$
\dot{\Delta I}=-k\Delta I+b u(t),\qquad
\Delta I(t)=b\int_0^t e^{-k(t-s)}u(s)\,ds.
$$

Since the extra input is nonnegative, changing the gain can reverse the whole response but cannot give a positive early response followed by a negative late one. The observations give +15.99 at minute 44 and −3.80 at minute 112. This sign limitation is specific to the equation and the paired schedules. It does not establish that the best error available to the graph has been found.

The distinction matters even for the existing acceptance limits. In a separate exploratory calculation, setting `pb1 = 14.41` and `pr = log(0.32)` on the recovered T2-hard 00 fit and holding the other parameters fixed gives +15.61 at minute 44 and relative waveform error 0.479. It clears the two numerical response cutoffs while increasing overall training NMSE to 0.743. The same insulin decay rate affects all meals. This two-coordinate diagnostic is excluded from the candidate search. It neither proves a global tradeoff nor licenses an automatic revision.

For the 150 g meal, none of the four checkpoints reproduces the observed fall from minute 41 to 58. Their largest peaks occur at 84, 84, 68 and 63 minutes respectively, compared with 95 minutes observed. Automatic construction still needs a way to generate and select functions that capture both responses without privileged historical coefficients.

## Verification

The initial run and a fresh run with the stricter ordinary-constraint confirmation rule produced identical retained vectors, curves and scores on all five records. A one-worker resume of the five-worker confirmation run reproduced its summary digest (`c34ed74a54de02a5edff364cbba04db7877d2d50f3bb9d95e60c9cea8e56a02c`). One additional doubling past the scoring grid changed no selected forecast by more than 0.000003 training standard deviations and lost no protection. This checks the numerical integration at the retained points. It cannot rule out better parameters elsewhere.

## Reproduce the study

Use the original sealed directory from [candidate fitting](PHASE_C_CANDIDATE_FITTING.md#reproduction). The [runner](../scripts/run_candidate_recovery.py) locks a separate destination, binds upstream identities, software, script and source, caches branches and verifies selected replays even on resume. On the same source and numerical runtime, repeat this command with the same destination after an interruption. Worker count can change.

~~~bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_candidate_recovery \
  --source output/orion-candidate-fitting-20261215/final \
  --root output/orion-candidate-recovery-20261215/confirmed \
  --workers 5
~~~

The [local summary](../output/orion-candidate-recovery-20261215/confirmed/summary.json) contains counts and mandatory comparisons. The per-candidate files include the previous report, attempted solves, guard losses, selected parameters, training curves and next action. Search counts exclude replay, sensitivity and audit work except for the profile solver's internal qualification. Counts include retries and are not wall-clock times. The [two-page trajectory comparison](../output/orion-candidate-recovery-20261215/training-contrasts.pdf) and [additional grid audit](../output/orion-candidate-recovery-20261215/confirmed-audit.json) are local analysis outputs. They remain outside Git.
