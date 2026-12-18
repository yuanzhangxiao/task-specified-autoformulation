# Protecting intervention responses in the training rehearsal

December 17, 2026 · [Forecasts, equations and absolute trajectories](../output/protected-rehearsal-20261217/rehearsal/REPORT.html) · [Orion’s fitting study](PHASE_C_GUARDED_EFFECTS.md) · [Previous rehearsal](PHASE_C_RESPONSE_REHEARSAL.md) · [How the pipeline chooses its next action](PHASE_C_TRAINING_ACTIONS.md)

**Three tasks passed. The pipeline recovered the T2-easy insulin difference automatically, with persistent errors in the individual trajectories.** All 17 selected models passed the independent pathway review. Of those, 11 met the strict training checks and six qualified with a recurring-error warning. Eight decisions remained abstentions. Rerunning from checkpoints reproduced the decision and score hashes.

| Task | Omitted events forecast | Of these, with warnings | Panel NMSE | Worst issued NMSE | All-training model | Panel decision |
|---|---:|---:|---:|---:|---|---|
| Coupled basins | 6/6 | 0 | 0.00001252 | 0.00002513 | Strict | Pass |
| CSTR-easy | 16/16 | 0 | 6.42e−8 | 2.30e−7 | Strict | Pass |
| CSTR-hard | 16/16 | 12 | 0.034077 | 0.31443 | Warning | Pass |
| T2-easy | 4/16 | 4 | — | 0.01208 | Warning | Withhold |
| T2-hard | 0/16 | 0 | — | — | None | Withhold |

The three complete means are identical to the previous rehearsal. Seven CSTR-hard trajectories still miss an extremum. Its pass reflects the **mean** rule, with no bound on the worst trajectory. Under a strict policy that disallowed all recurring-error warnings, only coupled basins and CSTR-easy would have complete coverage.

The previous rehearsal issued no T2 forecasts. This time, one of four T2-easy fits qualified to forecast its omitted group. Its mean NMSE of **0.007011** describes only `train_001`, `train_007`, `train_008` and `train_014`. Three of the four missed at least one extremum. None includes administration. The full-data model and the model used for these four forecasts came from different fitting sets. No result here tests generalization to another administration schedule.

## What the T2-easy recovery achieved

On all 16 training trajectories the final NMSE was 0.0121185. One start reached its evaluation limit on the first grid. On the finer retry, both converged in five evaluations each from their saved candidates. The two starts agreed on fit quality. The local sensitivity rank was 30 of 31, so these data do not establish unique parameters.

For administration input $u$, the selected equation adds the following two contributions to the insulin derivative, with coefficients rounded for display.

\[
\dot I = f_{\rm endogenous} + 12.705u - 13.209z,
\qquad \dot z=(u-z)/2.927, \qquad z(0)=0.
\]

The immediate term can raise insulin while the input is on. The filtered term persists briefly after the input stops. The fitter estimated the two signs freely. The [complete model](../output/protected-rehearsal-20261217/rehearsal/t2-easy/full/choice.json) includes the endogenous term and refitted parameters.

| Insulin difference, pmol/L | Observed | Original parent | Restricted revision | Protected refit |
|---|---:|---:|---:|---:|
| At minute 44 | +15.992 | +1.354 | +15.734 | +15.840 |

The sign reversed at minute 55 versus 56 observed. At minute 60 the fit gave −1.222 versus −1.656 observed. The refit retained 80.1% of the restricted model’s conditional glucose peak on all 11 eligible meal inputs. Even the largest retained effect was just 0.101 mg/kg. The bound was active. This is weak evidence for the magnitude of the direct pathway.

The following [post-selection check](PHASE_C_PAIRED_LEVELS.md) used the same measured pair for all channels. The level error uses both individual curves. The difference error uses their subtraction. Both RMSE columns cover minutes 30 through 300.

| Output | Observed difference at minute 44 | Predicted difference | Level RMSE | Difference RMSE |
|---|---:|---:|---:|---:|
| Plasma glucose mass, mg/kg | −0.134 | +8.750 | 3.994 | 2.146 |
| Insulin, pmol/L | +15.992 | +15.840 | 12.761 | 0.446 |
| Disposal, mg/kg/min | +0.0984 | +0.1002 | 0.151 | 0.0251 |

At minute 300 insulin was low by 9.48 and 9.42 pmol/L on the control and exposed schedules. Subtraction almost cancels that error. A small difference error cannot certify accurate levels. The pipeline recorded 34 recurring discrepancies across the three outputs and returned `review_equations`. The separate warning rule permitted this training model. The next experiment should test whether a revision can improve the other outputs and the individual curves while retaining the insulin response.

## Experimental design

The same command processes five public tasks. It constructs fresh candidates, fits two parents per eligible training set and can revise them. It uses the deterministic prompt reader and the current equation families. No archived vector, manually chosen equation, event pair, time point or model enters the search. The earlier studies informed the design. These are development results on previously studied training data. Official validation and test stay closed.

Each task has one fit to all training trajectories and four runs that each omit a different group. The split uses only identifiers. The algorithm decides whether it can issue forecasts for the entire group and locks all 25 decisions before scoring. The rollout receives the allowed initial observations and supplied signals, with no subsequent target measurements. Independent review of public pathways runs after the lock.

The panel requires forecasts for every omitted trajectory, a model fitted on all training events and mean NMSE at most 0.10. We exclude time zero, normalize using the target standard deviations in each fitting set, and weight targets and events equally. An incomplete panel has no overall NMSE. A mean over the forecasts actually made can be informative but may favor easy cases.

## Control and matched comparisons

We reran the guarded search twice, once with [the original implementation](../output/protected-rehearsal-20261217/base/completed.json) and once with the generalized signed checks. [All 25 decisions matched](../output/protected-rehearsal-20261217/parent-control.log), including selected coefficients and prediction hashes. Both spent 149,177 search evaluations. Before the warning and additional recovery steps there were 11 selections, four feature warnings, six numerically unresolved fits and four missing comparisons. The two sign implementations agree on this panel because the only applicable explicit input sign was positive. Negative signs are covered by a separate controlled test.

Each T2 variant contains just one training schedule with nonzero administered insulin. When `train_015` is omitted, the input never changes in the fitting set. When `train_003` is omitted, the comparison lacks its matched control. The original data requests remain in both cases. Eight of 16 forecasts per variant are therefore unavailable under this split and evidence rule, even with a perfect optimizer.

The full-data revision identified `train_015` minus `train_003` and minute 44 from the observed insulin response. The recorded difference was +15.992 pmol/L. The supplied EGP and tissue glucose trajectories also change. This contrast does not isolate the causal effect of administration.

* **T2-easy.** The two original fits had NMSE 0.012094 and 0.012091 but failed numerical agreement. Each produced one eligible restricted revision using both an immediate and a filtered contribution. They predicted +15.734 and +15.728 at the observed peak. The former advanced on lower relative waveform RMSE (0.11354 versus 0.11369). No manual choice was made between parents.
* **T2-hard.** The same two-term form reproduced +15.94. Training NMSE was 0.12463 and the simulated insulin minimum on `train_005` was −0.123 pmol/L at time 5.75. Both starts failed the accuracy and between-observation domain checks. The revision could not advance. These are two failed parameter estimates, insufficient to exclude this equation family.

The remaining subset decisions separate missing evidence from failed fitting.

| Fitting set | Evidence | Decision |
|---|---|---|
| T2-easy excluding group 0 | Neither parent had a replayable fit | No starting point for recovery |
| T2-easy excluding group 1 | The second parent yielded a combined revision, both starts agreed, eight removal checks passed | Forecast four events with warnings |
| T2-hard excluding group 0 | Both starts converged near 0.058 NMSE but lost the glucose reversal on `train_008`. Neither finer retry found a usable solution within 500 evaluations. | Keep restricted fit for diagnosis |
| T2-hard excluding group 1 | One parent lacked an independently movable input gain and the other had no replayable fit | No supported revision |

## Implementation

[The runner](../scripts/run_response_rehearsal.py) connects [the recovery decision](../scripts/protected_response.py) to [Orion’s constrained refit](../scripts/continue_guarded_response.py). [Direction checks](../src/autoformalism/research/intervention_guards.py) and [independent replay](../src/autoformalism/research/discovery_checks.py) use the same sign convention. [Scoring](../scripts/score_response_rehearsal.py) and [reporting](../scripts/report_protected_rehearsal.py) keep training diagnostics separate from omitted-event forecasts. The added output-level analysis uses Orion’s `paired_levels.assess` after the decision lock.

## How recovery works

1. **Check the evidence.** If the required comparison lacks an exposure or matched control, keep the abstention and the data request. A mathematical exclusion applies only to the tested hypothesis under its assumptions. Exhausting an optimization budget leaves that fit unresolved.
2. **Preserve earlier successes.** Keep a selected model. The separate warning policy may also keep a model whose only remaining issue is a recurring error at an extremum. It still has to pass the forecast, mechanism, numerical and domain checks.
3. **Test a small equation change.** If no fit qualifies, identify each parent's strongest failed mandatory response to a rarely varied input. This revision supports one exposure starting at zero, with a matched control, and requires separately adjustable gains. Test unchanged equations first, then eligible direct, filtered or combined terms. Keep the other coefficients fixed. Check both starts, each with up to 120 evaluations, and replay using four and eight RK4 substeps per observation interval. Preserve the unexposed curves from the control with the audited local sign. A restricted fit alone cannot authorize a forecast.
4. **Choose one candidate across the parents.** Rank passing solutions by relative error of the difference curve, training NMSE, coefficient count and fixed tie breakers. Release all supported parameters in the winning equation. Give each of two starts 1,500 evaluations at eight substeps. If they do not agree, allow one retry of up to 500 evaluations per start at sixteen substeps. A saved feasible iterate can initialize the retry. Both terminal solutions must replay without violations and agree on training NMSE, objective and score within 5% plus numerical tolerance.
5. **Protect both references.** Intersect limits derived from the original parent and the restricted revision. Allow at most 5% higher overall NMSE and 10% higher target and event losses, with no increase on each target’s previously worst event apart from roundoff. This prevents two successive 10% increases. Protect the repaired rise, peak, recovery, reversal and tail where present. Rerun the ordinary checks, including the initial-only forecast replay. Keep unresolved fits for diagnosis.

## Which signs can be constrained?

An output’s physical domain, the sign of a local derivative and the response to removing a whole input are distinct. Only the second can imply a coefficient bound. The public interpreter records the source, driver, target, direction, kind of response and the basis of the sign. The protected fit requires a matching successful local audit. It recognizes a direct additive gain multiplying an untransformed input, with the gain used once. A negative local derivative gives an upper bound and a positive one gives a lower bound. Delays, algebraic shortcuts, shared gains and nonlinear expressions do not acquire a sign by analogy. The fitter currently supports positive or nonnegative targets.

For a verified signed response, let $s$ be +1 or −1. In each eligible event, simulate the model again with the driver set to zero, keeping the other signals and initialization fixed. Measure

\[
P_s = \max_t s\{\hat y(t;u)-\hat y(t;0)\}.
\]

This includes indirect effects through simulated states. Require at least 80% of the restricted fit’s signed peak on every eligible schedule. The optimizer uses a small reserve of 0.1 percentage points and replay enforces the original limit. This is an experimental preservation rule. A very small response can still pass. Neither a sign nor a retained percentage establishes a biological effect size.

The rule uses equation structure and declared hypotheses. It does not test the benchmark name or particular variable names. The current prompt reader still assumes a positive local effect in one supported class of pathway descriptions. For instance, the T2-easy prompt requires a meal pathway but does not prescribe its sign. The positive local sign is a model assumption. This gives no basis for constraining the administration coefficients to be positive. Separate synthetic tests cover negative effects and ambiguous declarations. This experiment does not establish general interpretation of inhibitory prose.

## Reproduction

Use the project environment from the checkout used for the study. Choose a new output directory for a changed implementation or policy. Repeat identical commands to resume. The signed parent search is checkpointed separately so the recovery can be run on the very same decisions.

```bash
set -e
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
r=output/protected-repeat
python -m scripts.run_joint_rehearsal --guarded --workers 8 --root "$r/joint"
python -m scripts.run_response_rehearsal --protected --workers 6 --root "$r/rehearsal" --reuse "$r/joint"
python -m scripts.score_response_rehearsal --root "$r/rehearsal" --reuse "$r/joint"
python -m scripts.report_protected_rehearsal --root "$r/rehearsal"
```

For a single construction command, omit the first command and remove both `--reuse` arguments. The recorded run isolated source files from concurrent development by using a snapshot of `84ecfa4e` with the changes in this study. The verification files for independent review were added to that snapshot only after the lock.

[Registered policy](../output/protected-rehearsal-20261217/protocol-registration.json) · [Parent decisions](../output/protected-rehearsal-20261217/joint/completed.json) · [Locked choices](../output/protected-rehearsal-20261217/rehearsal/locked.json) · [Scores](../output/protected-rehearsal-20261217/rehearsal/assessment.json)
