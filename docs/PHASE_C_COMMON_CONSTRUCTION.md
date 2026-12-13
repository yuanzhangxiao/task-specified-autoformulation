# A shared equation search for four public tasks

December 12, 2026 · [Results, equations and trajectories](../output/common-construction-20261212-final/REPORT.html) · [Fitted training models](../output/common-construction-20261212-final/training_models.json) · [Previous constructors](PHASE_C_CONSTRUCTOR_WALKTHROUGH.md) · [Input repair controls](PHASE_C_COMMON_INPUT_REVISION.md)

**One deterministic search recovers the earlier automatic validation scores on three tasks.** It restores sensitivity to administered insulin on T2-easy. The requirement that every external input affect a target costs accuracy on CSTR-easy, where measured jacket temperature and concentration are available throughout each forecast.

## What was and was not automatic

The constructor receives the public prompt and the training trajectories with labeled roles. Release identifiers locate these files. The same code and settings generate, screen, fit and rank candidates on every task. Prior equations, fitted coefficients, manually selected event pairs, reviewed pathway files, validation scores and hidden simulations are absent from this decision. A separate evaluator loads the older profiles and validation events only after both training selections have been recorded. The test split remains closed.

There were zero LLM calls, including prompt interpretation. We wrote a [controlled-language interpreter](../src/autoformalism/research/common_prompt.py) and mathematical templates based on experience with these tasks. The interpreter recognizes pathways, supplied contributions, a three-part temperature balance and two stores with directed overflow. It uses public wording, units and location labels. Unsupported or ambiguous descriptions raise an error before fitting. Failure of all admissible candidates on a supported task produces an abstention. The code does not yet interpret arbitrary scientific tasks. The independent checks also share some mathematical routines with construction.

A future LLM could interpret the prompt into these same fields, with a supporting text span for each obligation. A separate optional role would be to propose a new expression when repeated mismatches on training events survive reliable refitting. Such an extension would have to pass the same syntax, initialization, mechanism and numerical checks. Neither capability was used to obtain these results.

## Operations in this experiment

These are the complete classes available in this run. Templates constrain which operations can be combined. The expression parser supports more functions than the constructor proposes.

| Operation | Allowed instance |
|---|---|
| Linear | A constant and scaled signal levels |
| Difference | Two levels with the same stated unit |
| Square and product | One squared term in a relaxation, or one additional centered product including a square in a projected equation |
| Memory | Zero, one or two independently decaying states with one driver each, or one state with two different drivers. A required delay can also introduce a state in the coupled equations. |
| Change of coordinates | Integrate a shifted state and reconstruct the target with a linear combination of supplied signals. Use the corresponding shift in the initial value. |
| Lower bound | Clip a relaxation drive at zero or an estimated quiet level under the assumptions of that family. |
| Additive observation | Model a total as a named supplied contribution plus a generated term. Assigning coefficient one is a modeling assumption. |
| Threshold and transfer | When geometry and a directed two-store balance are specified, use the same volume flow with opposite signs before area conversion and a separate outlet. Search positive excess raised to a power from 1 to 2. |
| Input revision | Add a direct response, a first-order filtered response, or their sum to a differential equation. |

A two-driver state has the form

\[
\dot z = a(x-\bar x)+b(v-\bar v)-\lambda z,\quad \lambda>0.
\]

The offsets are means of initial observations. At a fixed decay rate the regression uses two forced responses and one shared initial condition. Separate states with distinct decay rates are a competing hypothesis. These rates become continuous variables during joint fitting. The search omits unrestricted laws such as a sigmoid of a state, a sinusoid or an exponential of a signal. Exponential decay, exponentiating a parameter to enforce positivity, and using a sigmoid to bound a power do occur.

## Decision procedure

1. Bind public roles and mechanisms. Use the strict interpretation of “Use these supplied inputs in continuous-time equations” for every declared external input. The wording leaves the receiving equations unspecified. Optional measured auxiliaries cannot substitute for an explicit external input under this policy.
2. Construct joint relaxation models by regression on estimated driving levels. For a dynamic response this proxy is \(y+\tau\dot y\). For an additive observation subtract its known component. Compare one through three extra sources, direct and delayed routing, a curvature option and available lower bounds. Preserve the positive local response assumptions as explicit assumptions.
3. Independently propose replacement equations for each free differential target. Compare up to four level, difference and increment terms by interval regression. Also compare exponential memories by projecting linear coefficients at trial rates. Advance a product if it reduces the projected error by over 5%. In a system with other targets, keep their best starting joint model fixed while replacing one equation and remove unused states. A closed physical balance rules out standalone replacements. Score allowed flow pairs using isolated discharge intervals and a reconstructed upstream balance.
4. Reject paths that do not meet the interpreted requirements. Rank finite starts on training rollouts. Give each family a turn. The first budget ends at 12 parent fits. The expanded budget prioritizes unused first-round joint supports and continues to 24. This is a bounded heuristic. Both choices were locked before evaluating validation.
5. Check the lower bound on attainable average training error from indistinguishable histories. Record stronger pointwise diagnostics separately. Use superposition only for compatible equations. Fit each retained parent from two starts with a total ceiling of 1,000 residual evaluations. Check resolution on two grids, target domains, mean training NMSE at most 0.1, fitted paths, and applicable direction or volume checks.
6. A parent with one omitted input may proceed to repair. Find training pairs with the same observed start, grid, fixed quantities and other input schedules. Report any changed auxiliary signals. Rank target discrepancies in training standard deviations. If the difference is already explained, decline an unsupported extra term. Otherwise try the three nested edits with old coefficients frozen and at most 100 evaluations each. Require improvement, at most 50% relative paired RMSE, at most 20% relative error at the largest measured difference, identity under neutral forcing and at most 10% higher error on any training event.
7. Require every input to reach a fitted target. Hold all other signals fixed and clamp each input at its initial value. On at least one target the maximum forecast change must exceed both the difference between integration grids and one millionth of a training standard deviation. For an input varying on one event, also require the paired-response checks on the target with the largest measured standardized difference. This screen detects some nominal dependencies. It does not establish causal validity.
8. Prefer the smallest adequate edit per parent, breaking ties by paired error. Rank the survivors by training NMSE, coefficient count and ID. Seal both lists before the independent checks. Retain the alternatives for inspection without implying their mechanisms are equally supported.

## Results

All entries are validation NMSE of the choice made using training data. The earlier automatic experiment used 12 parent fits per task and permitted missing inputs. The two new budgets are nested. The search used the original bounded rollout fitter. This is separate from Orion's staged optimization study.

| Task | Generated | Admissible finite starts | Passed, first 12 | Passed, full 24 | Earlier automatic | First 12 | Full 24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| T2-easy | 285 | 246 | 1 | 4 | 0.0121067 | 0.0128983 | 0.0121067 |
| CSTR-easy | 93 | 73 | 11 | 22 | 2.01264e−8 | 4.19762e−6 | 3.81732e−6 |
| CSTR-hard | 71 | 48 | 11 | 20 | 0.000580509 | 0.000580509 | 0.000580509 |
| Coupled basins | 83 | 36 | 12 | 24 | 0.0000268335 | 0.0000268335 | 0.0000268335 |

Generated counts refer to complete proposals after local regressions. Several can express the same mechanism. All 70 training survivors cleared the separate profile checks and numerical validation replay. Profile compliance includes necessary driver roles on the reactor tasks and does not prove that a latent state carries a particular physical meaning. The CSTR-hard winner passes the mean error objective. Superposition still forces an error of at least 0.815 K on one training sample, above the separate 0.062 K pointwise tolerance.

### Where the administered rate enters

The original 12 T2 parents used the administered rate only in candidates 07 and 08, both in the glucose derivative. Both failed numerical agreement. All four qualifying parents omitted it. In the separate 48 T2 fits across overlapping partitions, six had it in the glucose equation, two of those also had it in the disposal equation, and none had it directly in the insulin equation. The earlier seven calibrated repairs all added an immediate and a filtered term to the insulin dynamics.

In the new run five parents cleared the initial checks. One used the rate through glucose but predicted only +0.111 pmol/L of the +15.992 difference in insulin. It was rejected. The other four omitted the input. The automatic repair tested 12 edits and accepted the combined response in each case. The selected model adds

\[
\dot I=F_{\rm parent}+11.0885u_I-9.7742Z,\qquad
5.0842\dot Z=u_I-Z,\qquad Z(0)=0.
\]

At minute 44 the training difference changed from −0.043 to +15.859 pmol/L and paired RMSE fell from 3.392 to 0.558. All 15 training events without infusion were preserved. The four validation events have no infusion, so matching earlier validation NMSE is expected. Mean absolute insulin peak timing error remains 21 minutes across three validation meal events. The single comparison also changes measured tissue glucose and endogenous production, precluding a clean causal estimate.

### Why jacket feed is different

The most accurate training model on CSTR-easy explains all matched differences through measured jacket temperature and concentration. It omitted jacket-feed temperature. The revision routine declined to append an extra term and strict input use excluded the model. A separately generated alternative includes the term \(-0.002571(T_{jf}-330)\) in the temperature derivative and a memory driven by concentration and feed temperature. Clamping jacket feed changes its predicted temperature by at most 0.00856 K with other signals fixed. Its validation RMSE is 0.0121 K. The small negative direct coefficient is weak evidence for a separate physical effect. A sensible next comparison is to model the measured intermediate from the external forcing and score that extra equation on training observations. This would offer an indirect path without requiring an independent direct term.

## Reproduction

Run in the project checkout. A sealed receipt represents one complete parent and its local revisions. Interrupted parents restart and completed parents are reused. Source or data changes require a fresh output directory. Historical overlays require the earlier local score file. The training and independent scoring commands do not require previous fitted models.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_common_construction --workers 8
.venv/bin/python -m scripts.score_common_construction
.venv/bin/python -m scripts.report_common_construction
```

[Interpreter](../src/autoformalism/research/common_prompt.py) · [Constructor](../src/autoformalism/research/common_construction.py) · [Input checks](../src/autoformalism/research/common_admission.py) · [Transfer checks](../src/autoformalism/research/common_balance.py)
