# Can a program detect and repair an omitted input?

December 12, 2026 · T2-easy · [Plots, equations and checks](../output/prompt-input-revision-20261212/REPORT.html) · [Earlier construction on all four tasks](PHASE_C_CONSTRUCTOR_WALKTHROUGH.md)

The program found a missing administered-insulin input, chose the insulin equation and added a fast and a slower response. It reduced the error in the difference between two training runs by 84%. It exactly preserved all predictions on the 15 training runs without infusion and on all four validation runs. **The only infusion was used to fit this repair. Its accuracy on a different infusion is unknown.**

## What was given to the program

| Stage | Available information |
|---|---|
| Construction, fitting, diagnosis and revision | The [public prompt](../artifacts/phase-c-development-final-v2/public/phase_c_dalla_man_t2_canonical_named_easy_rates_v1/proposer_prompt.txt) and the corresponding training file with 16 trajectories. Column groups identify targets, auxiliaries and external inputs. |
| Rules written before the run | A grammar for the prompt, modeling assumptions, the coupled-equation constructor, numerical fitter, event matching and scoring rules, three possible equation changes, budgets and acceptance thresholds. |
| Evaluation after the decision was locked | The existing mechanism, target and sign specifications, four validation trajectories and the previous validation forecasts for comparison. |

No model, trajectory pair, time, receiving equation, discrepancy value or precomputed mapping was passed to the training command. The default packet selects this benchmark. The launcher explicitly chooses a coupled-system constructor. We designed the repair family after seeing the earlier failure on this benchmark. This is a test of automatic execution on a known problem. Transfer to unseen tasks remains open.

### How the prompt became constraints

The [parser](../src/autoformalism/research/prompt_only_contract.py) checks channel roles against the file, reads units and matches named pathways to channel descriptions. It interprets the public instruction “Use these supplied inputs in continuous-time equations” as applying to **every declared external input**. The prompt separately allows omission of auxiliaries.

| Evidence from the prompt | Program interpretation |
|---|---|
| Meal timing and amount contribute to plasma glucose mass | Require a path from meal rate to \(G_p\). |
| Plasma insulin regulates the insulin-dependent part of disposal with a delay | Require a path from \(I\) through a memory state to \(U\). |
| \(U\) is total disposal and \(U_{ii}\) is a supplied contribution with matching units | Use \(U=U_{ii}+D\), with generated \(D\ge0\). |
| Meal and insulin rates are declared inputs | Require both to affect the model. The text leaves the receiving equation for administered insulin unspecified. |

The grammar covers a limited set of phrases. We assume positive local effects on the two named paths, a nonnegative concentration and one-way additive contributions. The word “regulates” alone leaves the sign open. Unrecognized or ambiguous supported clauses stop construction. The code does not infer arbitrary mechanisms from prose. The separate reviewed specifications are used for comparison after selection.

## A bounded algorithm

1. Run the existing [coupled search](../src/autoformalism/research/discovery_systems.py) with the extracted constraints. Generate 24 alternatives, shortlist 12, and fit each using two starts sharing at most 1,000 residual evaluations. Keep the models passing the initial path, sign, domain, integration and forecast checks as parents. They can still lack a declared input.
2. Trace each fitted target back to the declared external inputs. For a single input without a specified destination, check its response. If it has no effective route to any target, allow the new edits. If a route already exists but fails the response check, this version abstains. Multiple unassigned inputs are outside this experiment.
3. Find all training pairs with the same observation times, fixed quantities, initial target and auxiliary readings, and other external input schedules. One run must have zero input throughout and the other must start at zero and become active. Record later auxiliary differences. With no informative match, abstain.
4. For each target \(y\) and pair \(p\), compute \(d_{p,y}=y_{\mathrm{on}}-y_{\mathrm{off}}\) and its predicted counterpart from the first nonzero sample to the end. Choose the target with largest

   \[
   S_y=\frac{1}{s_y}\sqrt{\frac1P\sum_{p=1}^P
          \frac1{n_p}\sum_{k=1}^{n_p}(\hat d_{p,y,k}-d_{p,y,k})^2},
   \]

   where \(s_y\) is the training standard deviation. Ignore differences with RMS at most \(10^{-6}s_y\). Find the largest absolute measured difference for each pair. Its time is used for checking the fitted response.
5. Add \(a u\), \(b Z\), or \(a u+b Z\) to the selected equation. Whenever \(Z\) occurs, generate the state, links and initialization \(\tau\dot Z=u-Z,\ Z(0)=u(0)\). Freeze the parent coefficients. Fit the new gains and, if present, the log rate, to the full difference curve by least squares with equal weight per pair. Start with zero gains. Bound the time constant between the largest sample interval and the median event duration. Allow 100 residual evaluations per edit.
6. Repeat the original checks. Require effective input paths, an improved score, and on every matched pair a difference RMSE at most half the measured RMS and an error at the largest measured change of at most 20% of that change. Reject a revision if any individual event's normalized error grows by more than 10%. Set the input to zero while preserving all other signals and verify reproduction of the parent to \(10^{-10}\) training standard deviations. Verify the active input has a measurable effect. These are engineering thresholds selected for this pilot.
7. Among survivors choose the best parent by training NMSE, then the fewest new parameters, then the smallest paired error, then identifier. If none survive, abstain. Save the decision before starting the [separate scorer](../scripts/score_input_revision.py). The scorer compares the parsed and independently specified pathways by source, destination and kind, and evaluates the fitted equations against the reviewed requirements.

See the [training launcher](../scripts/run_input_revision.py) and [diagnosis, revisions and checks](../src/autoformalism/research/input_contrast_revision.py). This procedure searches a finite family and uses local numerical fits. It gives no guarantee of finding the best possible structure.

## What happened

Four of 12 parents passed the initial checks. All four omitted administered insulin. Each selected the same pair, training runs 003 and 015, and the same target, \(I\). The two runs share a 90 g meal and the same measured initial values. Their supplied \(EGP\) and \(G_t\) histories differ. For parent 06 the scores were 0.00303 for \(G_p\), 0.03042 for \(I\) and 0.01561 for \(U\). The interval started at minute 30. Minute 44 maximized the measured insulin difference.

| Parent 06 and edits | Predicted insulin difference at minute 44, pmol/L | Difference RMSE, pmol/L | Passed the new checks |
|---|---:|---:|---|
| Parent | −0.043 | 3.392 | No |
| Direct | +7.797 | 2.677 | No |
| Filtered | +6.809 | 2.798 | No |
| Direct and filtered | +15.859 | 0.558 | Yes |
| Observed | +15.992 | | |

Each of the four parents yielded one passing edit, always the combined form. All four passed the independent mechanism checks. The 12 parent fits consumed 9,522 residual evaluations and the 12 edits another 332. The selected model was **parent-06-both**. With \(u\) the administered rate, \(M\) the parent's scaled meal memory and time in minutes, its revised part is approximately

\[
\begin{aligned}
L &=\max\{25.587,-6.689+1.869(G_p-172.59)+106.35M+542.54M^2\},\\
\dot I &= (L-I)/24.43 + 11.0885u-9.7742 Z,\\
5.0842\dot Z&=u-Z,\qquad Z(0)=u(0).
\end{aligned}
\]

The fast effect is partly offset as the filtered input rises. \(Z\) has no established physiological identity. With \(u\equiv0\), \(Z\equiv0\) and both additions vanish. [Full equations and parameters](../output/prompt-input-revision-20261212/scores.json) are included in the evaluation.

The measured difference at minute 44 includes all changing signals. With the infusion run's auxiliary histories held fixed, switching the model input on adds 15.90 pmol/L at that time. The observed absolute insulin was 245.50 pmol/L and the forecast changed from 224.28 to 240.18. The main insulin peak still arrives at minute 88 versus 101 observed. The disposal difference at minute 48 overshoots the measured 0.110 with 0.153 mg/kg/min. The repair solves a narrower problem than predicting every feature of this trajectory.

| NMSE | Parent | Revised |
|---|---:|---:|
| All 16 training events | 0.013935 | 0.013842 |
| 11 training meals, including infusion | 0.020085 | 0.019949 |
| All four validation events | 0.012107 | 0.012107 |
| Three validation meals | 0.016054 | 0.016054 |

All validation forecasts matched the previous winner at every recorded time on every target. No validation event has administered insulin. These data support preservation of meal accuracy. They cannot establish the dose response, identify its coefficients uniquely or separate the physical effects of co-varying auxiliaries. The test split remained closed.

## Reproduce and resume

Run from the repository root with the public release available. The scorer also needs the earlier [reference results](../output/automatic-construction-20261212/scores.json). The training command is independent of these results. Each parent fit and each revision has its own sealed receipt. Repeat the commands to resume the same configuration. Use a fresh output root if the Python source tree or inputs change.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
root=output/prompt-input-revision-reproduction
.venv/bin/python -m scripts.run_input_revision --root "$root" --workers 6
.venv/bin/python -m scripts.score_input_revision --root "$root"
.venv/bin/python -m scripts.report_input_revision --root "$root"
~~~

We repeated training serially with an audit hook blocking experiment data outside the public prompt, training file and a fresh output directory, including prior results, configuration files and validation. The parallel and serial runs agreed byte for byte on the plan, 12 parent fits, 12 revision receipts and frozen decision. After separate scoring, their score files also matched.

### Does renaming change the decision?

In a separate [training-only run](../output/prompt-input-revision-20261212-relabelled/frozen.json), we made a diagnostic copy with all nine symbols renamed, reversed the order of event IDs, and replaced “meal”, “insulin” and “glucose” in the prose with “supply”, “regulator” and “cargo”. Numerical observations were unchanged. The [alias key](../output/prompt-input-revision-20261212-relabelled/aliases.json) stayed outside the input directory. We preserved the sentence structure and the word “supply” in the corresponding input name so the scheduled driver could still be matched.

All four parents independently selected `q1` as the missing input, `q4` as the affected target, and the run pair `train_R13` and `train_R01`. They found minute 44 again. The program selected the same combined edit with paired RMSE 0.55809. This checks dependence on literal names and ordering. The stronger test of transfer to different scientific language and dynamics remains open.
