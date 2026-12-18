# Preserving an intervention response across outputs

December 17, 2026 · [Curves, controls and equations](../output/compensation-rehearsal-20261217/verified/REPORT.html) · [Orion's diagnosis](PHASE_C_PAIRED_LEVELS.md) · [Previous rehearsal](PHASE_C_PROTECTED_REHEARSAL.md) · [Specification evidence](PHASE_C_SPECIFICATION_EVIDENCE.md)

**The automatic revision improved all three difference curves on T2-easy. The individual curves still have systematic errors.** This is a development study on locked fits. It leaves the earlier rehearsal intact. Official validation and test remained closed.

## Follow-up with stricter protection

[Orion’s independent diagnostic](PHASE_C_AUTOMATIC_REVISION_FEEDBACK.md) identified additional limits on every output's own response phases and on the absolute trajectories. I tested those limits **after locking the original comparison**. The new search refits the five changed coefficients of the same equations. The archived forecast decisions remain unchanged. Treat the stricter fit as a candidate for the next run.

The first revision below slightly increased disposal RMSE at reversal (0.01958 to 0.02005) and on the tail (0.01185 to 0.01201). It also slightly increased three individual event losses. The stricter refit removes those regressions to numerical tolerance. Earlier and stricter values use different definitions of the allowable rounding error at the primary peak. The search enforces both.

| Fitting events | Glucose difference RMSE during the automatically selected interval, minutes 30–44 | Glucose difference RMSE over the full response | Insulin difference at 44 | Disposal difference RMSE | Whole training NMSE |
|---|---:|---:|---:|---:|---:|
| 16 | 8.981 → 0.145 | 2.146 → 0.336 | +15.840 → +15.840 | 0.02507 → 0.01886 | 0.01211849 → 0.01211843 |
| 12 | 7.374 → 3.398 | 1.771 → 0.864 | +15.820 → +15.820 | 0.02265 → 0.01963 | 0.01225835 → 0.01225816 |

Both starts passed all 71 comparisons on the 16-event fit and all 59 on the 12-event fit. The counts include 3 level losses per event plus 23 comparisons of response phases, amplitudes and waveforms. These are constraints on the same data, not independent tests. The criterion permits 2 × 10⁻⁸ added squared error in training standard-deviation units. Individual time samples can still worsen. The intermediate arm protecting the phases alone reached its 500-evaluation limit at one start on the smaller subset. I withheld a result for that arm.

With all 16 events, the coefficients of u in glucose, u and z in insulin, log filter rate and z in disposal are 1.38676, 14.32051, −12.74346, −1.08954 and −0.31998. The glucose coefficient is about 24.65 in the 12-event fit. This sensitivity and the fact that the model still overstates the peak disposal response (0.181 versus 0.110) argue against treating the new edge as established physiology.

[Strict comparison and both terminal vectors](../output/compensation-rehearsal-20261217/phases/summary.json) · [Training replay and limits](../output/compensation-rehearsal-20261217/phases/t2-easy/full/all_levels-0-check.json)

## What the algorithm found in the locked run

Only two selected fits in the previous five-task rehearsal had multiple outputs. Both used the same administration schedule. On the 16-event fit, the algorithm found a contrast between train_015 and train_003. Both had a meal. Only the first received administered insulin. The differences in supplied EGP and tissue glucose prevent causal attribution to insulin alone.

At the measured insulin peak, minute 44, the earlier integrated fit predicted a spurious glucose increase. When the algorithm set the direct administration coefficient in the glucose equation to zero, the predicted glucose difference moved from +8.750 to −0.582 mg/kg, closer to the observed −0.134. But the insulin difference fell from +15.840 to +7.206 pmol/L against +15.992 observed. Part of the apparently correct insulin response depended on an inaccurate glucose response.

| Full training set | Observed difference at 44 | Earlier | Joint refit without extra coefficient or stricter checks | Selected | Earlier → selected difference RMSE |
|---|---:|---:|---:|---:|---:|
| Plasma glucose mass (mg/kg) | −0.134 | +8.750 | +0.320 | −0.552 | 2.14563 → 0.33701 |
| Plasma insulin (pmol/L) | +15.992 | +15.840 | +15.840 | +15.840 | 0.44551 → 0.44208 |
| Disposal (mg/kg/min) | +0.0984 | +0.1002 | +0.1992 | +0.1002 | 0.02507 → 0.01863 |

The less constrained joint fit passed earlier numerical checks while approximately doubling the predicted disposal difference at minute 44. This motivated an extra safeguard during development. The final replay applies it to every measured output. This is an exploratory result on a known example.

## Which equations changed?

Write u for administered insulin and z for its existing delayed signal. F, G and H below stand for the remaining, unchanged equation terms. They include the original dependence of insulin on glucose and disposal on glucose and insulin memory.

| Term | Earlier integrated fit | Selected revision |
|---|---|---|
| Glucose | dGp/dt = F + 69.34652 u | dGp/dt = F + 0.22465 u |
| Insulin | dI/dt = G + 12.70461 u − 13.20937 z | dI/dt = G + 13.82606 u − 12.22381 z |
| Filter | dz/dt = (u − z)/2.92671 | dz/dt = (u − z)/3.10639 |
| Disposal | U = H | U = H − 0.31534 z |

The filter starts at zero in both models. It stays zero on unexposed events. The new edge connects this same state to disposal. The fitted equations gain one coefficient (31 to 32), no new state. The negative sign was estimated. Its interpretation is uncertain. A predictive correction could itself be compensating for an inaccurate disposal law. The remaining direct glucose coefficient is tiny. Its necessity has not been established.

## Which decisions were automatic?

The registered parent fits and the numerical policy are supplied. The search code contains no dataset, signal, target, intervention time, event identifier, sign or nominated equation specific to this case. It uses the inherited public contract. It calls no LLM. The following operators and limits were designed in light of the development examples.

1. For each selected multi-output fit, replay the fitted equations using its own training subset. For each mandatory informative response already passing the shape checks, measure every output on the exposed and matched control trajectories. Record the RMSE of their difference, absolute level errors, the fraction of squared error in the mean residual and repeated signed level errors.
2. Search measured ancestors of the successful output for a second, independently adjustable connection from the same input. Require one exposure and zero initial input throughout the fitting set. Halve and then zero each eligible gain independently. Nominate the largest reduction in one output's squared difference error accompanied by an increase on the primary output, both in units of training variance beyond numerical tolerance. This is a within-model diagnostic.
3. Minimize the mean across outputs of the squared difference error divided by each output's training variance. Use the entire observed response window. Refit only the primary direct and optional filtered response as a control. Then also vary the identified upstream gain between zero and its original value. Try a stricter version on the same graph. Each alternative has two starts and at most 500 solver evaluations per start.
4. If both joint terminals lose accuracy on the same uniquely identifiable terminal algebraic output downstream of that ancestor, try one extra coefficient connecting the existing zero-initialized filter to that output. Skip ambiguous, unsupported or forbidden edits. Recheck the graph, including active paths. The method cannot invent a new mechanistic family.
5. A promoted fit must preserve every output's difference MSE and absolute difference error at the primary observed peak within numerical tolerance. Retain inherited event and output budgets, successful phases, signed effects, domain checks on a denser grid, response checks, and the pre-repair limits. Unexposed fitted curves must match exactly. Verify two distinct converged starts within the inherited agreement band. Both must beat the earlier paired loss and a settled primary-only control. Charge the extra coefficient a factor of 1.05 in that comparison against the best eligible simpler solution. This is an engineering preference for simplicity.
6. Repeat ordinary training admission and replay using only permitted initial observations and supplied signals. Preserve any existing warning. Keep the previous fit on failure. Lock all choices before independent pathway review and scoring the omitted training events.

| Full-data alternative | Difference RMSE Gp | I | U | Solver evaluations | Decision |
|---|---:|---:|---:|---:|---|
| Primary response only | 2.14563 | 0.44631 | 0.02498 | 60 | Comparison |
| Joint with earlier limits | 0.37564 | 0.44248 | 0.02588 | 341 | Lost disposal accuracy |
| Joint with added protections | 2.14267 | 0.44530 | 0.02507 | 95 | Eligible, little improvement |
| Reuse delayed signal with added protections | 0.33701 | 0.44208 | 0.01863 | 130 | Selected with warning |

## Where the result stops

* All 15 unexposed training curves are unchanged. The paired objective fell by 92.4%, driven mostly by glucose. Training NMSE over individual trajectories rose from 0.01211849 to 0.01211976. For the exposed/control pair, insulin level RMSE went from 12.761 to 12.764 pmol/L. The two level errors largely cancel. There are still 34 recurring feature warnings. The largest disposal difference remains too high at 0.180 versus the observed 0.110 mg/kg/min.
* The 12-event fit excluding group 1 independently selected the same type of edit, with glucose difference RMSE falling from 1.771 to 0.329 and disposal from 0.02265 to 0.01741. Insulin stayed at +15.820. The 11 unexposed trajectories were identical. This is a sensitivity check using the same exposure, not another experimental intervention.
* All 17 selected fits passed the independent pathway review. Fifteen were single-output and unchanged. Eight previous abstentions stayed in place. The omitted-event results for both procedures were identical. T2-easy forecast 4 of 16 (issued-only NMSE 0.007011), T2-hard 0 of 16, CSTR-easy 16 of 16 (6.42e−8), CSTR-hard 16 of 16 (0.03408), coupled basins 6 of 6 (0.00001252). Only the last three passed the complete-panel rule. There was no second administration event to test transfer.
* Next, diagnose the shared level residuals across unexposed events while retaining these difference protections. Report the simpler and expanded equations together until independent input variation can separate them.

## Why only two starting models?

The [earlier search](PHASE_C_COMMON_CONSTRUCTION.md) tried 24 parents per task with a different fitter. Its [Candidate 16](PHASE_C_INPUT_DISCOVERY_EXAMPLE.md) omitted the administration input until repaired. That repaired model gave +15.859. In the integrated rehearsal, two parents limited the cost of testing the entire workflow on five tasks, each with a full fit and four additional splits. The number two has no statistical justification. The upstream joint stage alone assessed 42 parents and 48 trials with 149,177 optimizer evaluations, including retries, before the later response recovery.

The [training-only breadth audit](../output/compensation-rehearsal-20261217/breadth/summary.json) regenerated the full-data T2-easy rosters. No extra optimizer calls were made.

| Requested | Distinct equation records | Distinct graph records | Historical parent records reproduced exactly | Initially missing an input or path |
|---:|---:|---:|---:|---:|
| 2 | 2 | 2 | 1 | 0 |
| 6 | 6 | 5 | 5 | 0 |
| 12 | 12 | 11 | 11 | 5 |
| 24 | 24 | 18 | 23 | 13 |

Graph counts compare serialized records, without collapsing all algebraically equivalent models. The second slot in the two-parent search was a tentative edit of the first. That edit moves to the last slot at larger budgets. The wider roster recovers Candidate 16 at position 16. All four earlier qualifying representatives came from parents initially missing the input. Keep incomplete parents available for repair while enforcing the requirements on every final model. A wider roster alone does not reproduce the old fitted result.

A useful next comparison is to build one pool of 24 per fitting subset, protect both earlier proposals, and form nested groups of 2, 6, 12 and 24, preserving diversity across graphs. Compare at equal total solver cost, separate time spent generating and fitting, and record coverage plus forecast error. Avoid deeply refitting each branch before screening alternatives.

## Reproduction

The scripts consume the previous protected rehearsal and its joint parent receipts. Keep both source trees unchanged. Use a fresh output directory for any change in the code or policy. Repeating the commands with identical inputs resumes from the per-start checkpoints. The final numerical replay pinned the library to the tracked src/autoformalism tree and the separate review configurations at d36dcdb7, excluding concurrent unrelated work. Use the script revision containing this note. In a shared checkout with other local sources, use a separate copy of the tracked library and configs for this replay, as below. The public training packets and fit receipts are read from the project directory. The independently reviewed specifications are used only in scoring.

```bash
library=output/compensation-rehearsal-20261217/verified-source
mkdir -p "$library"
git archive d36dcdb7 src/autoformalism configs | tar -x -C "$library"
export PYTHONPATH="$PWD/$library/src:."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
p=output/protected-rehearsal-20261217
r=output/compensation-rehearsal-20261217/verified
python -m scripts.run_compensation_rehearsal --source "$p/rehearsal" --joint "$p/joint" --root "$r" --workers 2 --score
python -m scripts.audit_parent_breadth --source "$p/joint/t2-easy/full" --archive output/common-construction-20261212-final/proposals/t2-easy.json --root output/compensation-rehearsal-20261217/breadth
```

[Training choices](../output/compensation-rehearsal-20261217/verified/locked.json) · [Full model and checks](../output/compensation-rehearsal-20261217/verified/t2-easy/full/choice.json) · [Omitted-event assessment](../output/compensation-rehearsal-20261217/verified/assessment.json)


For the additional phase and level audit, use the library with Orion’s feedback module at c37045cc. The audit takes the locked choices as input and never reads the assessment.

```bash
phase_library=output/compensation-rehearsal-20261217/phase-source
phases=output/compensation-rehearsal-20261217/phases
mkdir -p "$phase_library"
git archive c37045cc src/autoformalism configs | tar -x -C "$phase_library"
export PYTHONPATH="$PWD/$phase_library/src:."
python -m scripts.audit_compensation_phases --root "$phases" --panel "$r" --source "$p/rehearsal" --joint "$p/joint"
python -m scripts.report_compensation --root "$r" --phases "$phases"
```
