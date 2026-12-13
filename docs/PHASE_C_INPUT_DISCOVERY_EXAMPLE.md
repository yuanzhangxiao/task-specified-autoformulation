# Finding a missing insulin response under an imprecise specification

December 12, 2026 · [Shared construction experiment](PHASE_C_COMMON_CONSTRUCTION.md) · [Equations and trajectory plots](../output/common-construction-20261212-final/REPORT.html)

## Evidence for the paper

The [T2-easy public prompt](../artifacts/phase-c-development-final-v2/public/phase_c_dalla_man_t2_canonical_named_easy_rates_v1/proposer_prompt.txt) requires a meal-to-glucose pathway and delayed regulation of glucose disposal by plasma insulin \(I\). It lists administered insulin \(u_I\) as an external forcing. It leaves open which equation receives that forcing. We interpreted the prompt as requiring each external input to affect at least one target.

Two **different** candidate models illustrate what training observations added.

- [Candidate 05](../output/common-construction-20261212-final/fits/t2-easy-05.json) used \(u_I\) in the glucose equation. Plasma insulin depended on glucose, giving the model an active indirect route. At the largest observed difference in plasma insulin it predicted **+0.111** against **+15.992 pmol/L**. The response check rejected it.
- [Candidate 16](../output/common-construction-20261212-final/fits/t2-easy-16.json) omitted \(u_I\) altogether. The algorithm identified the unused forcing and compared training events with common initial observations, the same meal schedule and different infusion schedules. It found one pair, train_015 minus train_003. Plasma insulin had the largest unexplained difference relative to its training standard deviation. The algorithm chose its equation for revision.

The algorithm retained the parent coefficients and fitted three alternatives to the difference between the trajectories. The winning revision added an immediate response and a filtered response.

\[
\dot I = F_{\mathrm{parent}} + 11.0885\,u_I - 9.7742\,Z,\qquad
5.0842\,\dot Z = u_I-Z,\qquad Z(0)=0 .
\]

| Candidate 16 | Predicted difference at minute 44 (pmol/L) | RMSE of the difference from minute 30 onward (pmol/L) |
|---|---:|---:|
| Parent | −0.043 | 3.392 |
| Immediate only | +7.797 | 2.677 |
| Filtered only | +6.809 | 2.798 |
| Both | +15.859 | 0.558 |

Minute 44 maximized the **observed difference** between the insulin curves. The [response checks](../src/autoformalism/research/input_contrast_revision.py) required a paired RMSE at most 50% of the observed RMS difference and an absolute error at minute 44 at most 20% of the observed difference there. Only the combined edit met both thresholds with the parent coefficients fixed. In all 15 training events without infusion, \(Z\) and the added terms remained zero, preserving the parent forecasts exactly.

The [expanded experiment](PHASE_C_INPUT_ROUTES.md) repeated the search from scratch on perturbed T2-easy. Its [selected model](../output/input-routes-20261212-final/fits/phase_c_dalla_man_t2_perturbed_named_easy_rates_v1-18.json) also added an immediate and a filtered response to the insulin equation. At minute 44, the predicted difference changed from −0.001 to +15.406 pmol/L against +15.191 observed. Paired RMSE fell from 3.445 to 0.453 pmol/L. Again all 15 training events without infusion retained their forecasts.

**Defensible conclusion.** Training observations identified a useful predictive dependency that the task left unspecified. The pair was used to choose and calibrate the revision. Tissue glucose and endogenous glucose production also differed between these events. Both variants used the same single active infusion schedule and had no infusion in validation. They provide a repeat under changed dynamics. These observations cannot distinguish all plausible mechanisms or establish accuracy on a new infusion schedule.

## Proposal for future benchmark versions

For each benchmark, preregister a matched pair of public specifications before running the search. Keep the channels, data, initialization policy, budgets and scoring fixed. The explicit version names one scientifically meaningful relation. The imprecise version withholds that relation while retaining the task objective, relevant observations and inputs. Check descriptions, units and channel names for clues, and record what remains inferable. For T2 the explicit variant could specify that administered insulin must influence plasma insulin, leaving the dynamics open.

1. Check that the training design can distinguish alternatives. Include repeated independent interventions and reserve distinct schedules for evaluation where possible. Document cases with insufficient variation separately.
2. Freeze the intended relation, acceptable equivalent pathways, comparison schedules and tolerances in an independent evaluation protocol. Keep the withheld relation and its checks out of construction, revision and model selection.
3. Report compliance with the visible prompt, recovery of the withheld relation, prediction of new intervention responses and whole-trajectory error separately. Count abstentions. Compare the same method with and without training-based revision under equal budgets.

This proposal leaves existing prompts and data unchanged. The T2 observation motivated the design and should be labeled exploratory in any prospective study.
