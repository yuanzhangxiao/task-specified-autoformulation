# Phase C freeze status, 23 December 2026

**Milestone 5.** The [official test evaluation](PHASE_C_FORMAL_TEST.md)
scored all 168 forecasts from the frozen primary without fallback.
Mean NMSE was 0.0737301 across the 28 variants and 0.0645286 across
16 numerical panels. Two rapid inputs on the hard alien device,
each presented twice, contributed 71.7% of the primary error. We
[registered the six basin schedules](PHASE_C_FORMAL_TEST_PLAN.md)
after validation and before test generation. All 28 scientific judgments
remain unresolved. See the [scope of the guarantee](PHASE_C_GUARANTEE_SCOPE.md)
and the [reproduction guide](PHASE_C_FORMAL_TEST_REPLAY.md).
The official test is now part of the research record. New choices informed
by these results need fresh evaluation data.

**Milestone 4.** In the [blind specification study](PHASE_C_ORDERED_RESULTS.md),
we challenged 75/96 wrong prohibitions and 0/48 valid ones. In 16 of
144 cases only one class survived, with one error. The
[statistical guarantee](PHASE_C_ORDERED_THEORY.md) is conditional on the
design and observation assumptions for a single input and output.
The study used synthetic controls and a training-design audit. It left
the forecaster and the official test split untouched.

**Milestone 3.** The [controlled comparisons](PHASE_C_FORMAL_ABLATIONS.md)
covered all 28 variants. Equation expansion achieved mean validation
NMSE 0.009903 versus 0.011009 from spending a similar budget on
coefficient fitting alone. The primary method remains frozen.

**Milestone 2.** [Official validation](PHASE_C_FORMAL_VALIDATION.md)
covered all 28 variants and 108 events without fallback. Mean NMSE was
0.00989615 across variants and 0.00866815 across the 16 numerical panels.
The [validation receipts](../configs/phase_c_validation_receipts_v1.json)
identify the exact run. Test data remained closed at that milestone.

**Milestone 1.** The [frozen method and evaluation protocol](PHASE_C_FORMAL_FREEZE.md)
pin the formal interpretations, implementation, fitting budgets, chosen
models, fallback order and scoring rules. The stand-alone prediction process
reproduced all 408 training forecasts before validation.

## Basis for the freeze on 22 December

**The [formal training rehearsal](PHASE_C_FORMAL_TASK_RESULTS.md)
produced 28 fitted models and reproduced all 408 training events.**
Use the [formal definitions](PHASE_C_FORMAL_TASKS.md), [stable
notation](PHASE_C_FORMAL_COORDINATES.md) and [combined
policy](../scripts/protected_rehearsal/connected.py) as the primary method
for the paper. Keep the [extra feature pass](PHASE_C_FEATURE_REVISION_RESULTS.md)
as an ablation. Validation and test data stayed closed.

The new procedure assumes a scientist supplies the formal interpretation.
It uses no language model in this condition. It accepts a bounded set of
mechanism predicates with associated mathematical solvers. The training
run leaves scientific validity and observation uncertainty unresolved.
Report the missed response in named T2 easy even though an earlier
procedure reproduced it. The [19 December research release](PHASE_C_GRAPH_RELEASE.md)
and [earlier training comparison](PHASE_C_PROTECTED_REHEARSAL_RESULTS.md)
remain separate records.

## What we can defend

| Question | Evidence | Limit |
|---|---|---|
| How well did the frozen forecasts transfer? | [All 168 test events](PHASE_C_FORMAL_TEST.md) were scored, with a median event NMSE of 0.004298. The stronger T2 infusion passed the supplementary response check in all four hard and one of four easy presentations. | The mean is substantially worse than on validation. The T2 comparison uses a training reference. Multiple presentations share numerical data. |
| Can we get from a formal task to a model and a numerical forecast? | The formal run reproduced 408 training events. Mean NMSE fell from 0.009981 to 0.008911 after revision. | The 28 presentations represent 16 numerical sets by channel role. Of the 408 events, 137 improved materially and four worsened. This is in-sample performance. |
| Can the algorithm revise a graph without being told which benchmark it is? | It chose a target, time and trial edits from graph roles, sensitivities and training errors. The formal run repaired three of 16 nominated responses. Two used a filtered path on the same numerical panel. One used refitting. | All 22 additional adequate comparisons involved concurrent changes in auxiliary histories. Matching the response leaves its attribution open. The mathematical families reflect earlier suite experience. |
| Does graph search have a guarantee? | The [finite search](PHASE_C_GRAPH_SEARCH.md) can certify the lowest-cost feasible edits, or report a remaining cost gap under interruption. | This needs a fixed finite library, sound exclusions and an explicit acceptance predicate. A local fitting failure cannot certify that a family is intrinsically inadequate. |
| Does an LLM improve the mathematical vocabulary? | Some 20B proposals helped in the [scalar comparison](PHASE_C_EQUAL_EXPANSION_RESULTS.md). On all 28 [coupled models](PHASE_C_COUPLED_REVISION_RESULTS.md), deterministic and mixed expansion attained 0.008825 and 0.008826 versus 0.009912 for refitting. | This comparison used the same incoming graphs and bounded operators. The fresh rehearsal used deterministic expansion. The mixed arm did not receive another prompt after seeing the expanded fit. |
| Do the extra constraints help? | In the [earlier policy comparison](PHASE_C_PROTECTED_REHEARSAL_RESULTS.md#using-both-changes-together), protecting trajectory features prevented the loss of 27 earlier successes under matched caps. In the formal run, revision gained nine features and lost none. | The formal run added 23 terms across 28 models with at most three in any model. Only four of eight rare interventions passed on every output. |
| How far should a missed feature take the search? | A [single extra pass](PHASE_C_FEATURE_REVISION_RESULTS.md) gained 13 of 422 missed features on all training data. Trying isolated misses cost 145 more fits and found the same winners. Another 54 attempts after success added no gains. | All eight changes came from the glucose–insulin tasks. On omitted training events the pass gained three features and lost one, with all variant means within the practical margin. It could revise 96 of the 112 reduced-data models. |
| Does spelling affect the search? | Changing names altered predictions for four variants in the preliminary formal experiment. With the [replacement rule](PHASE_C_FORMAL_COORDINATES.md), independent refitting after renaming reproduced all 28 numerical decisions and 408 forecasts exactly. | The test keeps scientific information and declaration order fixed. Public variants with the same trajectories may supply different role or sign information. Test natural-language interpretation separately. |
| Can we challenge a scientific claim? | The [controlled transfer study](PHASE_C_ORION_SPECIFICATION_TRANSFER.md) challenged 6 of 14 false prohibitions and 0 of 10 true ones. The [blind study](PHASE_C_ORDERED_RESULTS.md) challenged 75/96 and 0/48, respectively. | The designs differ. Neither establishes that we can identify a particular internal route from an observed response. |

The [assessment theory](PHASE_C_GRAPH_CONDITIONAL.md) separates a conditional
probability among explicit fitted models from a statistical test of a
constraint shared by every graph missing a pathway. The latter controls
false exclusions under specified assumptions. The former depends on the
model list, priors and likelihood. Both require care about data reused in
selection. The 28 training packets provided no usable observation-error
contract for the probabilistic judgment. All 28 judgments remained
unresolved. That outcome does not suppress a forecast. In particular,
a small numerical residual is not an estimate of the measurement noise.

## A bounded route to the paper version

1. **Task information fixed.** The [catalog](../configs/phase_c_formal_tasks_v1.json)
   records the supplied interpretations of all 18 public documents. It defines
   initial observations, histories and available external signals. Original
   prompts and benchmark data are unchanged. This catalog can serve as a
   control for experiments with altered specifications and natural translations.
2. **One revision rule applied.** The [combined rule](PHASE_C_JOINT_RESPONSE_PLAN.md)
   was run from scratch across the full training suite without the optional
   feature pass. The [replay procedure](PHASE_C_FORMAL_REPLAY.md) includes
   an independent control and a new example outside the catalog.
3. **Method sealed.** The [registration](../configs/phase_c_formal_evaluation_v1.json)
   records the primary method and planned controls. The [evaluation protocol](PHASE_C_FORMAL_FREEZE.md)
   specifies information access, failure handling and the conditions for
   a scientific assessment. The primary method uses no language model or
   response cache. Keep the [broader experiments](PHASE_C_PAPER_ABLATIONS.md)
   separate. Use the agreed protocol for each separately authorized evaluation.

A perfect shape match on every training event is unnecessary for a
method freeze. The stopping point is one reproducible rule, complete
accounting and a clear statement of where it applies. Report repeated
feature errors alongside every event's forecast. Use omitted training
events where an internal decision needs them or for robustness analysis.
They do not determine whether to score a requested forecast.

A useful later experiment is to give GPT-OSS-20B the remaining discrepancy
**after** the broad fit and compare its proposals with a matched continuation
of the deterministic search. The current wider comparison deliberately
reused the original requests. It does not answer how well a second,
adaptive request could work.
