# Phase C freeze status, 22 December 2026

**The expanded pipeline completed a training-only rehearsal on all 28
presentations.** The [protected rehearsal](PHASE_C_PROTECTED_REHEARSAL_RESULTS.md)
ran the [constructor](PHASE_C_FULL_TRAINING_REHEARSAL.md) from scratch,
then refitted, expanded and simplified equations and attempted response
repairs. The [standalone combined policy](../scripts/protected_rehearsal/connected.py)
then reproduced the follow-up from fresh public packets, with exact
agreement on all 28 choices and all 408 training forecasts. I recommend
this policy for the paper, with the simpler primary procedure as an
ablation. The [additional feature study](PHASE_C_FEATURE_REVISION_RESULTS.md)
supports an optional single pass for explaining specific discrepancies.
The main remaining decision is which information to supply
under the formal task definitions. The [narrower research freeze](PHASE_C_GRAPH_RELEASE.md)
from 19 December remains reproducible. Official validation and test data
stayed closed.

## What we can defend

| Question | Evidence | Limit |
|---|---|---|
| Can we get from a public packet to a model and a numerical forecast? | All 28 models replayed independently on all 408 training events. Mean NMSE across variants fell from 0.010014 to 0.009074 under the primary rule and 0.008916 under the combined rule. | The 28 presentations represent 16 numerical sets by channel role. Under the combined rule, 120 events materially improved and five worsened. This is in-sample performance. |
| Can the algorithm revise a graph without being told which benchmark it is? | It chose a target, time and trial edits from graph roles, sensitivities and training errors. The combined rule repaired three of 17 nominated responses. Two passed through refitting and one through a filtered path. | All 22 additional adequate comparisons involved concurrent changes in auxiliary histories. Matching the response leaves its attribution open. The family and reader reflect earlier suite experience. |
| Does graph search have a guarantee? | The [finite search](PHASE_C_GRAPH_SEARCH.md) can certify the lowest-cost feasible edits, or report a remaining cost gap under interruption. | This needs a fixed finite library, sound exclusions and an explicit acceptance predicate. A local fitting failure cannot certify that a family is intrinsically inadequate. |
| Does an LLM improve the mathematical vocabulary? | Some 20B proposals helped in the [scalar comparison](PHASE_C_EQUAL_EXPANSION_RESULTS.md). On all 28 [coupled models](PHASE_C_COUPLED_REVISION_RESULTS.md), deterministic and mixed expansion attained 0.008825 and 0.008826 versus 0.009912 for refitting. | This comparison used the same incoming graphs and bounded operators. The fresh rehearsal used deterministic expansion. The mixed arm did not receive another prompt after seeing the expanded fit. |
| Do the extra constraints help? | Protecting trajectory features prevented the loss of 27 earlier successes under matched caps. The [combined policy](PHASE_C_PROTECTED_REHEARSAL_RESULTS.md#using-both-changes-together) kept three more reversals, repaired a third response and reached mean NMSE 0.008916. | Across the suite it used 20 extra terms versus 14 for the primary. All 28 means stayed within the practical margin of the primary. Only four of eight rare interventions passed on every output under either rule. |
| How far should a missed feature take the search? | A [single extra pass](PHASE_C_FEATURE_REVISION_RESULTS.md) gained 13 of 422 missed features on all training data. Trying isolated misses cost 145 more fits and found the same winners. Another 54 attempts after success added no gains. | All eight changes came from the glucose–insulin tasks. On omitted training events the pass gained three features and lost one, with all variant means within the practical margin. It could revise 96 of the 112 reduced-data models. |
| Does the language interpretation transfer? | After compilation, renaming preserved all 28 decisions. Five of 12 pairs with identical numerical histories by role differed materially in final error when read from scratch. | Some prompt pairs supply different sign information. These gaps predate the new revision step. Test interpretation separately from construction under fixed semantics. |
| Can we challenge a scientific claim? | A [controlled transfer study](PHASE_C_ORION_SPECIFICATION_TRANSFER.md) challenged 6 of 14 false prohibitions and 0 of 10 true ones. | This small transfer set measures detection and false challenges. A retained compatible model leaves the hypothesis open. |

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

1. **Lock the task and information contract.** Supply the reviewed formal
   reading of each public task for the main comparison. Specify what initial
   observations, histories and external signals are available when forecasting.
   Record unresolved clauses. Keep the original public text and benchmark data
   unchanged. Use the intended reading as a control in a separate specification
   experiment with known modifications and, separately, natural translations.
2. **Apply one revision rule throughout.** The
   [combined rule](PHASE_C_JOINT_RESPONSE_PLAN.md) preserved more measured
   features and added one successful repair relative to the primary rule.
   The [independent reproduction](PHASE_C_PROTECTED_REHEARSAL_RESULTS.md#independent-reproduction)
   skipped all competing response fits. Keep the optional feature pass
   separate in the paper. Report recurring misses and unique intervention
   failures even if no small edit addresses them. If the formal contract changes,
   repeat the training run under it. Use no validation outcomes to
   choose between the rules.
3. **Seal before official evaluation.** Choose one method with a documented
   resource cap, stopping and tie rules, fallback order, metrics and
   [ablations](PHASE_C_PAPER_ABLATIONS.md). Freeze the code, effective
   prompts, fitter and response cache. Verify independent replay on training
   data. Specify the observation and uncertainty assumptions for the separate
   assessment study. Preserve an explicit unresolved judgment if the
   assumptions or evidence are missing. Open validation and test only
   under their agreed protocol.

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
