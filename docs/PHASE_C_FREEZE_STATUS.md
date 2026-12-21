# Phase C freeze status, 21 December 2026

**The full training rehearsal works. The expanded pipeline is still in
development.** We have a reproducible [narrower research
freeze](PHASE_C_GRAPH_RELEASE.md) from 19 December. The newer
[all-training pipeline](PHASE_C_FULL_TRAINING_REHEARSAL.md) includes
additional graph choices, fitting recovery and revisions. The
[equal-budget equation study](PHASE_C_EQUAL_EXPANSION_RESULTS.md)
isolates one search decision. It is a development experiment outside that
pipeline.

## What we can defend

| Question | Evidence | Limit |
|---|---|---|
| Can we get from a public packet to a model and a numerical forecast? | The full rehearsal produced 28 recommendations. All 408 training events had finite primary rollouts. Mean event NMSE was 0.010990. | These are training errors on 26 distinct training packets. Thirteen variants retained repeated feature errors affecting 114 events. |
| Can the algorithm revise a graph without being told which benchmark it is? | The diagnostic chooses a location from graph roles, contrasts and training errors. On canonical named T2-hard, the protected change brought a predicted insulin contrast from +17.359 to +15.999 against +15.992 observed. | The broader families and some earlier readers were designed through experience on the suite. Some edits only apply to certain mathematical structures. |
| Does graph search have a guarantee? | The [finite search](PHASE_C_GRAPH_SEARCH.md) can certify the lowest-cost feasible edits, or report a remaining cost gap under interruption. | This needs a fixed finite library, sound exclusions and an explicit acceptance predicate. A local fitting failure cannot certify that a family is intrinsically inadequate. |
| Does an LLM improve the mathematical vocabulary? | Both deterministic and mixed sources improved the mean over the unexpanded reference on the new scalar equations. Some 20B compositions helped individual equations. | Both were limited to the same safe operators. The wider method still favored deterministic proposals on average. The complete coupled and hidden-state search has no comparable result yet. |
| How far does the new equation diagnostic reach? | [Sensitivity calculations](PHASE_C_EQUATION_CHOICE.md) can follow changes through all 28 fitted graphs. The earlier matched scalar refitting comparison covered 11 variants. | Propagating a derivative through a model is different from regenerating a legal family, refitting it and retaining every domain, mechanism and intervention constraint. |
| Does the language interpretation transfer? | With supplied roles, renaming preserved reachability and graph evidence on all 28 variants. Rereading the public instructions preserved the same reading on 16. | The main comparison should fix the intended formal contract before fitting. Evaluate language interpretation separately. |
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
2. **Run one integration comparison using training data only.** Start from
   the same generated parents. Compare a numerical refit, a broad
   deterministic extension and a mixed extension. Allow joint fitting
   of terms from both sources. Fix budgets including inference and
   solver calls. Use only mathematical preconditions to determine which
   operations are legal. Preserve existing successful responses and recheck
   the actual exported equations for obligations and domains after fitting.
   Keep each incumbent when the operation is inapplicable or fails. Include
   all unchanged, failed and unsupported cases in the denominator. Run the
   same procedure on all 28 variants, with a renaming control. The scalar
   exact solver applies only to fixed-decay, input-driven additive terms.
   Coupled or latent models require full protected rollouts.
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
