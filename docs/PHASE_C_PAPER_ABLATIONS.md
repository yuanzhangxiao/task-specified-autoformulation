# Phase C experiments to retain for the paper

19 December 2026 · Development ledger · [Common forecast protocol](PHASE_C_ALL_FORECASTS_PROTOCOL.md)

The main comparison asks which changes improve a new trajectory given the
same public information. A second question asks when the system has enough
evidence to judge a scientific requirement. They need different denominators.
The experiments below leave the official evaluation data closed.

## Common design

* Keep a fixed roster of requested events, even after a scientific abstention,
  a sign violation or a large prediction error. Lock the training decisions,
  all alternatives, and the request list before scoring. Compute full rollouts
  from measured starts and supplied quantities. Report explicitly when the
  experiment supplies future auxiliary histories.
* Report mean, median, upper tail and worst event NMSE, per-target RMSE in
  original units, rates of numerical failure, domain violations and use of a
  substitute. Report equal-event and equal-task averages. Use identical
  denominators, including the same substitute policy in every arm. Show the
  graph-only counts and paired losses as well. A zero training variance leaves
  that normalized score undefined.
* Include response timing, signed magnitude, waveform error and changes to
  protected outputs. For pairwise response errors both events must be predicted
  by one fit. Mark comparisons with changing auxiliaries. Count unmeasurable
  signals and unavailable pairs separately.
* Show the numerical cost of construction, ranking, fitting, validation of
  each edit, model loading and rollout separately. Keep failed starts and
  incomplete searches in those accounts.
* For a search-quality comparison, give each method the same generated menu
  where appropriate and the same optimization budget. Let an arm that skips
  expensive candidates use the spare budget on its next admissible candidates.
  For a speed comparison require the same objective and answer, and count
  verification time. These are two different claims.
* Pair by underlying problem, public data, intervention and seed. Group related
  variants and repeated episodes together. Do not treat renamed tasks, time
  samples or overlapping training complements as independent replicates.
  Report paired differences per system even when the available number of
  independent systems is too small for a meaningful uncertainty interval.

## Which claims need which controls?

| Claim to check | Hold fixed and change one component | Evidence to retain |
| --- | --- | --- |
| Scientific constraints reduce unproductive search | Same states, operators and work limit. Compare public clauses alone, then early trajectory contradictions, then automatic repair. Verify all survivors against one independent checker. | Graphs considered, complete graphs rejected and why, eligible graphs, time to first fit, missed admissible graphs on exhaustible problems and final loss. [Graph construction](PHASE_C_GRAPH_SEARCH.md) |
| A bound saves computation safely | Compare exhaustive enumeration with packing, and fixed-family fits with and without the span or verified inequality bound. Use identical operator columns and upstream predictions. | Agreement of feasible sets, best costs and ties, open cost gap on interruption, actual fits avoided, wall time including certificate cost. Keep the fixed-family scope explicit. [Computation](PHASE_C_GRAPH_COMPUTE_PROTOCOL.md) and [projection](PHASE_C_GRAPH_SPAN_PROTOCOL.md) |
| A wider search finds a better parent | Within the same 24 nominations compare a small shortlist with a larger one under the same total evaluation budget. Separately report expanding the budget after failure. | Why the eventual winner was initially lost, eligibility, loss and cost. The earlier [width experiment](PHASE_C_RESPONSE_WIDTH.md) spent extra budget. |
| Continuous rates or new terms matter | Compare fixed filters, continuous fitting of the same equations and subsequent expansion by residual-guided terms. Give the unchanged family extra starting points as a compute control. | New terms, latent states and parameter counts, accuracy on full events, substitution rate and loss of earlier successes. The [prefix comparison](PHASE_C_GRAPH_MATCHED_PROTOCOL.md) alone cannot separate extra search effort from better edits. |
| Intervention evidence improves the selected edit | Begin from the same fitted graph. Compare coefficient-only refits, level-residual ranking and intervention-residual ranking under equal local slots, starts and evaluations. | Repair of the selected failure on fitting events, transfer to new interventions, failures on other responses and added parameters. Include parents for which no edit was triggered. [Response study](PHASE_C_CROSS_RESPONSE_RESULTS.md) |
| Protecting other outputs is useful | Fix the parent and witness. Compare joint changes with restricted updates outside the other outputs' ancestors, including their initializers. Match the number of local slots in both arms. | Corrected response, maximum samplewise change in other outputs, missed feasible edits when graphs share parameters, timing and level errors of both events. Count extra private refits in the current study. [Exact protection](PHASE_C_EXACT_RESPONSE_PROTOCOL.md) |
| Numerical recovery helps even when the specification is unresolved | With the same prior decisions, enable the separately fitted response reference, original graphs, protected revisions, saved fits, replayed checkpoints and additional fits in sequence. | Complete event roster, change in error on affected events, extra optimization and preservation of every scientific report. Implemented in [ablate.py](../scripts/forecast_all/ablate.py). |
| Curve disagreement helps direct inspection | Rank graph and reference disagreement on inputs and fitting scales alone. Compare the top tenth to a uniform sample from the same requests, pooled and within each variant. | Comparable requests, share of total graph NMSE, share of large errors and disagreement bounds. Never treat a small gap as evidence of correct mechanisms. [Inspection](../scripts/forecast_all/inspection.py) |
| The method can challenge an incorrect requirement and abstain when appropriate | Hold data fixed. Vary one public clause or the independent variation of inputs on systems with known truth. Compare design checks, joint versus marginal claims, and with versus without probability for unrepresented families. | Wrong exclusions, sensitivity, fraction unresolved, width of probability intervals, calibration when a point probability is supported, and prediction error in each group. [Calibration](PHASE_C_GRAPH_CALIBRATION.md) and [paired synthetic control](../scripts/forecast_all/clause_control.py). |
| Whole trajectories and responses measure different abilities | Find exceptional drivers from request fields alone. Omit the changed event and all matched controls together. Compare to an in-sample fit to the full training set, then test on independent interventions when available. | Error on both levels, signed peak differences, the entire difference waveform and the effect of resetting just the input in the same model. Show cases with changing auxiliaries separately. [Paired protocol](PHASE_C_HELD_INPUT_PROTOCOL.md) |
| Input roles and wording affect construction | Keep full numerical arrays fixed under a single role-preserving renaming across all events. Compare outcomes under different presentations. For a wording-only test also hold semantic content, units and assumptions fixed. | Supported interpretations, forecast source, scientific conclusion, worst change in trajectories, primary loss under both presentations and sensitivity with equal weight per numerical event. [Presentation audit](../scripts/forecast_all/presentations.py) |
| A delayed response can change intervention accuracy | With identical names, packet, requirements and input budget, compare the same permitted input entering a derivative directly or through one fitted memory state. Repeat under neutral relabeling. Where the task requires memory, the direct version is an explicit negative control. | Per-target changes, lag, gain, intervention and level errors, start agreement and eligible model counts. Report which changes were imposed by the specification. |
| Input interpolation affects transfer | Follow any declared rule. On tasks without one, compare linear, left-held and a single choice per model from fitting events only. | Training selection, error and sign failures by method, with the previous graph predictions held fixed in the reference comparison. |

## What the development ablations already show

The [408-request results](PHASE_C_ALL_FORECASTS_RESULTS.md) include two
comparisons to retain even if they complicate the main result. Extra fitting on
previously blocked graphs helped the most. Replaying unconfirmed fits could
hurt the mean despite improvements on individual events. The top tenth by
forecast disagreement concentrated errors, but one outlier accounted for half
of the identified loss. Always report the common denominator and a sensitivity
analysis for the largest contribution.

## Before final evaluation

1. Pin the primary estimator, substitute order, scientific assumptions, numerical
   budgets and intervention groups. Publish the actual fit and call counts, including
   projections, retries and checks. If an LLM is in scope, pin its prompts, model,
   seeds, call limits, and whether its output changes the grammar.
2. Keep a frozen-input comparison and a separately labelled sensitivity
   comparison for order, identifiers and units. A change under renaming may expose
   a numerical tie. Never select the most successful ordering per benchmark.
3. Retain unrepresented-family and indistinguishable-mechanism controls. An
   empirical forecast error can justify inspecting an equation. A claim that a
   requirement is impossible needs an explicit argument and error assumptions.
4. Decide what the paper will claim before opening the official evaluation.
   Current common-roster and synthetic controls are development results. Fresh
   interventions and genuinely budget-matched reruns are still needed.

## Automatic graph hypotheses · 20 December

See the [whole-event results and replication commands](PHASE_C_SHARED_GRAPH_RESULTS.md).
Retain the earlier numerical reference, public panel, automatic whole-graph
choice, strict preservation and unconditional replacement as separate
arms. The four formerly uncovered packets now receive 64 ODE forecasts.
Eight losses on the hard feedback system survive a smaller mean loss.
Include worst-event error and changed command support throughout.

* On the same fitting subsets, compare the ordinary signed loop with the
  lagged inhibitor. Cross these choices with sensitivity-based ranking and
  inner command omissions. Charge inner estimations separately. Include
  the independent [input-group split](PHASE_C_COMMAND_EXTRAPOLATION.md)
  to prevent command copies from crossing a partition.
* For coupled responses, compare direct, coupled and routed structures,
  fitting before and after adding peak constraints, loss alone, and the
  protected choice. Keep conditional shape data for both targets. Count
  the number of repeated peaks recovered and all active secondary inputs
  that lose their effects. The [unexcited-input control](PHASE_C_UNEXCITED_PATHS.md)
  separates lack of source variation from a failed numerical fit.
* Repeat the public-role reader on related systems with names and units
  changed. For the same paired training records, report where the selector
  changes under anonymization despite equivalent new alternatives. Do not
  pool a translated task with its source as independent evidence.
* Keep the negative controls on [response windows](PHASE_C_RESPONSE_WINDOWS.md),
  [extra memory](PHASE_C_ORION_MEMORY.md), [opposing response](PHASE_C_OPPOSING_RESPONSE.md)
  and [turn timing](PHASE_C_TURN_DISTANCE.md). More fitting work can reduce one
  error without improving the requested waveform on a different command.

### Does an additional term fix the right part of a waveform?

* Compare the [complete compact graph and its path deletions](PHASE_C_GRAPH_ATTRIBUTION.md).
  Along a fitted path, the initial term, delayed response, rising response
  and direct inputs must add up to the second target. Rerun the whole system
  with each incoming term removed in turn. Record changes in mean error,
  peak count, timing, height and the dip between peaks. In one development
  case removing a direct term lowered error but erased an observed peak.
  Separate the effects of deleting a term at fixed coefficients and refitting
  the restricted model. Only the first has been tested here.
* In a [one-coefficient expansion](PHASE_C_GRAPH_SPEED.md), compare the
  original value, fitting the same graph again, the best edit with and
  without projection against existing derivatives, and the protected
  choice. Match the evaluation cap and initial point, report the extra
  derivative pass separately, and retain failures. The projected directions
  lowered the average error on the compact responses but worsened it on the
  feedback systems. The local optimality result is limited to the specified
  linearization.

### What improves extrapolation to unfamiliar inputs?

* Compare whole-event and [constant-interval evidence](PHASE_C_COMMAND_EXTRAPOLATION.md)
  with the same outer assignments, initial conditions, graph set and
  fitting rules. The detector changes which fits are attempted. Report
  the number and cost of those fits separately.
* Within the same two fitted graphs, compare training risk and [extra fits
  withholding commands](PHASE_C_GRAPH_COMMAND_SELECTION.md) under both
  omission schemes. Report the inner optimization cost. Fix the rule in
  advance of an independent evaluation. In development its effect reversed
  between the schemes. Keep the [hindsight optimum](PHASE_C_GRAPH_SELECTION_LIMIT.md)
  and [timing limits](PHASE_C_GRAPH_RETIMING.md) outside the selection code.
* Treat alternate prompts for the same generated trajectories as paired
  controls, including any duplicated regressions. Keep the separate renaming
  check apart from perturbing the equations, input schedules or initial
  states. Use the source system and intervention as the units of replication
  when reporting uncertainty.

### Can one new intervention change the prediction without spoiling prior successes?

Use the same compact graph, same starts and same 60-evaluation cap per fit.
Cross a direct gain or a delayed gain with least squares or
[separate response and level constraints](PHASE_C_GRAPH_INPUT_GAINS.md).
Report all eligible parents, all attempts and the cost of the final independent
trajectory check. In the primary development comparison the delayed edit
passed in 2/11 and 6/11 eligible decisions respectively, counting duplicate
descriptions. Neither direct edit passed. In the grouped study both delayed
edits passed in 2/8 decisions. Preserve the pre-edit decision as a control.
Do not report 6/11 as evidence for extrapolation.

Use three distinct comparisons.

* **No exposure in fitting.** Enumerate admissible paths with different gains.
  Compare numerical and scientific outputs separately. Under a constant
  input [52 sampled models](PHASE_C_CONSTANT_INPUT_PREDICTION.md) agreed on
  the fitting events. Compare predictions with both an unchanged input and
  a newly active one. Agreement on the former need not constrain the latter.
* **One exposure in fitting.** For the canonical full fit the signed difference
  changed from +17.359 to +15.999 against +15.992 recorded. All 15 other
  trajectories are unchanged by construction. Quantify waveform and level
  errors as well as the difference at its maximum. Include the [term
  deletion](PHASE_C_GRAPH_ATTRIBUTION.md) that lowers NMSE but loses a peak.
* **New exposure after fitting.** This comparison requires at least two
  distinct active schedules, one excluded from all construction, fitting
  and selection. It is unavailable in this training panel. Never substitute
  changes on the fitting event, repeated wording, or an omitted trajectory
  on which the input remains at its reference for this comparison.

### How much mathematical vocabulary should construction see at the start?

20 December. For the main result give the practical algorithm the entire
predeclared library compatible with the public task. Either search broadly
or use an expansion rule fixed on development evidence. The algorithm may
select among the methods in training. Never use the best separate test
result after seeing the scores. Fit the deployed candidate on every
training event and issue every forecast. Assess specification uncertainty
separately. Requiring low error after erasing the only informative example
would change the question.

* **How to search.** Start with exactly the same graph and available
  library. Compare continued optimization, offering all terms immediately
  and opening the same library by degree. Match the cap on nonlinear trials
  and report the actual nonlinear cost, projection work, discarded terms
  and largest local ranking gap. Also give a cost frontier. The
  [first study](PHASE_C_DEVICE_FAMILY_RESULTS.md) used six rounds of two
  trials. It was conditional on one signed feedback family.
* **What the library covers.** Vary the allowed vocabulary independently
  from that comparison. Include synthetic tasks with a representable true
  mechanism, a missing interaction on the correct graph and a missing
  dependency. In each, compare keeping the restricted library, expanding
  it by rule and making the full library available initially. Use a common
  withheld set of interventions and fit cap. Record whether a proposed
  expansion restores the missing family, whether it was selected, and
  what the forecasting and scientific checks found. Keep reference equations
  with the evaluator. Characterize observational equivalences before
  scoring exact recovery. A staged opening of a fixed menu alone does
  not measure discovery of a term outside that menu.
* **Role of omissions.** Separate [changing one proposed edit by
  reweighting](PHASE_C_CONSTRUCTION_WITH_OMISSIONS.md) from [using internal
  fits to choose a procedure](PHASE_C_FAMILY_DIAGNOSTIC_PLAN.md). Compare
  both with all-data ranking on new commands. Charge extra local solves
  and reconstruction of the internal folds. Report performance after
  deleting an individual training intervention in a separate sensitivity
  table. Explicitly flag deletions that remove all exposure to an input.
  Keep hindsight terms and hindsight graph choices out of the competition.
  Retain the original per-event records when applying a later numerical
  sensitivity check.

### Does the graph test identify a limitation that parameter fitting cannot resolve?

Use the [output feedback study](PHASE_C_OUTPUT_FEEDBACK_CHECK.md) as a
development example. On matched known inputs with unequal measured starts
and common hidden preparation, a reversal can exclude every model without
a path back from the measured differential state. Compare the triggered
edit against three equal-budget alternatives from the existing vocabulary
and an unconditional opening of feedback. Include cases with no informative
pairs. Measure false crossings as well as forecast error on new commands.
Repeated common input prefixes can replicate one observation. Report the
number of distinct comparisons before the input changes and include the
post-change error separately. A successful equality-constrained refit
of the same graph diagnoses the role of the objective. Its extra fitting
cost and its access to the constraint must be counted explicitly.

### Who should expand a missing term?

The [matched comparison](PHASE_C_EQUAL_EXPANSION_RESULTS.md) isolates the
source of new terms for a known affine parent. Preserve the distinction
between 34,107 equal term subsets, 36,051 with joint fitting of both
blocks, and the separate cost of one language-model call. A larger
comparison gave all methods an identical first 30 blocks. The paired
uncertainty intervals and the example in which the two sources split a
useful pair are important to interpreting the result.

For the paper comparison, freeze the [information and evaluation
contract](PHASE_C_FREEZE_STATUS.md). Use independent equations for any
confirmatory claim about a policy chosen from these experiments. Keep
every failed proposal in the numerator of failure rates and every
requested expansion in the denominator. Include the same deterministic
fallback and report its use. Separate predicting new trajectories from
recovering the generating function and creating a new mathematical
operator. Verify that data serialization preserves the order of declared
roles before binding a finite number of terms.

## Preserving trajectory features during revision · 22 December

Keep the [three-way equation study](PHASE_C_COUPLED_REVISION_RESULTS.md)
separate from the [protected rehearsal](PHASE_C_PROTECTED_REHEARSAL_RESULTS.md).
The former changes where equations come from. The latter changes which
fitted revisions may replace the current model. For the latter, preserve
the following comparisons when evaluating the frozen procedure.

* Turn off only the individual timing, level, swing and recovery checks.
  Rerun downstream search under the same caps. Count lost successes, new
  successes and errors on all events. Retain domain and pathway constraints.
* Cross simplification with and without preservation of the best expansion's
  measured successes with fitting with and without the worst-event limits
  in the objective. Always enforce the same final limits. Compare the four
  policies at the same stopping rule for production. The development
  optimizer control used matched opportunities, while the joint rule
  stopped early on a successful refit. Report actual work in either case.
* Compare stopping after response refitting to allowing new direct or
  filtered paths. Count nominated, attempted, fully repaired and blocked
  responses separately. Show all outputs from each rare intervention.
  Group repeated numerical data by channel role. Separate comparisons with
  changing auxiliary signals and display the effect of changing only the
  input in each fitted model. Measurements of the latter effect require
  experimental support beyond a model sensitivity calculation.
* Test renaming after compilation separately from reading a new prompt.
  Use the same channel roles, graph constraints and input histories for
  the first comparison. For the second, record any change in the supplied
  information, including sign declarations.

## Stopping after a missed trajectory feature

The [training-only comparison](PHASE_C_FEATURE_REVISION_RESULTS.md) uses
the same combined model as the starting point for each task.

* Compare stopping, coefficient refitting, allowing a term on existing
  states and permitting a new state. Report existing model size alongside
  the changes. Separate a veto after selection from a cheaper search
  that never tries that option.
* Separate expanding the number of recurring groups examined from requiring
  one or two complete focal repairs, searching isolated errors, accepting
  partial improvements or attempting a second round. Compare the same
  winner with and without the check on other events. Count actual solver
  requests in addition to fit attempts.
* Report both gains and losses in complete features, distinct affected
  events, protected intervention responses, NMSE and sensitivity to the
  tolerance and matching of turns. Count numerical datasets as well as
  presentations. Keep all requested forecasts in the denominator.
* Use physically omitted training schedules as a separate robustness check.
  Distinguish an uneditable model format, an unmeasured feature and a
  correctly fitted feature. Freeze the forecast rule before opening any
  official evaluation outcomes.
