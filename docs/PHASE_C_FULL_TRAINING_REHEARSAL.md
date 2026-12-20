# A complete training run from public instructions

[Algorithm table](PHASE_C_FULL_TRAINING_ALGORITHM.tex) · [Information limits](PHASE_C_INPUT_INFORMATION_LIMITS.md) · [Earlier graph algorithms](PHASE_C_GRAPH_ALGORITHMS.tex)

This development rehearsal uses every training event in each public packet.
The goal is one automatic invocation with a verifiable numerical recommendation
and an assessment of what the selected equations can express. Previous
development results influenced the design of these families. The score here
measures reproduction of the training data. It does not estimate performance
on new interventions.

## Information supplied

Each case exposes exactly `proposer_prompt.txt` and `train.json`. The latter
contains clocks, external inputs, permitted auxiliary histories, fixed values
and observed training targets. The study wrapper records the directory label
for the report. The numerical stage receives just the prompt, validated rows
and a directory named by their digest. It takes no benchmark identifier,
answer key, example solution, simulator access, choice of channels, omitted
outcome, saved fit from another study or hand-selected intervention. The
reader and search families are shared and were developed on examples from
this suite. Domain terms can occur in existing readers. The integration adds
no case-specific rules.

The public reader is a bounded deterministic interpretation. Some tasks
support only a structural projection. A scientific evaluation under perfect
interpretation requires an independently specified formal contract for each
task. Record that as a separate condition. A successful fit cannot certify a
natural-language translation.

## Method

1. **Read and construct.** Validate each public packet. Generate the existing
   mechanism-aware graph pool. Check structural requirements, permitted
   initializers and input histories. Screen incompatible families where a
   necessary condition applies. Use [the fitting recovery procedure](PHASE_C_CANDIDATE_RECOVERY.md)
   and the [graph panel](PHASE_C_PUBLIC_GRAPH_PANEL.md). Keep the original
   scientific decision and warnings as history.
2. **Compare whole graphs.** The [shared choice](PHASE_C_SHARED_GRAPH_CHOICE.md)
   compares eligible pulse-response and feedback alternatives, preserving
   applicable shape and intervention protections. The model library includes
   more than scalar functions. For example, a filter adds a differential
   state, an edge and a start rule. A nonlinear readout changes how a state
   affects an observation.
3. **Use the retained structure to nominate revisions.** On a selected
   two-output compact response with informative matched input contrasts,
   compare a constrained refit of direct input gains and a new first-order
   memory. [Require the prior successes to survive](PHASE_C_GRAPH_INPUT_GAINS.md),
   including level, peak, domain and other-intervention checks. On a selected
   signed feedback loop with common preparation and sustained responses
   under constant input, run the unchanged refit, broad and staged searches
   on the same training set. Each gets six rounds of up to two fits with
   a cap of 180 residual calls per fit. The broad menu allows all eligible
   products of up to three factors at once. The staged menu admits higher
   degree in later rounds. Recheck the final models independently. Use the
   lowest verified whole-training error, preferring the previous graph on
   a numerical tie. Only a witnessed reversal in the ordering of distinct
   starts under the same forcing can open a [return edge](PHASE_C_OUTPUT_FEEDBACK_CHECK.md)
   from the measured state to another dynamic state. Unsupported edits do
   not trigger. Save all attempts and reasons.
4. **Select and seal.** The previous steps include bounded propose, refit,
   compare and retain loops. Their terminal choice defines a single order
   for all requests. A simpler alternative remains a useful comparison even
   if a more accurate model wins. The procedure does not fit again on a new
   event or choose a different winner for it. It may fall back in the saved
   order if a model cannot supply a valid numerical curve. Preserve the
   method and reason for every fallback. An abstention on mechanism evidence
   does not withhold predictions.
5. **Assess the actual equations.** [Orion's numerical export](PHASE_C_ORION_UNIFIED.md)
   retains the coefficients, graph, initializations, solver and observation
   equations. Additional revisions trace their own fitted right hand sides.
   Recompute reachability for each exported graph, including initial dependencies
   separately. Keep disjunctions such as an input influencing at least one
   target. Report possible paths, missing required paths, possible forbidden
   paths, and any lack of a trustworthy projection. A path need not transmit
   a quantitatively meaningful response.
6. **Replay.** At prediction the only allowed observations of targets are
   their initial values. The interface accepts time and authorized inputs
   and auxiliaries. An algebraic output can be computed at the start. After
   all models have been chosen, save the predictions, then score every
   event, including hard cases. No outer held-out event determines which
   results to issue. An internal check such as the balance solver's
   [approximate event deletion](../scripts/automatic_graphs/balance.py)
   still uses the fitting sample and its Jacobian for ranking. A separate
   omission study tests robustness.

## What the evidence means

Two events with indistinguishable sources, starts and histories in a well-posed
deterministic model must agree. If they differ by \(d\), matching both within
an absolute tolerance below \(|d|/2\) is impossible. Missing paths in a
conservative graph can rule out such a match under the premises. Coincident
or confounded drivers only imply a disjunction. A contrast is attributed to
one input only when it is the only possible changed source through the
measurement. Orient the difference by the first unequal input value, before
looking at the signs of the output differences.

When no measurement bound is supplied, report the minimum possible error
for exact interpolation of the recorded numbers. Do not automatically
reject a real scientific hypothesis for tiny differences. A declared
measurement bound can support a stronger conditional exclusion. A Bayesian
comparison additionally needs a likelihood, predictive alternatives, priors
and an assessment design independent of the fitting and selection that
produced those alternatives. Our [probabilistic work](PHASE_C_GRAPH_CONDITIONAL.md)
conditions on known starts and forcing and uses independent Gaussian
measurement errors with given channel scales. No scale is estimated from
training residuals. Upstream assessments with an independent training split
remain attached to their original hypotheses. This all-training comparison
does not treat its own fit as independent evidence.

## Scores

At each observed target average squared rollout error after the initial
sample and divide by that target's population variance across the available
fitting samples including starts. Average equally over targets within a
trajectory and equally over trajectories for the event-weighted mean.
Also report the mean of the task means. Keep raw RMSE even for constant
outputs. A missing or undefined score makes that comparison mean undefined.
Secondary summaries of repeated feature errors refer to one fitted realization.
The earlier equation-review warning additionally required agreement across
numerical attempts. Neither statistic is a calibrated probability.

The number of presentations includes related names and parameter variants
of the same systems. Avoid treating those as independent replications. The
deterministic search may generate several possible explanations. Ranking a
candidate by its training behavior establishes neither identifiability nor
the adequacy of the supplied family.

## Two kinds of selection

A revision is a proposal. At each applicable step the procedure compares
the proposed model with the incumbent using the fitting evidence for that
step. Some changes have to preserve a previous intervention response or
pass a numerical check. The wider feedback search ranks executable choices
by training error. It can retain a curve with a remaining shape error.
A proposal budget or exhaustion of the applicable operations ends the loop.
The final selection records the resulting order once for a task. It is
neither another optimization loop nor permission to change the primary
model once the outcomes of a request are known.

The original equation review is specifically the
[deterministic fitting diagnostic](../src/autoformalism/research/candidate_fitting.py).
After numerical agreement, intersect the above-tolerance feature errors
at the same sample, with the same sign, across the chosen fit and all
attempts with usable reports. Require that the same target, feature type
and direction recur on two or more distinct events. Subject to the earlier
numerical and input checks, this leads to `review_equations`. The
[scientific policy](../scripts/graph_release/pipeline.py) can keep the
forecast with a warning. A replacement has its own diagnostics. Fitting
a new model does not prove the old warning has gone away.

## Separating translation from modeling

For the main scientific comparison, supply the intended formal reading to
every method and audit graph obligations independently. This rehearsal
keeps the current reader and reports which obligations it projected. A
formal reading must still be checked against the public task before calling
it the intended reading. Use a separate interpretation study to vary one
clause at a time. An LLM translation can be a further robustness study.

The optional [controlled translations](../scripts/phase_c_run/controls.py)
use the [earlier five operations](PHASE_C_SPECIFICATION_REVISION.md).
A case consists of an external input and a task. The controlled reference
asks for an effect on at least one target. Alternatives leave it unspecified,
prohibit it, restrict it to a current value, or ask whether history and
current dependence can be distinguished. The reference is an experimental
condition. It is not a claim that the intended task requires that input.
The operation name does not enter the decision function.

Let two events have equal initial information, and let all other available
histories agree through time \(t\). If just one source has varied and
the observed gap at target \(y\) exceeds \(2\epsilon_y\), a prohibition
is incompatible with the pointwise budget. If the source values also agree
at \(t\), restricting the **input-to-output map** to its current value
is incompatible too. A differential target can itself encode history.
The evidence need not imply a hidden state or a direct edge. If the gap
is already excessive when all inputs and histories agree, the common
preparation, recorded numbers or model assumptions need review before
any decision about an individual source. Report every surviving reading.

The [information bounds](PHASE_C_INPUT_INFORMATION_LIMITS.md) also
describe the entire range of error budgets for which an input restriction
can be excluded. They use an independent calculation on groups of equal
prefixes and provide lower bounds on achievable NMSE.

The study keeps the largest exact gap per distinct disjunction. The same
gap tests every tolerance for its target. Equality at the boundary is
allowed. The sensitivities are zero and 0.01, 0.1 and 0.5 times the target’s
training standard deviation, following the earlier study. These are
pointwise approximation budgets. No conversion to a likelihood is made.
The test conditions on shared causal starts and exact forcing histories.
It cannot resolve a ban when auxiliary histories change simultaneously.
The controlled table measures how often evidence distinguishes readings.
Accuracy and false alarm rates require independently known truth. Scoring
the same fit against five translations is also different from retraining
under each translation.

## Reproduction

Use the project environment with scientific Python, CasADi and one numerical
thread per worker. The full command accepts one or more public packet
directories. Passing the same paths and output root verifies completed
records and resumes interrupted stages. Changed inputs or implementations
require a new output root. The separate controls can run before fitting.

```bash
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PUBLIC=artifacts/phase-c-development-final-v2/public
RUN=output/full-rehearsal-20261220

python -m scripts.phase_c_run run --root "$RUN" --workers 6 "$PUBLIC"/*
python -m scripts.phase_c_run check --root "$RUN" "$PUBLIC"/*
python -m scripts.phase_c_run.report --root "$RUN" "$PUBLIC"/*
python -m scripts.phase_c_run.portable --root "$RUN" "$PUBLIC"/*
python -m scripts.phase_c_run.controls --root "$RUN/controls" "$PUBLIC"/*
python -m scripts.phase_c_run.frontier --root "$RUN/frontier" "$PUBLIC"/*
```

The report displays observations, primary fits and other stored predictions.
The portable archive includes evidence summaries. It omits raw training
packets and numerical optimization directories. Save the expected decision
digest from the manifest separately. Use the same implementation and
numerical environment. A request is a JSON array of records with `time`,
`inputs`, `auxiliaries`, `covariates` and `initial`, with channel
keys as listed in the model. The predict command checks all requested
fields before evaluating an equation.

```bash
python -m scripts.phase_c_run predict --model "$RUN/portable/$PUBLIC_DIGEST" \
  --expected "$DECISION_DIGEST" --requests requests.json --out forecasts.json
```

## Development result on 20 December 2026

The fresh run produced 28 ordered recommendations using 408 training
events. The primary models produced finite rollouts for all 408 events. The
prediction interface used no fallback. The 28 variants contained 26
distinct training packets by content. Several other pairs share a design
under different names. Each variant is included in the totals.

| Quantity | Result |
|---|---:|
| Mean NMSE across events | 0.010990 |
| Median event NMSE | 0.002684 |
| Equally weighted mean of the 28 variant means | 0.010014 |
| Median variant mean | 0.004264 |
| Worst event NMSE | 0.211526 |
| Variants with a repeated feature miss in the selected fit | 13 / 28 |
| Events implicated in such a miss | 114 / 408 |

### Which decisions mattered?

Of the initial decisions, ten retained their original models without
a warning, seven issued warnings, and eleven declined a recommendation.
The numerical selection retained four of the seven warned models and
replaced the other three. It supplied alternatives for all eleven initial
abstentions. These counts describe a change in what the numerical pipeline
can deliver. An unresolved mechanism still carries that status.

The three replaced warnings occurred on named and obfuscated canonical
T2-hard and on obfuscated perturbed T2-hard. On the named canonical case
the first model predicted 54.69 pmol/L at minute 252 of `train_005` when
the measurement was 21.42. The review considered the recurrence of errors
across interventions and fitting attempts. The mean NMSE on this variant
went from 0.063295 to 0.003655 with the compact model, then to 0.003651
with the protected change in response gains. For the paired intervention
at minute 44 the compact model predicted +17.359 pmol/L and the revision
+15.999, against +15.992 measured. The improvement in average error
alone understates this correction.

### What happened to the warning locations?

The report revisits the same event, output and sample even if a later
model no longer flags the feature. For this rehearsal the original
single-fit diagnostic and the stored multi-start warnings agreed on
the locations and residuals in all seven warned variants. This agreement
need not hold for future fits.

| T2-hard version replaced | Earlier locations | Smaller absolute error | Final repeated locations | Shared location, kind and direction |
|---|---:|---:|---:|---:|
| Canonical, named | 40 | 35 | 31 | 23 |
| Canonical, obfuscated | 44 | 39 | 31 | 23 |
| Perturbed, obfuscated | 21 | 19 | 4 | 2 |
| Total across presentations | 105 | 93 | 66 | 48 |

The last two columns use a single final fit. A flagged location is a
measurement on one trajectory, not a distinct scientific hypothesis.
The replacement reduced many errors without fixing all the problems.
The named example at minute 252 improved from 54.69 to 25.18 pmol/L,
still 3.76 above the measured insulin concentration.

The `tolerance` column in `WARNINGS.csv` reports the diagnostic's absolute
error floor. For ordinary peaks and dips, the [feature finder](../src/autoformalism/research/fitting_features.py)
also requires an error exceeding 20% of the excursion from the starting
value, a neighboring sample supporting the miss, and recurrence.
Additional reversal checks can nominate the first peak, intervening dip
and second peak. The floor includes 1% of the training standard deviation,
a numerical safeguard and, with enough samples, a local roughness estimate.
It is distinct from probabilistic measurement error and forecast acceptance.

### Last two revisions

For the last two operations we can replay their immediate parents on the
same requests. Replace `protected_gain` by `compact` and `expanded_feedback`
by `cycle` and hold all other decisions fixed. This comparison starts
*after* the earlier construction and recovery stages.

| Variant group | Presentations | Before | After |
|---|---:|---:|---:|
| Hard device | 2 | 0.062040 | 0.017831 |
| Canonical T2-hard | 2 | 0.003655 | 0.003651 |
| Perturbed T2-hard | 2 | 0.007190 | 0.007182 |
| Other variants | 22 | Unchanged | Unchanged |
| All events, including unchanged variants | 28 | 0.014458 | 0.010990 |

The event mean decreased by 24.0%. The two presentations of the same hard
device supplied 99.97% of the aggregate decrease. Of 408 event scores, 32
improved, 372 stayed the same and four worsened. The losses were on
`train_010` and `train_013` in each hard device presentation. The easy
device had the highest mean, 0.072034, and the worst single event,
`train_012`. Repeated presentations cannot establish broad improvement across
independent systems.

### Limits of the conclusion

The selected graphs represented the available path requirements on 26
variants. The other two had no projected path requirements. Four readings
were limited to a structural family, including two that could project one
memory requirement. A conservative edge can remain when its coefficient
is ineffective. The procedure does not certify the complete intended
contract. All 28 probabilistic assessments remain unresolved. Nine graph
audits found a discrepancy for *exact interpolation* under common causal
starts. Even the largest half-gap in this set was below
\(1.6\times10^{-8}\) in its recorded units. Such small discrepancies
require a measurement or numerical precision assumption before a
scientific rejection.

The full-training result digest is
`ddbeae90a8bceb5493235ec72dee5ea6140e6f0fd7c1dcfa4c5e5121677658eb`.
A second calculation directly from saved curves and training arrays
agreed to within \(1.2\times10^{-16}\) on each event NMSE. The report,
per-event and per-contrast tables and portable model archive are
reproducible local products. No validation or test data enter these
calculations.

## Export and verification

The portable manifest contains 28 choices and 104 model records, including
two numerical references for each task. These references do not represent
independent mechanistic discoveries. One alternative reference failed 18
event checks across two variants. The chosen models produced their own
curves on every event. The stripped model directories reproduced every
selected trajectory exactly. The two command-line checks after extracting
the archive replayed all 16 events each of canonical named T2-hard and the
hard device. The archive requires this implementation and its dependencies.

The manifest digest is
`7b097dbc0b2c4a10c3ae1faf659ed1243104df59e38d19b5d4da8f42a11bb691`.
The archive SHA-256 is
`634b149f9d70bfd68bae9cfb198bb886dfc1efc8e83dab25fcc952b490e6fa69`.

## Next comparison before a freeze

The [matched family comparison](PHASE_C_FAMILY_EXPANSION.md) now implements
the third comparison on eligible terminal equations. The
[measurement error note](PHASE_C_UNCERTAIN_STARTS.md) examines the effect
of a noisy starting value on specification assessment.

Keep three questions separate.

1. **Main experiment.** Give every method the same intended interpretation
   of the public instructions. First review the formal contracts, including
   required balances that admit several possible channel assignments. Record
   missing interpretations instead of inferring them from the best fit.
   Rehearsal with the existing reader is a separate development result.
2. **Specification stress test.** Apply known edits to a fixed formal
   contract. Keep the original contract and edit type hidden from the method.
   Separately measure detection, false challenges, and unresolved decisions
   on claims with known truth. Where truth is unavailable, report what is
   distinguishable under explicit assumptions. Translations produced from
   free text by a language model can test a different distribution of errors.
3. **Equation search.** Start from the same parents and full training data.
   Compare further numerical fitting, search with a larger predeclared
   family, gradual enlargement to the same family, and LLM-nominated
   mathematical families. Keep the number of permitted fits and numerical
   work comparable. Report proposal calls and elapsed time separately.
   Include unchanged cases and failed proposals. A family proposal must
   specify a symbolic form with typed arguments, declared free parameters,
   valid initializers and necessary domain conditions. The runtime checks
   the proposal, instantiates coefficients, and applies the same protected
   fitting rules. Accept no executable code. A new composition outside the
   initial library is distinct from a new primitive outside the expression
   language. Log these separately. No language model participated in this
   rehearsal.

## Checking dependence on channel names

To isolate a potential source of specialization, the
[notation diagnostic](../scripts/phase_c_run/notation.py) uses a
[reversible change of symbols](PHASE_C_GRAPH_RENAMING.md) in memory.
It substitutes neutral symbols in reverse lexical order for target,
input, auxiliary and fixed context names. The role order, descriptions
apart from the replaced tokens, schedules, and values are unchanged.
Inversion must reproduce the exact prompt. No benchmark file is changed.
Run it separately after exporting the models.

```bash
python -m scripts.phase_c_run.notation --root "$RUN/notation" \
  --models "$RUN/portable" "$PUBLIC"/*
```

There are three different questions.

- Will the reader bind the same requirements? Compare the scope,
  disjunctions, directed paths, targets and error assumptions after
  substituting names. Preserve each source, destination and path type.
- Given the **same chosen graph**, will the reachability calculation
  give the same results? Apply the bijection to its edges, states,
  initial dependencies and targets. Recompute the possible relations.
- Given the **same declared channel roles**, will the data checks give
  the same results? Repeat the grouped calculations including their
  witnesses and all controlled statement decisions.

This diagnostic performs no new optimization. It cannot establish that
regenerating and fitting equations under new labels will produce the
same model, or that the original projection was the intended reading.
The [earlier eight-case experiment](PHASE_C_GRAPH_RENAMING.md) did
repeat optimization with an earlier version of the pipeline.

| Check | Same result after renaming |
|---|---:|
| Public reading and represented clauses | 16 / 28 variants |
| Reachable relations in the selected graph | 28 / 28 variants |
| Numerical floors and witnesses | 28 / 28 variants |
| Conclusions and actions for the controlled statements | 960 / 960 comparisons |

The 12 changed readings became unparsed. In the eight named T1 and T2
variants the reader could no longer identify pathway endpoints. The four
basin variants lost a location or local area binding. The test does not
establish that a name is irrelevant to a scientist. It can contain
information absent from the rest of the text. It does show that success
on the original public instructions depends on the supplied language.
The agreement of the other three checks is conditional on already knowing
the graph or roles. It motivates a main comparison with intended formal
interpretations and a separately scored test of language robustness.

The notation result digest is
`e6d7ab6076243cf171ceecf3a85ad84ae28297e377c58298cdacc90a49473999`.
