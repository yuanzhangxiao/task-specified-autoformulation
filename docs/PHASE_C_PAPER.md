# From a scientific specification to a forecast and a check on the specification

23 December 2026 · Paper evidence after the frozen Phase C test

**Proposed thesis.** Scientific requirements help restrict the search
for dynamical models. The resulting models can in turn help test some
requirements. These two directions need different evidence. A useful
forecast can coexist with several plausible mechanisms, and even a
misspecified ODE can point to informative comparisons.

Lead with the second direction. When testing a proposed restriction, the
algorithm suspends that restriction and constructs competing graphs. It
retains unrelated requirements. This lets a scientist challenge an
assumption without counting an enforced path as a discovery. A new
[blind experiment](PHASE_C_CONSTRUCTED_RESULTS.md) evaluated the two
steps together. Its scientific decisions and the earlier frozen forecast
scores belong in separate tables.

## A concise contribution statement

1. **Construction under partial observation.** We compile a supplied
   scientific specification into constraints on a graph of observed and
   hidden quantities. Necessary conditions from training trajectories
   exclude some graphs before fitting. During revision the algorithm
   looks for errors that changing existing coefficients cannot readily
   address. It tests new equations and pathways while protecting earlier
   responses.
2. **Assessment of a scientific restriction.** A fitted model predicts
   how interventions should differ. We use these predictions to rank
   evidence against two nested restrictions on a specified input and
   output. A calibrated procedure controls the risk of discarding the
   true behavior. We derive an optimal allocation for a finite comparison
   table and bound its loss of expected utility under a working mixture.
3. **Evaluation with explicit failure cases.** We separate the cost of
   ruling out proposals, the predictive value of revision, the recovery
   of intervention responses and the strength of evidence about a
   hypothesis. Held-out trajectories expose failures that aggregate
   error and pathway checks alone would miss.

The main condition starts with reviewed, formal interpretations of public
tasks. It uses no language model. The optional language-model experiments
belong with the ablations. Treat the system as automatic **from the formal
task**, within the stated mathematical families.

## What supports each statement?

| Question | Evidence | Defensible conclusion | Limit |
|---|---|---|---|
| Can we avoid costly fits? | Across 24 presentations with auditable menus, early checks avoided 130/508 fits. Both orders admitted the same 368 models with the same best losses and ties. | Testing necessary conditions early saved 25.6% of these fits. | This comparison exhausts finite menus with one start each. It cannot measure total pipeline acceleration. |
| Does changing equations add value beyond more fitting? | Across 28 presentations and 108 validation forecasts, fixed-equation refitting gave 0.011009 mean NMSE at 5,625 evaluations. Expansion gave 0.009903 at 5,675. | Mean error was 10.05% lower. Eleven presentations improved materially, 17 tied and none materially worsened. | Comparable realized optimizer counts after construction. The arms have different slot limits and overhead. The detailed controls followed primary validation. |
| What did the full revision achieve? | Parent to frozen validation NMSE fell from 0.011031 to 0.009896. The change is −10.29%. Six of 16 equally weighted panels improved materially. | Improvements concentrated on the easy device and perturbed T1-hard. Those two panels supplied 88% of the mean reduction. | This is a different comparison from expansion versus refitting. Two event-level regressions came from one hard-device panel. |
| Does the chosen rule forecast novel events? | The sole frozen method issued 168/168 open-loop forecasts, zero substitutions. Mean NMSE 0.073730, median event 0.004298, equal-panel mean 0.064529. | It forecast all requested events on these familiar systems. Four forecasts account for 71.7% of the total loss. | The independent units are fewer than 168. The 28 presentations share 16 numerical panels and some physical systems. No external method has a matched result in this test packet. |
| Can model construction guide a protected assessment? | On 288 new systems the constructed equations detected 126/192 effects and isolated memory in 29/96. Magnitude alone gave 107 and 22. Both lost the truth three times. | The gain was 0.090 additional correct points per system, paired 97.5% interval [0.042, 0.138]. | The gain over the broad fixed equations was 0.014 [−0.021, 0.049]. This study does not establish the need for sparse search. |
| Can a fixed set of fitted models also help? | In 144 blind cases across 126 design blocks, fitted ranking challenged 75/96 erroneous bans and found memory in 15/48 cases. Magnitude alone gave 67 and 12. | The predicted pattern provided information beyond the size of a difference. | The blind experiment used its own equation bank. Only 16 results left a single behavior, with one error. |
| Does calibrating the decision matter? | In the same cases the ordered procedure lost the true behavior in 1/144. Thresholding the posterior at 95% lost it in 26/144. | Under these shifts a large posterior probability alone was a poor basis for excluding alternatives. | The posterior rule can work well with a matched prior. The numerical comparison gives no universal Bayesian ranking. |

Sources and reproduction instructions are linked in the last section.
Material validation differences exceed both 0.0001 and 5% of the smaller
score. They are descriptive. None of the test observations was used to
choose a policy.

## How the method works

### Scientific requirements guide graph search

A requirement for an input to affect a target can be met by a path
through another quantity. A more specific requirement can demand a
distinct dynamic intermediate. Start with declared input roles, allowed
histories, initialization rules and signs. Enforce those obligations
while considering paths, equations for latent states and readouts.

For example, a deterministic model with unique solutions cannot predict
different values from identical upstream histories, identical relevant
starts and shared coefficients. The same argument for an algebraic
output concerns its arguments at that instant. An allowed hidden initial
difference can invalidate the first argument. An omitted dependency can
be necessary without any single new edge being identifiable. In the
menu audit, 44 rejections followed from public constraints alone, 83 from
training constraints alone, and three from both. A further numerical
lower bound removed zero. Ten survivors failed later checks.
The audit reduced objective calls from 16,720 to 12,056 and measured CPU
time from 141.30 to 102.03 seconds including the local checks.

The [frozen procedure](PHASE_C_FORMAL_FREEZE.md) has six routes,
selected by formal task properties. It uses coupled feedback, memory,
balance and storage assumptions developed on this suite. The input to
search contains no reference equation. The routes still encode scientific
and mathematical choices. A new task can fall outside their coverage.

### Training residuals guide revision

On supported models the algorithm first refits coefficients. It projects
candidate corrections and residuals away from directions already available
to those coefficients. This local ranking prioritizes function changes.
It then refits and checks whole trajectories. If an informative
intervention is still wrong, it tries focused refits and a short list of
allowed direct and memory paths. It checks the proposed repair at two
resolutions, protects previously successful features and responses, and
favors fewer new states, edges, terms and operations inside a loss band.
This bounded search retains the incumbent when a repair fails.

For a concrete graph edit, the two presentations of perturbed T1-easy
kept a new filtered meal signal. In the named model,

$$
h(0)=0,\qquad \dot h=0.08715(u_{\mathrm{meal}}/30-h),\qquad
\dot z=f_{\mathrm{prior}}(\cdot\,;\hat\theta_{\mathrm{new}})+0.47077h .
$$

Here the last expression denotes a change to a derivative's right-hand
side with refitted coefficients. The presentations gained four complete
training response matches together. No validation presentation materially
improved from this graph step alone. The validation set contained no
eligible designated rare responses.

Across the 28 primary models, revision added 23 terms **in total**.
It added at most one state and three terms to any single model. This
does not measure the complexity of the parent. A short list of state
variables can still support complicated nonlinear interactions.

### The fitted model guides a statistical test

Ask one question in advance. Does varying a particular input change
a measured output, given the same preparation and other supplied
histories? Class N has no effect, C permits an effect of the current
input only, and H permits a dependence on earlier inputs. A target can
itself carry memory. Several internal graphs can have the same observable
implications.

Fit on one set of events and hold that fit fixed. On independent
assessment events use matched contrasts, separating evidence of an
effect from evidence that persists when the current input agrees.
Integrating over fitted hypotheses and coefficients gives predictive
densities for these contrasts. The predictive likelihood ratios tell
the test which patterns deserve weight. The null experiment determines
how much evidence suffices to exclude an explanation.

* The guarantee applies to **one prespecified input–target pair**. At
  level 0.025 it bounds the repeated-experiment probability of excluding
  the true behavior. All five specification readings derived from the
  same surviving set share this protection. Additional pairs require
  simultaneous calibration. The separate 0.025 family check has its own
  assumptions. The combined upper bound is 0.05 when both apply.
* With a known Gaussian observation law, the procedure marks at most
  $k$ history cells per row and selects at most $kn$ effect cells in
  an $n$ by $n$ reference table, where $k/n=\alpha$. A second exclusion
  requires both. The optimal ordering maximizes expected correct exclusions
  under the working predictive mixture and those capacity constraints.
  With both contrast blocks, exact ranks and symmetric tie breaking,
  the expected reward at $n=400$ is at least 82.23% of the corresponding
  ideal conditional optimum. The bound concerns expected utility.
  The measured study withheld decisions at boundary ties.
* A separate version permits unknown time correlation under exchangeability
  of whole error trajectories within matched groups. It lost the truth in
  10/768 exchangeable cases and 22/192 cases designed to break that
  assumption. Matching conditions and the observation law matter.

These arguments require exogenous, accurately known inputs and appropriate
control of hidden starts. A poor fitted equation can cost power even when
the exclusion bound holds. Failure to detect an effect can leave an
arbitrarily weak effect possible. A claim about a graph can inherit the
bound only through a sound implication shared by every allowed realization.
For example, a ban on *all* paths implies N. A ban on one direct edge
can still permit indirect effects.

## What the results tell a scientist

| Study group | Presentations | Test events | Mean test NMSE | Complete features | Response checks |
|---|---:|---:|---:|---:|---:|
| T1 | 8 | 48 | 0.008754 | 142/164 | 78/80 |
| T2 | 8 | 48 | 0.031666 | 326/436 | 113/120 |
| CSTR | 4 | 24 | 0.001240 | 96/104 | No eligible pairs |
| Alien device | 4 | 24 | 0.433912 | 66/148 | 6/24 |
| Detention basins | 4 | 24 | 0.000118 | 90/92 | 12/16 |
| **All** | **28** | **168** | **0.073730** | **720/944** | **209/240** |

NMSE averages squared errors after time zero in units of each target's
training variance. Average over time, targets, events and presentations,
in that order. All 144 events on the reserved schedules had a mean of
0.085999. The 24 basin events used new schedules fixed after validation
and before generating or scoring their outcomes. Their mean was 0.000118.
The 240 response checks reuse event pairs. Of these, 164 involved changing
auxiliary histories and 76 kept them fixed. Each feature group must pass
every applicable test.

**A represented path need not give an accurate response.** All 28
equation graphs represented the specified pathways. In the additional
T2 comparison, the canonical insulin contrast at minute 37 was
+25.549 pmol/L. The named hard model predicted +25.239 and the named
easy model −0.188. This uses the test infusion against the 90 g meal-only
training reference. The easy task also supplied changing auxiliary
histories. It is a diagnostic across splits, with no causal interpretation.
T2 insulin forecasts passed 44/48 main peak timing checks but only 3/28
complete double-peak checks. Both observations belong in the paper.

**A small median error can coexist with a poor response to a new schedule.**
The hard device gave NMSE 2.264 on a rapid periodic input and 2.179 on an
accelerating wave. It missed the recovery in one and predicted a rise
instead of a fall in the other. The [frozen-state analysis](PHASE_C_FAST_INPUTS.md)
gives quantitative limits on what changing only the output law can repair.
The two alternative public descriptions gave identical predictions.

**A forecast can help test a claim even when it misses absolute levels.**
On the new 288-system panel, the graph constructor selected up to three
equations for each possible behavior. An independent intervention could
then reveal a persistent difference after the queried input returned to
a common value. The [worked example](PHASE_C_CONSTRUCTED_RESULTS.md)
shows the actual equations. In mixed interventions the graphs supplied
22 of the 26 additional correct points over magnitude alone. The
protected procedure left all three explanations in 159 cases, established
an effect in 99 without resolving memory, and isolated memory in 30.
The true behavior survived in 285. Directly reporting the model's
preferred class as scientific confidence would be risky. Of 98 disclosed
cases with at least 95% weight on one class, that class was wrong in 36.

**A calibrated assessment can remain inconclusive.** The earlier 144 blind cases
gave 69 results with all three classes left, 59 with C and H, and 16
with H alone. The method challenged zero of 48 valid no-effect bans but
incorrectly challenged one of 48 valid current-only restrictions. These
are distinct error counts. On the 28 official tasks the observation laws
were unspecified. All scientific judgments remained unresolved. Even
before reserving fitting events, only 12/40 distinct panel-level queries
had an exact matched comparison. Eight had enough whole-event assignments
for an effect test and six for history. A forecast and a scientific
judgment serve different purposes.

## What to put in the paper

* **Main argument.** Start with the returning pulse from the new blind study. Show one graph requirement, its observable
  implication and the alternatives that remain after assessment. Follow
  it with the finite allocation theorem and the blind comparison.
* **Main empirical tables.** Separate the official forecast table,
  the validation comparisons and the blind exclusion table. Include
  missed features, errors and unresolved counts alongside successes.
* **Figures.** Use T2 to distinguish a drawn path from an intervention
  response. Use the device comparison to show why state recovery from
  input–output data is hard. The strongest example for the statistical
  procedure is the returning pulse alongside a sustained step.
* **Appendix.** Put model sizes, exact equations, per-panel results, resource
  accounting, interpreter experiments, the optional operation proposals
  and the second revision pass here. The combined 20B controls reproduced
  the deterministic forecasts. Removing feature protection slightly
  improved the validation mean while sacrificing some prior training
  successes. A further pass spent 66.4% more evaluations for a 0.81%
  validation improvement. No claim of LLM superiority or optimal stopping
  follows. The history-specific bonus tied the simpler fitted ranking
  in the blind study.

## Evidence and next decisions

[Remaining experiments and decision rules](PHASE_C_PAPER_GAPS.md) ·
[Calculation scripts](../scripts/paper_evidence/README.md) ·
[Formal tasks](PHASE_C_FORMAL_TASKS.md) · [Registered primary](PHASE_C_FORMAL_EVALUATION.md) ·
[Validation](PHASE_C_FORMAL_VALIDATION.md) · [Ablations](PHASE_C_FORMAL_ABLATIONS.md) ·
[Theorems](PHASE_C_ORDERED_THEORY.md) · [Guarantee scope](PHASE_C_GUARANTEE_SCOPE.md) ·
[Earlier controls](PHASE_C_ORDERED_RESULTS.md) · [Test](PHASE_C_FORMAL_TEST.md) ·
[Constructed alternatives](PHASE_C_CONSTRUCTED_RESULTS.md) · [Assessment after search](PHASE_C_CONSTRUCTED_METHOD.md) ·
[Reproduction](PHASE_C_CONSTRUCTED_REPLAY.md)
