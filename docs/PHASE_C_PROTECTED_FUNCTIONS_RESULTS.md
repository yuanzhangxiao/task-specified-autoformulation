# When should the fitter request a new function?

30 December 2026 · [Plan](PHASE_C_PROTECTED_FUNCTIONS_PLAN.md) · [Run one problem](PHASE_C_PROTECTED_FUNCTIONS_REPLAY.md) · [Version guide](PIPELINE_VERSIONS.md)

**Keep LLM function proposals in the experimental pipeline.** Complete
the ordinary library search first. When a measured response requires
an input the equation cannot see, let the algorithm try repairing the
graph. For the remaining eligible fits, let the LLM suggest shapes and
let the numerical procedure decide what goes inside them. This is the
opt-in `routed` mode. The December 28 reference and official entries
are unchanged.

* **The five earlier failures.** All 15 fits declined the request
  because the local test predicted worse average transfer to other
  training designs. In 14 fits, changing any function on the same
  graph would still miss an input. We asked anyway. No language term
  cleared the improvement threshold. Graph edits improved three of
  the five systems.
* **The independent 48-system comparison.** Relative to spending the
  same starts on library terms, mean forecast NMSE changed by +0.022%
  for the ordinary LLM invitations and −0.197% for broader ones.
  Both family resampling ranges stayed within the prespecified ±1%
  margin. The broader LLM policy improved six systems and worsened
  eleven. Its attraction here is a wider choice of compact hypotheses.
* **The clearest matched gain.** Directing fitting effort to a
  missing input path reduced mean forecast NMSE by 20.3% relative to
  coefficient restarts. The gains came from just four paired families,
  all with one output and an optional second signal. An entirely
  algorithmic search with the library had the lowest overall mean.
  Routed repair had the lowest median.

[Earlier five](#why-the-original-five-systems-did-not-ask) · [New systems](#forecasts-on-the-new-systems) · [Diversity](#how-different-were-the-proposed-functions) · [Cost](#numerical-work) · [Verification](#reproduce-and-verify)

## What changed at fitting time

Within each repetition the hybrid procedures share four initial
language draws, the same construction starts and deterministic graph
revision. The LLM never proposes a graph revision here. If invited
after fitting, it supplies expressions of one argument. The algorithm
chooses the equation and signals, binds arguments such as sums or
products, screens the expressions, fits coefficients jointly, then
admits or rejects each change. One later request can supply up to
three expressions.

1. **Finish the deterministic search.** The original experimental
   successor could spend a fitting opportunity on a language term and
   thereby skip a useful library term even if the proposal lost. The
   new method completes that search first and preserves its winner.
   It can then spend up to three extra starts. A change must improve
   on that completed result in training. A better fit can still
   predict new inputs less accurately.
2. **Separate three causes of error.** Ask whether another set of
   coefficients could help, whether a needed input has a path to the
   affected output, and whether changing a rate on its existing
   arguments appears useful. The structural check compares events
   matched on starts, covariates and every input history the output
   can see. Different measurements under identical accessible
   histories give a lower bound on irreducible error for that graph.
3. **Test a broader invitation.** A stable but unsuccessful fit can
   receive a trial even when the original local screen found no gain
   across designs. It still needs a usable direction beyond coefficient
   changes. Numerical failure, too little independent variation, or an
   already adequate fit can keep the request closed. Compare each
   language search with exactly as many deterministic starts.
   When an equation grows, the reduction must exceed both 0.0001
   and 5% of the simpler model’s training loss. A replacement for a
   previously added term must still beat that term by more than
   10⁻¹² and pass the same guards. These include the worst training
   event, each output, binding clauses and previously matched effects.

The two routing procedures take the broader policy and redirect eligible
declines. Both attempt coefficient restarts when the evidence points
to a fitting issue alone. When the declared graph has a material
missing input route, one tries algorithmic graph edits and the other
spends the same starts on coefficients. These are **alternative** uses
of the budget. A routed fit does not receive the language proposals
that the wider policy tested instead. The graph edit has priority in
this registered comparison when both diagnoses apply.

## How we measured transfer

Astra committed the fresh design independently. Orion froze the
[decision rules](PHASE_C_PROTECTED_FUNCTIONS_PLAN.md) before training
packets were released. Both are AI agents familiar with the earlier
study. The two panels are separate. They reuse the same format for
anonymous identifiers, which refer to different systems across panels.

The prospective panel has 48 synthetic systems in 24 paired families,
six observation layouts and 31 dependency graphs up to relabeling.
Each starts from a public description, cited formal requirements and
12 fitting events. No starting equation, fitted parameter, task identity
or family membership enters the fitting rule. Only after all fitted
models were locked did Astra release the four crossed input schedules per
system. Reference outcomes followed a single complete forecast lock.
No official benchmark validation or test data were used.

Within an event, average post-start squared errors for each output,
divide by its training population variance including initial samples,
then average outputs. Average equally across schedules, repetitions
and systems, in that order. The two effect scores measure the error in
the predicted **difference** between schedules varying only one input.
The median is taken across the 48 system averages.

For paired comparisons we resample the 24 intact two-system families
20,000 times with seed 30122026. The displayed ranges are the central
95% of the relative differences recomputed on each resample. They
describe sensitivity to family composition. They give neither a
universal equivalence guarantee nor a correction for multiple
comparisons. We specified ±1% of the comparator mean as a practical
sensitivity margin before training. A material system change must
exceed both 5% and 0.0001 NMSE. Ties allow 10⁻¹⁰ absolute NMSE.
The three repetitions share systems and are not independent systems.

## Why the original five systems did not ask

These are the five largest **earlier** forecast errors. The predictions
were unavailable to the fitting procedure. All fifteen fits had requested
four initial LLM sketches. The later request was specifically about
changing the response of one rate to its existing arguments.

Every fit passed the numerical stability screen. All fifteen stopped at
`no_shared_rate_evidence`. Of 201 candidate locations, 131 suggested a
useful change on the pooled fitting data after accounting for adjustment
of the original coefficients. The procedure then estimated local
changes on eleven training designs at a time and checked the twelfth.
The base nonlinear fit had already seen all twelve. Even the best
local change **raised** average projected error in every fit. Removing
the one-standard-error requirement would therefore leave all fifteen
decisions unchanged.

The [input-equality diagnostic](PHASE_C_FUNCTION_GATE_DIAGNOSTIC.md)
found a more specific obstruction in 14 of the 15 fits. With equal
starts and hidden preparation, two events delivered identical histories
to every ancestor of a target while the observed target differed.
Any deterministic, well-posed equation on those same dependencies must
give the same answer. In s09, at time 8, the two measured values
were −0.331 and +0.188. Even a perfect fit of that graph would miss
at least one. The bound accounts for at least 55.5% of combined
training NMSE in this group. On the released designs the corresponding
floor was 32.8% of combined forecast NMSE. It does not specify the
right physical mechanism.

We issued the broader language request on all fifteen fits and tried
three argument-bound proposals per fit. **All 45 passed numerical
qualification, then fell short of the improvement requirement.** The
best training reduction column takes the largest relative gain of any
of the nine trials per system. It is descriptive, never a selection rule.

| Earlier system | Fits missing an input path | Best training reduction from a proposed term | Wider LLM forecast NMSE | Restart forecast NMSE | Routed forecast NMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| s09 | 3/3 | 1.04% | 0.204705 | 0.204705 | **0.058751** |
| s24 | 3/3 | 3.27% | 0.187440 | 0.187440 | 0.187440 |
| s20 | 3/3 | 0.17% | 0.171201 | 0.171201 | **1.04 × 10⁻¹⁶** |
| s30 | 2/3 | 1.73% | 0.141391 | 0.141391 | **0.013592** |
| s22 | 3/3 | 0.33% | 0.116858 | 0.116858 | 0.116858 |

Eight fits accepted an algorithmic graph change. All eight added the
absent input directly to the first target rate. One s30 repetition
already had both paths. It kept its prior forecast NMSE of 0.029236.
The other two improved from 0.197469 to 0.005770. The near-zero s20
result describes the observed forecasts only.

* **s24 exposed a qualification constraint.** At the 12-process cap, the
  graph proposal had to replace an older process. A direct input
  achieved training NMSE 0.006922 compared with 0.115530. The normalized
  strength of the remaining second hidden state's contribution to the
  second output was 9.84 × 10⁻⁹, below the existing 10⁻⁷ threshold. A
  second trial also failed the activity check. The qualifying third
  trial reached 0.115363, too small a gain. No discarded fit received
  forecast credit. A simpler graph without that inactive state remains
  an untested alternative.
* **s22 exposed a search constraint.** All three nominated edits were
  products. The best reached training NMSE 0.268119 from 0.271895, a
  reduction of 1.39%. The direct input alone never received a start.
  A future comparison could reserve one plain additive edit. We left
  this menu unchanged.

Across **all 48 earlier systems**, the graph comparison lowered mean
forecast NMSE from 0.028122 to 0.016248. Nine systems improved, 38 tied
and one worsened. The three above account for 78.1% of the net benefit.
On s33 the loss grew from 0.042068 to 0.065781 despite the training
improvement. That system's three runs had unresolved numerical progress
as well as a structural discrepancy. All nine improvements in this
retrospective comparison involved an optional auxiliary and a single
output. The only adopted edits with a required input and two measured
outputs were the three s33 fits. A missing path can justify an edit
without identifying the best one.

The historical broader LLM and matched library searches scored 0.028108
and 0.028359, respectively. Six systems improved and six worsened.
The mean difference was −0.885% with a whole-family resampling range
from −2.94% to +0.08%. The broader search kept 27 language terms on
11 systems, six below the 0.99 single-term similarity threshold. Of those six,
two improved and four worsened forecasts relative to the completed
library in the same repetition.

## How a rejected term could change a forecast

The [earlier experiment](PHASE_C_SCRATCH_TRANSFER_RESULTS.md) gave
the deterministic search and the LLM successor the same total number
of starts. Inviting the LLM could replace a late library trial. On
s19 in repetition 0 and s35 in repetition 1 the selected terms still
came from the library. Other, better library terms lost their chance
to compete. Those two runs account for 99.6% of the small net
increase in error after other gains and losses offset each other.
Replaying with the original responses preserves this difference. It is
much larger than the disagreement between independent scorers. Drawing
different proposals could still change the comparison.

With the completed library preserved on that earlier panel, s19
recovered the library forecast of 0.002832. The new rule also replaced
the beneficial proposal on s34 and a training improvement on s29 raised
its forecast error from 0.003242 to 0.005304. Across the full panel the
ordinary protected search averaged 0.028488 versus 0.028444 for the
completed library and 0.028484 for extra library starts. **Protecting the
training winner removes one source of regret. It cannot guarantee a
better forecast.**

## Forecasts on the new systems

The frozen hybrid stops after the graph stage. The complete library
adds a deterministic search for terms to that hybrid. The original
successor lets LLM terms compete within those same slots. Extra
library and protected LLM both finish the entire library and add
starts at the original invitation sites. Broader library and broader
LLM do the same at both the original and newly eligible sites.
Restart and routed repair allocate some of the broader search to
the separate diagnostic interventions. The final two rows start
construction without LLM proposals.

| New panel | Mean NMSE | Median | Worst | A effect | B effect | Supported events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen hybrid | 0.147406 | 0.052484 | 1.740769 | 0.142181 | 0.230903 | 452/576 |
| Complete library | 0.091287 | 0.016881 | 1.740612 | 0.058768 | 0.146824 | 455/576 |
| Original successor | 0.091097 | 0.015343 | 1.740612 | 0.058867 | 0.146745 | 455/576 |
| Extra library | 0.091180 | 0.015343 | 1.740612 | 0.058817 | 0.146810 | 455/576 |
| Protected LLM | 0.091200 | 0.015343 | 1.740612 | 0.058798 | 0.146788 | 455/576 |
| Broader library | 0.091609 | 0.015343 | 1.740612 | 0.060266 | 0.146674 | 455/576 |
| Broader LLM | 0.091428 | 0.015343 | 1.733290 | 0.060061 | 0.149711 | 455/576 |
| Restart control | 0.093210 | 0.015343 | 1.733290 | 0.067465 | 0.152232 | 452/576 |
| Routed repair | 0.074304 | 0.010913 | 1.733290 | 0.066601 | 0.107520 | 452/576 |
| Algorithm only | 0.114648 | 0.048773 | 1.365845 | 0.132109 | 0.178472 | 150/192 |
| Algorithm + library | 0.058855 | 0.018208 | 0.334197 | 0.049281 | 0.094361 | 151/192 |

**Primary result.** Protected LLM versus complete library changed
only s40. In repetition 0 the selected term reduced forecast error from
0.018542 to 0.005928. The two other repetitions stayed at 0.018542.
The mean over those three was 0.014337. Extra deterministic starts
reached 0.013368 on all three. So asking the LLM helped relative to
stopping on this one system. Additional deterministic fitting was
competitive at the same budget.

**Wider invitations.** The difference between broad language and
broad library proposals changed sign between repetitions (−0.000126,
+0.000006, −0.000421). The broader LLM procedure won on mean error
but had one material win and five material losses across systems.
One system, s39, supplied 84.6% of its net mean gain. The relative
range for widening invitations versus leaving them narrow extends
outside ±1%, even though comparing the two proposal sources at the
same wider scope stayed inside. The two comparisons answer different
questions.

**Paired comparisons.** Negative differences favor the first procedure.
Counts use 48 systems. Relative ranges resample entire families. The
last column gives the smallest and largest mean difference in NMSE
after dropping any one family. We report every registered comparison.

| Paired comparison, first minus second | Mean change | Relative | Better / tied / worse | Material gains / losses | Relative range | Omit one family, absolute |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Protected LLM − Complete library | −0.0000876 | −0.096% | 1 / 47 / 0 | 1 / 0 | [−0.509%, 0] | [−0.0000914, 0] |
| Protected LLM − Extra library | +0.0000202 | +0.022% | 0 / 47 / 1 | 0 / 1 | [0, +0.118%] | [0, +0.0000211] |
| Broader LLM − Protected LLM | +0.0002284 | +0.250% | 9 / 33 / 6 | 3 / 3 | [−1.188%, +2.371%] | [−0.0003759, +0.0004838] |
| Broader LLM − Broader library | −0.0001802 | −0.197% | 6 / 31 / 11 | 1 / 5 | [−0.585%, +0.377%] | [−0.0002813, −0.0000289] |
| Protected LLM − Original successor | +0.0001031 | +0.113% | 0 / 47 / 1 | 0 / 1 | [0, +0.606%] | [0, +0.0001076] |
| Routed repair − Restart control | −0.0189059 | −20.283% | 8 / 40 / 0 | 6 / 0 | [−53.081%, −2.544%] | [−0.0197279, −0.0133872] |
| Routed repair − Broader LLM | −0.0171242 | −18.730% | 8 / 39 / 1 | 7 / 1 | [−53.483%, +1.339%] | [−0.0206196, −0.0109138] |
| Complete library − Frozen hybrid | −0.0561180 | −38.071% | 23 / 22 / 3 | 17 / 1 | [−71.530%, −6.595%] | [−0.0586910, −0.0227695] |
| Original successor − Frozen hybrid | −0.0563087 | −38.200% | 23 / 22 / 3 | 17 / 1 | [−71.660%, −6.708%] | [−0.0588900, −0.0229685] |
| Original successor − Complete library | −0.0001907 | −0.209% | 1 / 47 / 0 | 1 / 0 | [−1.109%, 0] | [−0.0001990, 0] |
| Broader library − Extra library | +0.0004288 | +0.470% | 8 / 37 / 3 | 6 / 2 | [−1.104%, +2.540%] | [−0.0001860, +0.0007084] |

### Which problems changed?

Of 144 hybrid fits, 26 on ten systems had a material missing-input
signal in training. Three on s21 had already selected a new function.
The registered routing experiment keeps those in the function branch,
leaving 23 graph opportunities on nine systems. Both methods also
restarted the ten fits with a numerical diagnosis and no structural intervention.

| New system | Family | Adopted graph edits / eligible fits | Restart NMSE | Routed NMSE |
| --- | --- | ---: | ---: | ---: |
| s02 | B17 | 2/2 | 0.219104 | 0.035733 |
| s03 | B19 | 3/3 | 0.056937 | 0.055469 |
| s05 | B01 | 3/3 | 0.299933 | 0.008263 |
| s08 | B07 | 0/1 | 0.065805 | 0.065805 |
| s16 | B19 | 3/3 | 0.113467 | 0.043308 |
| s19 | B09 | 3/3 | 0.157786 | 0.001872 |
| s23 | B01 | 0/3 | 0.126713 | 0.126707 |
| s36 | B17 | 2/2 | 0.158505 | 0.052122 |
| s44 | B09 | 3/3 | 0.107573 | 0.009056 |

Each system mean includes **all three repetitions**, even when fewer
than three qualified for the graph comparison. On seven systems the
routed procedure adopted 19 graph changes. Seven sent the missing
driver directly to the measured rate, nine to a hidden rate and three
to a hidden rate multiplied by an existing signal. Each selected
change was ranked first by the prespecified local projection. Each
improved its corresponding forecast. For instance s05 dropped from
0.299933 with a restart to 0.008263 after adding the missing input.
Broader LLM proposals on the original s05 graph scored 0.328188.

* The tiny eighth gain was **avoiding a restart** on s23. No graph
  candidate passed. In each repetition two reached nearly zero fitting
  loss but left an inactive hidden contribution, and the third failed
  the numerical mesh check. The procedure kept the earlier model. No
  forecast was scored for those disqualified fits.
* Only one of 23 opportunities was on a two-output system, s08. All
  three edits in that fit involved products and displaced an old
  process. All increased training error, so both policies retained
  the earlier model.
* In all 19 adopted edits, the missing schedule was a publicly
  available optional auxiliary. The prompt required a path from the
  other signal. The obligatory path alone could pass the verifier
  while the model missed a predictable change. All eight systems
  with any gain belonged to four paired families. Inferring that this
  result transfers to other mechanisms or multiple measured outputs
  would require independent evidence.

**Was this just adding any unused input?** The new panel cannot
separate the rules for optional inputs. The 22 fits that omitted an
auxiliary from an output all showed a material discrepancy. For other
inputs the check did discriminate. Of 25 fits omitting an external
control from at least one output, only four had a material discrepancy.
The remaining 21 include legitimate omissions, such as an explicit
prohibition on one input affecting the first target in s39. On the
earlier panel the check flagged 29 of 47 fits with a missing auxiliary
route. The algorithm applies the same equality test to either role.
These are post-scoring counts, without a new comparison against
indiscriminately adding every unused input.

### Where the policies still fail

All 5,568 forecasts were scored, including 93 persistence fallbacks
caused by domain checks across five distinct system–schedule pairs.
This counts repeated predictions across policies. In the routed
procedure, **12 of 576 events accounted for 58.6% of total NMSE**
through fallback. The fully algorithmic library used persistence on
one of 192 events, accounting for 8.0% of its error. Supported events
in the table require both formal support and a valid rollout.
Across the 144 fits, each of the six new policies
preserved the same individual binding statuses as the complete library.
The respective model grades were 116 supported, 18 unresolved and
10 conflicting. These grades concern the supplied mathematical clauses.
They cannot establish a physical identity for a hidden variable.

* In s11 both routing policies accepted a numerical restart in all
  three repetitions. Its training error fell from 0.406717 to 0.404538.
  A new schedule then required a persistence fallback. The mean rose
  from 0.267212 to 0.393753. This accounts for the three extra
  fallbacks and three lost supported events relative to broader LLM.
  There was no such difference between routed repair and restart.
* In s39 a wider LLM invitation reduced repetition 2 training error
  from 0.345838 to 0.134779. It improved both successful new rollouts
  but the two domain failures still incurred 3.08585 and 3.63544.
  Across three repetitions the routed policy scored 1.733290 versus
  0.138533 with fully algorithmic construction and the library. The
  latter had no fallback on this system.
* Algorithm + library had the best mean on the full panel. Removing
  the pair containing s39 reverses the ordering, to 0.054705 for
  that control and 0.036157 for routed repair. This is a sensitivity
  check only. The comparison includes different initial hypotheses
  and later choices, so it cannot isolate the effect of one LLM turn.

## How conservative was the original invitation?

The original rule requested 23 turns in 144 fits across eight systems.
Broadening added 60 after a local test failed to generalize across
training designs and 42 after a site failed to show repeated advantage.
Of the remaining 19 fits, nine were already accurate, seven had
unresolved optimization and three looked adjustable through existing
coefficients.

The scheduler never sees future errors. After release, we can ask how
much error was even exposed to a possible change. Sum the completed
library's forecast NMSE for eligible repetitions and divide by the
sum over all repetitions. With all other fits fixed, that is the most
a **perfect** replacement could remove. For a sharper upper limit,
subtract the input-equality floor within each eligible run before
summing. This gives each group of indistinguishable observations its
own best constant. Legal equations may be far less flexible.
These percentages describe an upper limit. Realized gains may be much smaller.

| Scope on the new panel | Fits | Systems | Share of library error | Maximum panel gain on the same graph |
| --- | ---: | ---: | ---: | ---: |
| Original invitations | 23 | 8 | 3.10% | 3.07% |
| Additional invitations | 102 | 35 | 82.21% | 67.28% |
| Combined invitations | 125 | 42 | 85.31% | 70.34% |
| Invitations after routing | 102 | 36 | 58.10% | 58.04% |
| Missing-route check | 23 | 9 | 27.21% | 12.30% |

Rows overlap. “Missing-route check” contains decisions for which
the input-equality test located a material single-driver discrepancy
and the registered intervention was applicable. Its final column is
the limit for changing functions **without adding that missing path**.
The graph-edit policy can exceed that limit. All bounds use the
completed library's fixed dependency graph, identical preparation and
observationally exact inputs and targets. Noise, hidden changes in
preparation or an unrecorded varying cause require additional
assumptions. An event-dependent switch to fallback can also break the graph
equality assumption. No fixed-graph policy here used a fallback on
a fit with a positive forecast floor above numerical tolerance. A
zero floor is inconclusive.

On the earlier systems, the ordinary invitations covered 1.05% of
library error. The wider ones covered 94.65%, with an optimistic
70.59% maximum reduction on unchanged graphs. The three recovered
difficult systems on that panel all used new input paths.

### Did the same failure recur on the next five?

On the earlier panel, the same five ranked highest for every hybrid
method. On the new panel the answer depends on the comparator. This
breakdown ranks **after** all the forecasts were scored, solely for
diagnosis. Take the five highest errors of the completed library.

| New system | Why the later request stopped | What happened in the intervention | Complete library → routed |
| --- | --- | --- | ---: |
| s39 | No repeated advantage, three fits | One new term helped the two valid rollouts. Two more used fallback. | 1.740612 → 1.733290 |
| s37 | Unresolved optimization, three fits | No restart qualified. One invalid rollout per fit remained. | 0.334197 → 0.334197 |
| s05 | No transferable local gain, three fits | Three missing-input edits won. | 0.299933 → 0.008263 |
| s11 | Unresolved optimization, three fits | A restart won on training and introduced a fallback. | 0.267212 → 0.393753 |
| s02 | Two failed local screens, one lacking repeated gain | Two missing-input edits won and a library term remained in the third. | 0.219104 → 0.035733 |

Starting instead from the five worst **frozen** hybrid forecasts gives
s39, s01, s38, s37 and s46. The ordinary rule did invite the LLM on
s01, s38 and s46. The completed library already made substantial gains
on all three. High forecast error alone cannot tell the fitter whether
to ask for another function.

## How different were the proposed functions?

One expression can generate many terms. For example, the language
model can supply `tanh(T)` and the fitter can try setting `T` to a
scaled signal, its square, a sum, a difference or a product. Many
expressions or bindings have almost the same effect on the observed
trajectories.

For each extra term, project its local trajectory changes off the
directions already reachable by adjusting the old coefficients.
Compare the resulting unit vector with each similarly profiled
library term at the same location. Use the largest absolute cosine.
A value below 0.99 is the registered stricter diagnostic. In geometric
terms, even the closest single direction then leaves more than
14.1% of the vector norm unexplained after optimal signed scaling.
This is local to the fitted point, observed design and screened library.

We added a **descriptive sensitivity check** after seeing the earlier
outputs and before releasing the new inputs. Allow a linear combination
of any two screened directions with arbitrary signed gains. Pairs with
absolute cosine at least 1 − 10⁻⁸ count as one. We checked the closest
pair by independent least squares. The combination uses a larger model
class than the registered one-term library challenger. No coefficients
of a trajectory model were fitted for this check. It had no effect on
the search, invitations or forecasts.

| New panel | Requests | Expressions | Distinct expressions | Bound candidates | Tried | Admitted | Kept | Kept below 0.99 | Systems keeping one |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 23 | 51 | 36 | 1299 | 69 | 1 | 1 | 0 | 1 |
| Additional | 102 | 244 | 102 | 4047 | 303 | 68 | 29 | 7 | 15 |
| Combined | 125 | 295 | 116 | 5346 | 372 | 69 | 30 | 7 | 16 |

Each row follows the broader LLM procedure. Expressions count parsed
functions before the algorithm binds signals and scales. One request
declared no new form. Of the 375 possible extra starts the algorithm
used three for deterministic substitutes. Of 30 retained terms,
20 improved and ten worsened forecast NMSE relative to the completed
library **at the individual fit level**. Their mean effect on the full
panel was +0.000141 NMSE. Two of six kept when the graph test suggested
a missing route improved their forecasts. Four worsened them. On the
routed policy the number of retained LLM proposals fell to 24 on 14
systems, with 18 lower errors and six higher. They comprised 20 distinct
expression strings, including scalar multiples of the same shape. These are descriptive
breakdowns, conditional on selection.

| New panel | Count | Below 0.99 vs any one | Below 0.99 vs any pair |
| --- | ---: | ---: | ---: |
| All language starts | 372 | 89 | 14 |
| Passing admission | 69 | 13 | 0 |
| Broader LLM selections | 30 | 7 | 0 |
| Routed selections | 24 | 7 | 0 |

The seven selected terms below the single-direction threshold occurred
on four systems. Four improved forecasts relative to the completed
library in their respective fits and three worsened them.
None of the 14 proposals that remained distinct from all pairs passed
the admission checks.

On the new s48 in repetition 0, the fitter chose `T*exp(-T**2)` with
`T = 5X`. Even after adjusting the old coefficients, it behaved quite
differently from any single library option (closest cosine 0.597).
Combining `tanh(3X)` and `5X/(1+abs(5X))` brought that local cosine to
0.992. The language term raised forecast error by 0.000612 in this fit.
An expression can be useful to consider even when it loses the forecast
comparison.

For example, the earlier s07 fit in repetition 0 kept
`T*exp(-T**2)` in the broad language search. Its closest single
library direction had cosine 0.837. Two scaled hyperbolic tangents
together reached 0.993. On s35, `log1p(T**2)` stayed below the cutoff
even for its closest pair (0.989). Neither comparison establishes a
globally equivalent function or a physical law. Expressing a response
with one compact term can be useful even if two other terms approximate
it on this design.

## Numerical work

The complete deterministic continuation follows up to 40 construction
starts and up to 20 deterministic graph revision starts. It can use
up to seven further starts. The protected, broader and routing
experiments allow at most three more, each capped at 108 objective
calls. Within each of the three matched pairs we verified the **same
start count on every fit**. The number of callbacks can differ because
fits stop at different points. Extra checks below count the numerical
audits of continuations, excluding the common reconstruction. Logical
costs show what a user would pay for that procedure alone. Shared
starts and language requests ran once across procedures.

| New panel | Function requests | Total starts | Objective calls | Extra checks | LLM term starts | Admit | Select |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen hybrid | 0 | 6,392 | 421,951 | 0 | 0 | 0 | 0 |
| Complete library | 0 | 6,760 | 435,472 | 699 | 0 | 0 | 0 |
| Original successor | 23 | 6,760 | 435,790 | 703 | 51 | 6 | 3 |
| Extra library | 0 | 6,829 | 439,616 | 834 | 0 | 0 | 0 |
| Protected LLM | 23 | 6,829 | 439,090 | 829 | 69 | 1 | 1 |
| Broader library | 0 | 7,135 | 452,338 | 1,437 | 0 | 0 | 0 |
| Broader LLM | 125 | 7,135 | 452,058 | 1,433 | 372 | 69 | 30 |
| Restart control | 102 | 7,165 | 454,818 | 1,483 | 303 | 51 | 24 |
| Routed repair | 102 | 7,165 | 454,153 | 1,483 | 303 | 51 | 24 |
| Algorithm only | 0 | 2,140 | 152,127 | 0 | 0 | 0 | 0 |
| Algorithm + library | 0 | 2,252 | 156,469 | 214 | 0 | 0 | 0 |

All hybrid procedures also use 576 initial draws across the three
repetitions. Each algorithm-only control runs once per system. The
LLM is GPT-OSS-120B, temperature 0.7, provider default reasoning and
a 1,760-token completion limit. Initial seeds 617, 829, 1063 and 1237,
and function seed 5001, have offsets of 10,000 per repetition. Questions
went to the same service serially with cache and no quality retries.
These totals describe a comparison of policies. They do not establish
equal cost of a library trial and a hosted language request.

The prospective run made 701 service requests. Of 576 initial draws,
269 parsed, 288 hit the length limit and 19 failed description checks.
Of 125 function replies, 124 supplied parseable expressions and one
supplied no new form. No transport retries were needed. The initial
and function turns used 1,422,599 and 318,939 reported tokens
respectively, including the prompts. For the earlier panel, reuse of
the entire original record left 85 additional language requests.

## Decision for the research pipeline

Use the [single-problem runner](PHASE_C_PROTECTED_FUNCTIONS_REPLAY.md#one-public-problem)
with `--mode routed` for experiments prioritizing additional hypotheses.
Use `--mode protected` for the narrower comparison. Keep LLM graph
dialogue off. The evidence supports preserving access to creative
proposals under a fitting budget, with a deterministic alternative
always retained. It does not establish a dependable forecast advantage
from sampling another formula.

For future work, the largest risks are domain failures on new schedules
and failure to simplify an inactive state after adding a necessary input.
The library-only control should accompany any change to ordinary
invitations. A future study could use more independent families with
multiple outputs, vary which inputs are required or optional and test
whether training-based domain checks predict failed forecasts. None of
these changes entered the present evaluation.

## Reproduce and verify

Astra verified the submitted models before releasing any new reference
measurement. The second calculation reproduced every target and
effect score on both panels. On each panel this included 1,392 forecast
records, 5,568 scheduled events and 8,352 target trajectories. The
largest absolute difference between Astra and Orion was below 2 × 10⁻¹⁵.
The portable checker agreed with the released scores within 3 × 10⁻¹⁵.
Relative resampling endpoints agreed within 3 × 10⁻¹⁶.
On both panels we checked 864 additional decisions from the
single-problem implementation against the batched runner with fresh
optimization disabled. The original retrospective submissions were
reused with identical forecast receipts. Numerical agreement here
addresses scoring and replay with fixed draws. A live model service may
return different proposals on another run.

The local review package includes the 96 system pages, all curves,
decision ledgers, scoring tables and a standard-library checker.
An offline JavaScript smoke test exercised both interactive tables and
96 individual system pages. A browser security restriction prevented a
live preview of the local files.
After extraction, run `python3 -B -S check.py` to verify the archived
hashes and independently calculate event and paired response scores.
This check requires neither a service account nor a GPU. Reproducing
model training still requires the original input packets and request
journals.

The registration is commit `6104cddf`. The plan’s raw SHA-256 is
`e25e75403fa8a20e88b585fb6e62a424777d0c3968aa4c8c5481f4d94ee07961`.
The procedure is in `4106a392`, the single-problem interface and
score reconstruction in `ad4315e2`, and the paired reports and
independent lower-bound calculation in `49467373`. The implementation
selects by numerical evidence, declared ancestry, signal roles and
supplied requirements. Neither the controls nor a case's ordinal rank
enter a decision. A [rename check](../tests/test_protected_functions_roles.py)
preserved the nominated edits when all public names and event IDs
changed. In a separate negative control two signals moved together.
The lower bound remained positive but assigned neither signal the blame.

For one new problem use the [standalone commands](PHASE_C_PROTECTED_FUNCTIONS_REPLAY.md).
Choose the policy in advance. To replay the two experiments use the
same guide with the corresponding variables below. The original
responses are required for exact replay. No credentials, responses,
data or generated reports are in Git. Values ending in `_SHA` refer to
raw file bytes. Other digests refer to the canonical artifact content.

### Prospective panel

```bash
P=output/astra-protected-transfer-20261230
R=output/orion-protected-transfer-20261230/base
X=output/orion-protected-transfer-20261230/primary
MANIFEST_SHA=edbb0a14963079afd2e23e36068fd3c06d17274ff5da17ad681798ebbb03899a
ENROLLMENT_PIN=2b58c27cb77ecce15d1a1af05257f8d601457fae864d51ddc24f9d9432c0d2c5
INITIAL_BUNDLE_PIN=1896021c1068676c85f861cf4a4ee1b76f294a39e527cb82cae3ec04199a5a13
INITIAL_RECEIVED_PIN=adec016d7a89b9b59b5427a7e8ef49a122fa57182bfeee4e1b6d0de8dc5ff12e
SCREEN_PIN=f981bc116e089f27b2fa44f4b1bb3c02b67ed282bacfa76d5ff5554e31f86a5b
FUNCTION_BUNDLE_PIN=b8dded0e43fb3e55ffa3ad4cf0f83a724b5fc74074bb833f56810f35476a864f
FUNCTION_RECEIVED_PIN=b3d8f7c5037354c872dc8af6c05b307fed3e516744fe1c2df860ffc757c86095
ORIGINAL_PIN=006ac48117ef89723eb6ff024fd4986e7637b452d974b3f76bf108123b809cc3
PLAN=d2562d2a564739b6140889429f83e2041bf85a21b6536024a25e57fb365f2f9c
BATCH_PIN=b430989607c0597f463a48c4680650ec99e6b39fe10a0e72bbf67485ed846b4f
WORKER_PIN=ab92da29daa728f9edf8a18ba1c7fd6e9afc3e91bf2d5590defff9486b37f2e8
TRAINING_PIN=be2fe049e2e23226431dd16277ebdd81497284af19ebc1686c9947268047918a
TRAINING_SHA=c98086ea01dcae0d267161b8c56a84036717e919b9b468cce7b7ceb24b6ffa27
EVIDENCE_PIN=41c4a3dbd33d6dae591e7f65f9744e1a882617b7eae93cf29ae6fced1d3063cf
ISSUED_SHA=f8aa23068e9d91d74c6036c55c14070f656d713d8662193300868e2363754f92
REFERENCE_SHA=6296c0545b40b6164a7a346b370d8d6fb14eeb112cd4f5fc83cf0888922f82b0
RECOUNT_PIN=0e1a2e8cfbe940c549abb92eec68db4c1b0b80c8349f8456d737c94e228fab64
REVIEW_PIN=8c3369b4774cc353e2b70bbc6c399202d5dffb233ac00136667eae591dd0604b
EXTERNAL_SCORES_SHA=498abd8355daa011a290523d38df292491a9fecaacb279fcee099bade5d25044
```

### Retrospective panel

```bash
P=output/astra-scratch-transfer-20261230
R=output/orion-scratch-transfer-20261230
X=output/orion-protected-transfer-20261230/retro
MANIFEST_SHA=d44ccb594c5af8099fce87cd2f0bab0eb9942e796cb6d3546442e1dab4db06ca
ENROLLMENT_PIN=f54c531f6f3ab1089601eca79130a2cf543fa66a5fc3f67631592f8a9e030367
INITIAL_BUNDLE_PIN=71242366ddeb7594a8b332afd275429a382c33cb23e87da11202dda711e7cd01
INITIAL_RECEIVED_PIN=cd057cbf6508d06c3c79cc6fca09a6b1db9b88713f0d18a95c5ec56ab39aeda9
SCREEN_PIN=a2cb18e01f09169ee06558ca714af37e53dcfe333c0eddb7b31568cf4931cbd2
FUNCTION_BUNDLE_PIN=8fd9c316e4472d13e52efae6b07c1f763ba49df63c95fa3f9a060e72c39843f5
FUNCTION_RECEIVED_PIN=9cf678e677d569bf4167e2a5663a4d8d1a45bd8af7d78693332433e112a0d787
ORIGINAL_PIN=ad93d045f1e2d2c20a2e2fdb895c5849b656bcea7c4b14a648c70b76f5aa1f52
PLAN=3d27f349085a1163dcf572a61e49db90cfdff29d36553e740c2e553bb75c4655
BATCH_PIN=391b6064c84eebc3222e26e05a4e00dabdd83ac8580ca0b326a3fae3eb0e0db1
WORKER_PIN=fcaf5858264ba4c9da3b33d6a8ea0c4debce3b49f072c7e046d0c3996c65027d
TRAINING_PIN=41b1843829bd57778c41c6fe1c4dd0481e8bab60f54ead28443a26d626a47e77
TRAINING_SHA=1791202d8449f6ef4422cf826d15f3a21f87171771ec473177ccd0ac5dada6a0
EVIDENCE_PIN=ab7dfda5a96511e6a3f3f1f602617b973bc85f3c6899fa636d0516aceacd77e0
ISSUED_SHA=03fc62d1d95b20ef7ec226a52a75b01c082bca4905e6be6b0201941a3f1f3252
REFERENCE_SHA=de32042834d25b10f07f6a7a7b9509d4e4bfa65832b2eb7ffe78dcc2d70fb926
RECOUNT_PIN=ed1ca15c2a0760df4ed9c5b83aaca6b139d6633b05ea6fef98c51dd06ddc1217
REVIEW_PIN=9ba3484917706bafa79524eb9c3a49f6a0f4bd042a7518f43799f630fe162886
PREVIOUS_SHA=930478c6ff6a6894bbfdba89043329eb424e49a9a9a709410e77af37527ef514
EXTERNAL_SCORES_SHA=c95cbe2362a436ab90c559939b33e1b70bbcf4d796b9b9f705242d4ed0d8a5b3
```
