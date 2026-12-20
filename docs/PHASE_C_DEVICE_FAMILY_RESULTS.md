# When an omitted training event changes a model

20 December 2026. Development study of a system with one prescribed input,
one measured output and common hidden preparation. Official validation
and test data remain closed.

**Use every training run to fit the proposed model.** A withheld training
event can tell us something about model choice or missing information.
Requiring success when a unique intervention is removed would ask the
algorithm to reconstruct information that may have been removed with it.
The primary evaluation for a paper should freeze the automatic procedure,
use all training evidence, and measure every requested forecast on
independent data. Scoring the training fit cannot replace that evaluation.

## Four different uses of the data

| Purpose | What the algorithm sees | What can change |
|---|---|---|
| Complete training | Equations, inputs, measured starts and all training trajectories | Construction, fitting, revision and the recommended equation |
| Propose a second edit | Reweight individual trajectories to zero in a local approximation at the full-data fit | Which two edits are tried. Only complete training fit can promote an edit |
| Optional internal comparison | Reconstruct and refit from scratch without a group, predict it, then score its response | Which procedure or stopping round is retained. The deployed coefficients use all training events |
| External evaluation | Supply future inputs and starting observations to a fixed model, seal predictions, then open outcomes for scoring | Reporting only |

In the [28-packet rehearsal](PHASE_C_SHARED_GRAPH_RESULTS.md) the 408
outer requests were evaluation examples from training. The responses
were not available to the forecasting policy. The separate
[optional two-graph comparison](PHASE_C_GRAPH_COMMAND_SELECTION.md)
used inner omissions for selection. The single-event analysis below is
a sensitivity experiment. None of these numerical comparisons confers
a scientific mechanism certificate. All requests stay in the evaluation,
including those that are difficult to justify physically.

## What helped on the hard device?

One public description calls the input `u01` and the output `v01`.
It requests a causal memory, persistent coupling, nonlinear feedback and
output production. The alternative wording presents the same numerical
training set. The starting graph is a filtered input \(m\), activation
\(x\), a delayed inhibitor \(v\) and measured output \(y\). The first
three hidden starts are shared across experiments. The input is linearly
interpolated, and the solver receives the observed output only at the start.
The mathematical grammar is supplied by the developers. The algorithm
chooses and fits the additions, with no device name, handpicked command,
simulator query or time of a feature in its rule.

The [protocol](PHASE_C_FAMILY_SEARCH_PROTOCOL.md) starts every revision
from the same authenticated 22-parameter fit. Each trial adds at most
one coefficient and refits the free parameters jointly. The shared decay
constraint remains in force. Rank by local rollout sensitivities and take
up to two nonlinear trials at each of six steps, with at most 180 objective
evaluations per trial. Numerical work includes derivatives, independent
integration, and feasibility checks. Failed trials count toward the limit.
The original fit cost 8,426 objective evaluations. One clean replay from
the public prompt and all 16 training trajectories reproduced all 16
selected trajectories exactly. A second wording reproduced every original
and revised trajectory in the four primary arms.

**In-sample rollouts.** NMSE is the mean post-start squared error divided
by the population variance of fitting observations including starts.
Events have equal weight. The wins column uses a decrease greater than
\(10^{-8}\) in that event's NMSE relative to the original. Calls exclude
the shared parent.

| Search | Mean | Median | Worst | Wins / 16 | Added calls |
|---|---:|---:|---:|---:|---:|
| Original | .062040 | .035504 | .255137 | – | 0 |
| Continue optimization | .062040 | .035504 | .255137 | 0 | 469 |
| 119 changes within the original graph | .029601 | .018684 | .097249 | 13 | 1,432 |
| 25 changes allowing new edges | .036589 | .015326 | .257487 | 15 | 1,491 |
| All 144 changes immediately | .017831 | .011599 | .055510 | 14 | 1,116 |
| Same 144 opened in stages | .025441 | .023064 | .053066 | 12 | 1,611 |
| All 144 with reweighting for the second proposal | .018345 | .018936 | .041860 | 15 | 1,230 |

* **Fitting.** Further iterations on the original equations left the
  all-data score unchanged. [Orion's independent starts](PHASE_C_ORION_IDENTIFY.md)
  and the wider signed-coefficient control (NMSE .05757) leave local
  minima possible. Neither recovered the improvement from new terms.
  The final staged endpoint reached its 180-call cap. No global optimum
  is assumed.
* **Functional form.** Without adding any graph edge, changing the
  functions cut the error by 52.3%. The staged winner also introduced
  no new edges. The [causal lower bounds](PHASE_C_HISTORY_EVIDENCE.md)
  exclude mean training NMSE below .29394 for a shared affine input-output
  map and below .09096 for a quadratic one on these recorded values. This
  applies to the degree of the response in the observed history, not the
  degree of an ODE derivative.
* **Graph.** In the full menu the best search added terms through which
  internal activation and inhibition modulate the rate of the input
  memory. Changing only these dependencies also helped. The
  [two restrictions](PHASE_C_GRAPH_FAMILY_ABLATION.md) are separate
  greedy searches. Adding an edge also requires choosing a function for it.
  An additive decomposition of error into topology and equation components
  or unique identification of the mechanism would not follow.
* **Interventions.** The largest gain came on event 011 (.25514 to
  .02886). Events 010 and 013 worsened. In event 002 the observed peaks at
  2.5 and 39.9 have heights .269 and .307. Broad search puts them at 2.0
  and 40.1 with heights .709 and .483. Reporting only the time of the
  highest peak would exaggerate the timing error. Both the original and
  the revision miss the small intermediate peak at 14.8.

### The equations that changed

Use the [parent definitions](PHASE_C_ORION_CYCLES.md), with
\(M=s m,\ Q=(\tanh(su)-M)/2\). At the winning complete fit the algorithm
selected the following changes, in addition to refitting the original
parameters. Coefficients are rounded.

| Location | Added expression | Interpretation within this model |
|---|---|---|
| Speed of activation and inhibition | \(E_s=-.35231 M^3-.74397 M^2x\) | The timing of the feedback cycle can depend on how much of the input is stored and on the activation phase |
| Input memory | \(E_m=3.000 Qv-1.54643 x^3\) | Internal activity can affect how rapidly the memory adjusts to the supplied signal |
| Inhibitor | \(E_v=1.00378x^2-.45826M^2\) | Both internal activation and stored input can push the inhibitor independently of their signs |

The first two multiply their original rates by
\(\exp(\log(2)\tanh E)\). The third adds \(E_v(1-v^2)\) to
the inhibitor derivative. The resulting four-state model has 28
coefficient entries. Several coefficients touch or approach a bound.
The public data do not establish physical identities for \(m,x,v\).
Exact initial conditions, scales, terms and parameters accompany the
offline figure.

### Cost and numerical checks

For each single-term direction, projection gives a lower bound on
the loss of a regularized local box problem. Only contenders need
the more expensive constrained solve. Broad search skipped 750 of
849 such solves on the complete panel, with maximum local numerical
ranking gap \(2.59\,10^{-11}\). The approximation ranks terms. It cannot
exclude a lower nonlinear loss. Of 324 trials in the three primary revision
arms on the full fit and eight group complements, 71 required a finer
mesh on replay. None remained unresolved under the same numerical
tolerance in this separate audit. It kept the same winner on all data
and the original model under the optional comparison. This audit did
not expand any branch from a point rejected during the main search.

The [reweighted second proposal](PHASE_C_CONSTRUCTION_WITH_OMISSIONS.md)
changed the runner-up at three of six decision points. Those three
replacements lost their respective full-data trials. In round two
replacing the ordinary runner-up removed the term that otherwise won,
so subsequent edits started from a different equation. The new trajectory
improved on ordinary broad search on 5 of 16 events. Its worst event
improved, but it used 4,138 more local solves and gave slightly higher
mean error. The maximum gap in the local score for the second direction
was \(8.0\,10^{-12}\). This arm was specified after the ordinary results
and excluded from the initial policy decision.

## What can be ruled out with all 16 training events?

The [midpoint check](../scripts/graph_diagnosis/envelope.py) compares
all triples of distinct input schedules with identical starts and common
hidden preparation. They must share the same other conditions. Require
\(u_b=(u_a+u_c)/2\) at every knot in every supplied input. By linear
interpolation the identity holds for the entire schedule. It says nothing
about the system response by itself.

Consider any family requiring the scalar response to an intermediate
command to lie between the two endpoint responses at every observation.
This includes models monotone in the amplitude along this segment, with
either sign, even a different sign at each time. The restriction concerns
the final output. Individual monotone terms in a feedback ODE need not
imply it. Let \(d\) be the distance of the observed middle response from
the closed interval spanned by the endpoint outputs. At least one of the
two endpoint predictions has to meet or pass the middle prediction on the
offending side. The combined absolute errors of this pair are at least
\(d\), so one absolute error is at least \(d/2\). Their squared errors
sum to at least \(d^2/2\). For a single triple moving the middle output
and nearer endpoint to their midpoint attains both bounds. Taking the
largest bound over triples at each time and summing over time avoids
double counting. It can be conservative with overlapping triples or
additional dynamical constraints. Applying the bound to noisy measurements
would require allowing for the measurement error.

With \(N\) events, \(T\) common times, \(p\) inputs and \(H\) matching
triples, exact dyadic lookup takes expected \(O(N^2 pT + HT)\) arithmetic
operations ignoring integer sizes, plus sorting the triples. It requires
\(O(NpT+H)\) storage. The calculation takes the actual supplied starts and
schedules and knows no channel names. The report uses a single measured
start, a shared hidden initial condition and no other covariates. If there
are no such triples the check returns no evidence.

**Example found by the check.** Five triples qualified. The strongest
gap uses run 000 (zero), run 002 (half pulse) and run 001 (full pulse).
At time 24.7 their responses were −2.092, −10.258 and −2.065, respectively.
An interpolating model must miss at least one reading by 4.083 output
units. Across all times and triples the normalized squared-error bound
is .040448. A complete-data fit at .017831 therefore already rules out
this ordering restriction as a competitive replacement on the recorded
data. This descriptive bound used no omitted outcome or simulator query.
It was evaluated after fitting, so no fitting savings are attributed to it.

## What did removing events change?

The first two designs each have four disjoint groups. One partitions by a
fixed ordering based on event identifiers, the other groups similar input
waveforms together. Every row is predicted from a fit on the complement.
In the single-deletion experiment each prediction is based on the other
15 events. In all three columns we use the variance of the corresponding
fitting subset. The normalization computed from all 16 responses is only
a separate scale check after predictions have been frozen.

| Method | Omit four | Omit similar commands | Omit one |
|---|---:|---:|---:|
| Original | .39611 | .50177 | .35454 |
| Continue optimization | .40798 | .58771 | .37002 |
| Same graph | .58990 | .87047 | .67099 |
| New edges only | .50786 | .45890 | .43040 |
| Broad search | .59355 | .72868 | .60369 |
| Staged expansion | .73452 | .60685 | .59674 |

The optional [selection rule](PHASE_C_FAMILY_DIAGNOSTIC_PLAN.md) compares
original, continued, broad and staged training at the full budget. The two
restrictions on edges are later attribution experiments. Neither enters
the decision. The complete-data rule selects the sixth round of broad search.
Minimizing the larger mean across the two grouped comparisons instead
selects the original graph. Both fitted models are saved. Among earlier
stopping rounds, the first split alone favors round 1 of broad search
and the second favors round 3. Together they still favor the original.
No decision is based on the individual future response.

For the earlier [two-graph choice](PHASE_C_GRAPH_SELECTION_LIMIT.md),
internal selection improves one outer mean from .69783 to .41517 and
worsens the other from .50177 to .64140. Even with hindsight the latter
cannot be better than .45352 when choosing one graph per group among
those two fixed predictions. So graph selection matters but cannot on
its own repair the shared misses.

[Orion's re-estimation](PHASE_C_ORION_SINGLE.md) found unresolved original
optimization on two of 16 individual complements. For 002 and 008, the
15-event solutions actually fit their retained events better than the
coefficients transported from all 16. This is evidence against diagnosing
those two errors as optimizer failure alone. In the broader family, only
the three zero-input omissions retained the same six terms. The two
additional edges both recurred in five fits, one in five and neither
in six. The broad fit won 9/16 individual omissions. Events 001 and 008
account for 94.7% of its net increase in mean loss relative to the original.
Using a common denominator after all predictions gives means .35157 and
.60261, respectively. The sign of the difference survives the scale check.

**Scope of the information claim.** Consider a bounded missing effect of
at most one fitting SD, smoothness limit 4 in normalized command history,
and a first-order response at rate 16 per typical duration. In this class
the [additional minimax loss](PHASE_C_HISTORY_RADIUS.md) on deleting the
sustained negative command 005 is between .60766 and .60814. Equal training
likelihoods cannot distinguish the two signs of this possible missing
effect. The same intervals for 002 and 008 are [.01153, .01171] and
[.00741, .00763]. The actual errors there can be far larger. These are
limits for one explicitly stated class of possible extensions. They
cannot allocate a percentage of actual error to missing data or exclude
other assumptions that would allow prediction.

### Were different terms enough to recover the missing trajectories?

[Orion's joint refits](PHASE_C_ORION_SUPPORT.md) used identical starts for
the same 15-event parent and set every added coefficient to zero. One fit
used the additions selected from the remaining 15, the other used the
six terms found on the complete data. Both fits were capped at 720
objective calls. Only the second arm has hindsight access to the omitted
event through the term names. It is a diagnostic and ineligible for use
as an independent forecast.

| Omitted event NMSE | Original graph | Sequential broad search | Joint refit, 15-event terms | Joint refit, hindsight terms |
|---|---:|---:|---:|---:|
| Both new fits passed the original checks, 11 events | .26900 | .66726 | .64911 | .46205 |
| Finer numerical review, all 16 events | .35454 | .60369 | .59513 | .49739 |

All five flagged integrations met the same tolerance on finer grids
without changing fitted values. On all 16, swapping terms moved the
omitted NMSE by .19300 in absolute value on average. Changing how the
same terms were fitted moved it by .02327. These are sensitivities to
the particular changes tried. A better optimizer or a different family
could behave differently.

**Implication for the original question.** Both the wiring and the
functional forms limited the complete fit. Their relative usefulness
depended on the evidence available. When omitting groups of similar
inputs, the edit restricted to new dependencies beat the original
(.45890 versus .50177). Neither one-at-a-time removal nor the other
grouping gave this same result. On run 002 even hindsight terms worsened
the omitted error from 1.85790 to 2.45900 in the joint fits. These data
cannot tell us how accurately the device will respond to an unobserved
command. A failure after we delete evidence also cannot establish that
the complete training panel is insufficient.

## Where the time goes

Counting each starting search once per training subset gives the
following optimizer evaluations for the initial graph plus the three
primary revision arms. An internal comparison adds all eight subset
searches to the full fit. A single-deletion audit on the device adds
another 174,191 evaluations, but has no part in the selection rule.
Reused checkpoints are charged as if recomputed. Counts exclude local
solves, finer integration, the edge controls and the supplementary
shortlist. The cost of one evaluation depends on the number, lengths and
dynamics of the trajectories.

| Training system | Complete fit | Two internal partitions, extra | Total with optional selection |
|---|---:|---:|---:|
| Hard device | 11,622 | 98,407 | 110,029 |
| Rotating oscillator | 12,531 | 103,061 | 115,592 |
| Feedback cascade | 11,720 | 106,106 | 117,826 |

The default chooses on the complete data. Internal comparisons are useful
for diagnosing lack of robustness, and expensive if their only purpose
is to choose an equation. The two prospective control systems below
test whether spending this additional budget changes actual predictions.

## Separate prospective controls

We used the two existing development simulators for the
[prospective intervention design](PHASE_C_NEW_COMMAND_PLAN.md).
Models saw only the public task and eight training events per system.
Each commanded response was predicted by every surviving round on all
eight events. The optional choice used the grouped training comparisons.
[Reweighting](PHASE_C_CONSTRUCTION_WITH_OMISSIONS.md) only affected a
separate shortlist. Predictions for 32 new schedules per system and the
two decisions must precede the generation of those responses.

### Choices recorded before generating outcomes

| System | Using all eight events | Optional comparison | Also choosing a round |
|---|---|---|---|
| Rotating oscillator | Staged 6 | Broad 6 | Broad 5 |
| Feedback cascade | Broad 6 | Broad 6 | Broad 6 |

The decision, original forecast ledger and supplementary forecast ledger
have the following seals in that order. The model used in each decision
has been matched to its issued trajectories. The observed error on these
commands can be evaluated only after this point.

**Rotating oscillator**

```text
1c3c082f1ba781402a4f6883d1dda4a531c14276f24fce41418161dc0b4fd14e
ead7ddd1aa418058d345d6cf92a60a63d08757644318e16b3a3b509c10ab2afe
7985ab4d16f37b3e24dc57b817ae26f68fac4e808d48766fc16f3f91683e493e
```

**Feedback cascade**

```text
2820154d842ad49199dfd78e574affca70e455574d5870d1a90b58165bc77df4
a5ebb65e1b37d6230d57ed0d2aa64019198fcc59cdea3afe6e2e5e8995bd6c63
d7ec6454ba225104599cd654ed354b97bbd5035a670683c1eadc77ee93c54f82
```

### Outcomes on new commands

The [forecast record](PHASE_C_NEW_COMMAND_PLAN.md) and the two selection
decisions above preceded outcome generation (commit `1c3a5c14`). The
generators reproduced their own training data to within
\(8\,10^{-10}\) training standard deviations. All issued scores were
numerically verified. A candidate can fail during a search without the
retained graph failing to produce a forecast. Five of 288 internal trials
were rejected on rotation and 22 of 288 on the cascade. Full fits on
the two controls rejected zero of 36 each. The maximum local numerical
ranking gap was .00470 in the cascade complete fit. We cannot certify
that every shortlist on these controls was locally optimal.

| System | Method | Training | Omit by ID | Omit similar commands | 32 new commands | Wins vs. default |
|---|---|---:|---:|---:|---:|---:|
| Rotation | Original | .058313 | .40294 | .46247 | .180177 | 0 |
| | Continue fitting | .048218 | .37691 | .46922 | .174456 | 0 |
| | Broad, chosen by internal checks | .000463 | .04030 | .11935 | .002690 | 7 |
| | Staged, default | .000334 | .12427 | .07663 | .001808 | – |
| | Reweighted, supplementary | .035570 | – | – | .153905 | 0 |
| Cascade | Original | .234299 | 1.69789 | 1.79995 | 1.841999 | 10 |
| | Continue fitting | .220642 | 1.60624 | 1.87766 | .701866 | 31 |
| | Broad, chosen by both | .107426 | 1.64383 | 1.60986 | 1.711555 | – |
| | Staged | .115928 | 1.68788 | 1.76304 | 1.583156 | 20 |
| | Reweighted, supplementary | .091795 | – | – | 1.252070 | 26 |

**Using omissions for selection did not help here.** On the rotating
oscillator, the worst internal average differed by only .00492 between
broad and staged. Broad won one internal design and staged the other.
The more conservative choice lost on 25 of 32 new commands. Allowing
early stopping selected round five of broad search and increased mean
new-command loss to .003854. On the cascade both choices and both
budgets selected the same graph. Every candidate's mean exceeded 1.60
on both internal designs. Relative ranking can prefer a model even when
all available models struggle.

**Selection can depend on very few observations.** Leave the fitted models
unchanged and remove just one event's contribution from both internal
score tables. The decision switches in one of eight checks on rotation and
two of eight on the cascade. That is a sensitivity analysis of the score,
separate from removing an intervention before fitting.

**Why the cascade was difficult.** Orion independently replayed the
predictions and scores. For each event, squared error decomposes exactly
into squared mean error, squared difference of temporal standard deviations
and \(2\sigma_y\sigma_{\hat y}(1-\rho)\) using time averages after the start.
After normalization and averaging over the new commands, broad search
gave .00313 + .00159 + 1.70683. Continued fitting gave .00385 + .01159 +
.68642. Most error came from misaligned waveforms. A larger term menu
improved matching the training data without fixing that issue.
The [follow-up](PHASE_C_OUTPUT_FEEDBACK_CHECK.md) tests a structural
restriction shared by all four models.

Both controls use the same automatic procedure but only two systems.
Their new commands have different shapes and starts from those used in
the internal comparisons, which also had only six events per fit. The
choice made using all the data can win at one system and fail badly
at another. There is no justification for making either successful
omissions or the best training error a standard for final accuracy.

## How an omission can affect the delivered model

The optional command comparison really does change the forecast in this
case. Reissuing the same 16 requests from the two stored decisions gives
the following exact matches to the per-model records. These are replays of
the fitting inputs, with no future targets, for a software check only.

| Training option | Recommended model | Other model retained | Issued and matched |
|---|---|---|---:|
| Complete data only | Broad, round six | – | 16/16 |
| Include internal comparisons | Original | Broad, round six | 16/16 |

The [classifier for a missing return path](PHASE_C_OUTPUT_FEEDBACK_CHECK.md)
instead uses all trajectories to generate a graph edit. Removing one
training run from the cascade erased all evidence of a specific missing
dependency. That sensitivity is reported separately. The actual graph
revision used all inputs, states and starts available in training.

Use the installed scientific Python environment in the repository root.
Let `packet` contain the public task and training events and `work` be
a separate output directory. The complete fit also runs all three
revision procedures. This command has no internal omission loop.

```bash
export PYTHONPATH="$PWD/src:$PWD"
python -m scripts.graph_family.pipeline fit "$packet" --root "$work/complete" --workers 2
```

The alternative can reuse the same complete fits. This form avoids
repeating a complete fit or its numerical cost. For an entirely new
run, `pipeline fit --compare-commands` performs both steps in one call
in a separate location.

```bash
python -m scripts.graph_family.train "$packet" --mode omissions --root "$work/subsets" --workers 2
python -m scripts.graph_family.pipeline freeze "$packet" --full "$work/complete/all" --internal "$work/subsets" --root "$work/compare" --workers 2
```

Issue a common set of input-only requests. Each entry in the JSON list
has `initial`, `time`, `inputs`, `auxiliaries` and `covariates`. The
first contains the measured start. Include no future target array.
Use a separate location for each decision.

```bash
for policy in complete compare; do
  python -m scripts.graph_family.pipeline predict "$requests" \
    --decision "$work/$policy/review/decision.json" --root "$work/$policy-predictions" --workers 2
done
```

For the main paper results, choose the algorithm and its search budget
in advance. Give the deployed estimator all training evidence. Count
every independent request, report failures and measure the resulting
errors. Use the omission analysis to explain a decision or sensitivity
to loss of data. Report uncertainty about scientific requirements
separately. The [ablation plan](PHASE_C_PAPER_ABLATIONS.md) distinguishes
library coverage, search and the use of omissions.
