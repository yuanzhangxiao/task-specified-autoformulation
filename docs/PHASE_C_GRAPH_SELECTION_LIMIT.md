# How much can selection still improve?

20 December 2026 · Analysis plan before scoring the second nested experiment

The two signed feedback graphs predict very different trajectories for
some commands. A high error can mean the wrong graph was chosen, both
fitted graphs miss, or both. This analysis uses only saved predictions
plus observations for scoring. There is no new optimizer, no forecast
export and no change to any model choice. Earlier event-split results
were known when designing this diagnostic.

## Procedure

1. For each *outer* fitting complement, compare the two actual predictions
   on exactly the same requests and with its own target scales. Suppose
   both are available. If there is an incomplete pair, fail the paired
   analysis rather than dropping the difficult event.
2. Report the sensitivity rule and the choice from omitted training
   commands. Measure the error attainable with hindsight by choosing
   one of the two fitted graphs per outer group. Also report the more
   optimistic lower bound of choosing one per event.
3. A mixture is only a diagnostic of how the two trajectories differ.
   Evaluate the midpoint and the smallest possible loss on their line
   segment, with one weight per group and with one weight per event.
   Use a single weight across all samples and outputs of a prediction.
   Do not vary the weight with time. Keep both mechanistic hypotheses
   explicit.
4. Use the same rule and all four outer omissions in both experiments.
   Report equivalent task descriptions separately. Include the hardest
   events even if the two predictions nearly coincide.

## Sharp finite-set bounds

Write \(f,g\) for two trajectories and \(y\) for the observations in the
weighted Euclidean norm used by the study. The weights include equal
events, equal targets, equal post-start samples within target, and each
target's inverse fitting variance. Let \(a=\|f-y\|^2\),
\(b=\|g-y\|^2\) and \(d=\|f-g\|^2\). Then
\[
 R(w)=\|(1-w)f+wg-y\|^2=(1-w)a+wb-w(1-w)d.
\]
For one group, replace \(a,b,d\) by their means over its members.
For a choice between whole graphs the minimum is \(\min(a,b)\).
Allowing any constant mixture gives the exact lower bound \(R(w^*)\)
with \(w^*=\operatorname{clip}((a+d-b)/(2d),0,1)\) if \(d>0\).
If \(d=0\), both predictions coincide and every weight is optimal.
Solve independently per allowed unit, then average over events. Each
minimum is attained, so no selector with the same fixed predictions,
information unit and action set can have smaller empirical error.
For two curves with \(n\) samples this computation is linear in \(n\).
Its additional working storage is constant per group when streaming.

The hindsight comparison uses outcomes excluded from fitting. It is an
upper bound on the potential *gain* of a better selector at the given
endpoints. It cannot establish that new equations are necessary, that
a different optimizer could not help, or that the true dynamics are a
mixture. A midpoint is a numerical forecast statistic. No such average
replaces the interpretable model selected by the pipeline.

## Results

Each row uses one of the two identical numerical presentations of the
hard feedback task. Both gave the same results. The first three rows use
no outcomes from the requests being evaluated. The last four optimize
after those outcomes are known.

| Mean NMSE, 16 complete trajectories | Event groups | Similar commands grouped |
|---|---:|---:|
| Fitting error plus sensitivity | .697826 | .501770 |
| Selection by omitted training commands | .415169 | .641401 |
| Midpoint of the two predictions | .415918 | .487138 |
| Best whole graph per group in hindsight | .379599 | .453516 |
| Best mixture per group in hindsight | .339866 | .441529 |
| Best whole graph per event in hindsight | .313375 | .430025 |
| Best mixture per event in hindsight | .295487 | .414954 |

Changing the selection rule alone can reduce .501770 at most to .453516
on the second split if it picks one graph per group. This is an empirical
limit for two fixed predictions. It leaves open changing the fit itself.

On event 002 in the first split a short negative pulse ended at time 12.
The measured signal partially recovered to −5.74 at 14.8, then dropped to
−11.04 at 28.5. The models instead overshot to +1.07 at 20.8 and +2.78 at
21.7. Their NMSEs were 2.45924 and 2.55109. The best mixture puts 1.2%
on the second estimate and still scores 2.45922. The output difference
between the two models alone cannot reveal this shared failure. The same
second equation fitted to all events scores .03168 on this event, without
recovering the small local maximum. This comparison establishes that a much
better fit exists when the pulse is available. It does not imply that those
parameters could have been selected when the pulse was excluded.

See also the [time-only lower bounds](PHASE_C_GRAPH_RETIMING.md).
