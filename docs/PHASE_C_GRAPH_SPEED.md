# Does the timing error require a different equation?

20 December 2026. Training-only development control for the [whole graph study](PHASE_C_SHARED_GRAPH_RESULTS.md).

A prediction that arrives late can reflect a bad coefficient or missing dynamics. To distinguish them, compare the existing estimate, a further refit of the same graph, and a refit with one additional coefficient. The forecasts in the primary study remain unchanged. The procedure is deterministic and never reads an answer from an omitted event at fitting time.

## One common edit

1. Work on the dimensionless equations actually used for fitting. Identify hidden levels for which a change in the pace of that level is admissible. Exclude measured variables and transport stocks with a conserved flow shared among equations. The adapter for each equation family supplies this information.
2. Take the symbolic state Jacobian at the fitted parameter values. On the subgraph of eligible hidden levels find the strongly connected components. For a component \(B\), let \(D_B\) contain every state on which **all** member equations already depend. This uses structural sparsity, which can overstate dependence if terms cancel.
3. For each \(j\in D_B\) and \(d\in\{1,2\}\), nominate one modification of the complete component
   \[
   \dot x_i = [1+\alpha\, h(x_j)^d] f_i(x,u;\theta),\qquad
   i\in B,\quad h(z)=\frac{z}{\sqrt{1+z^2}},\qquad |\alpha|\le 0.75.
   \]
   Use the supplied nondimensional coordinate. The odd function distinguishes the two directions. Its square permits a change that depends on magnitude alone. Other equations are untouched by this modification.
4. For fixed \(\theta\), the multiplier is between \(1/4\) and \(7/4\). Each new component vector is a positive multiple of the old one at the same state and input. Equilibria, component directions and inward signs at scalar boundaries are preserved. The time course of the coupled system can change. The statement about equilibria compares fixed coefficients. A joint refit can shift an equilibrium. A change of relative speeds does not in general preserve stability of the entire system.

In this implementation, eligible parents are the compact coupled pulse response and the two autonomous feedback alternatives. Both feedback alternatives are included wherever both were originally available. The public graph checks and signed-response activity probes remain in the comparison. The pulse graph's neutral linearization is unchanged by this edit since the hidden deviations and vector field vanish at rest. The positive common multiplier rescales the two-dimensional limiting feedback Jacobian at equilibrium. It preserves the signs of real parts in that plane. Exclude a refitted edge if the original model without the speed change no longer has the nominated driver in the same component.

## A local result for choosing one change

Let \(r\) be the stacked vector of fitting residuals after the initial sample, weighted so \(\|r\|^2\) equals the event-average NMSE. Give each event and target equal weight. Compute sensitivities \(J=\partial r/\partial\theta\) and \(s_k=\partial r/\partial\alpha_k\) at the parent with new coefficients zero. All changes can be differentiated in one pass through the discrete integration, regardless of which one is ultimately selected.

For a particular tangent \(s_k\), consider
\[
 \min_{\delta,\,|a|\le 0.75}\|r+J\delta+a s_k\|^2.
\]
Let \(Q\) be an orthonormal basis for the retained column space of \(J\) and \(P=I-QQ^\top\). For fixed \(a\), the best unconstrained refit removes exactly the projection on that column space. The remaining scalar problem has solution
\[
 a_k=\operatorname{clip}\left(-\frac{(Ps_k)^\top Pr}
                            {\|Ps_k\|^2},-0.75,0.75\right),\qquad
 G_k=\|Pr\|^2-\|Pr+a_kPs_k\|^2 .
\]
Set \(a_k=G_k=0\) when \(Ps_k=0\). Thus maximizing \(G_k\) minimizes the residual over **all** proposed one-coefficient edits in this local problem. A candidate whose effect can already be reproduced by refitting has no first-order value. Use \(P=I\) as a control that ignores refitting.

The implementation normalizes nonzero columns of \(J\) and drops singular values at or below the largest one times machine precision times the larger dimension. It treats residual directions within the corresponding relative precision as zero, ignores gains below a small numerical tolerance and breaks ties by canonical site order. With \(n\) residuals, \(p\le n\) old parameters and \(s\) sites, the ranking costs \(O(np^2+nps)\) after differentiation. It uses \(O(n(p+s))\) space. The result applies to the retained tangent space with free increments in the existing parameters. Actual nonlinear fits have box constraints, and ranking can change after a finite step. There is no guarantee for extrapolation.

## Prespecified comparison

* Start every refit at the identical parent with any added coefficient at zero. Each gets at most 32 function evaluations on the original integration grid and 12 on a doubled grid, with derivatives on every evaluation. Keep the previously identified readout decay fixed when present. A shared nominee needs only one fit. The single derivative screen and verification are separate work.
* Recheck training solutions by mesh refinement. Keep domain checks, the graph audit, each previously successful intervention comparison and every individually successful informative pulse check. Require a lower overall fitting NMSE and no increase in any target NMSE. Of eligible refits, keep the smaller loss with ties favoring the old graph. Otherwise retain the original estimate. The unadjusted nomination remains an ablation.
* Bind each result to the public fitting complement and the original construction record. Seal all decisions before forecasting. Independently integrate the fitted equations using adaptive DOP853 at the supplied signal knots and compare to RK4 at eight times the base resolution. Require agreement within 0.001 fitting SD. Score all post-start samples. Keep full-data fits separate and label the new hypotheses unresolved.

The graphs, the two response functions, their bounds and the numerical budgets are design choices. The code does not branch on packet labels, channel names, the number or locations of observed peaks, or withheld measurements. The new rule is a development test, separate from the fixed forecast policy.

## Reproduction

Start with the sealed fitting records from the [main rehearsal](PHASE_C_SHARED_GRAPH_RESULTS.md). Use the same interpreter and thread settings. Rerunning either command checks the existing records and resumes unfinished work.

```bash
python -m scripts.graph_speed.train --source "$B/joint" --base "$B/fresh" --compact "$B/closed" --root "$B/speed" --workers 2 "$P"/*/
python -m scripts.graph_speed.score --source "$B/joint" --base "$B/fresh" --compact "$B/closed" --root "$B/speed" --out "$B/speed-scored" --workers 3 "$P"/*/
```

## Observations

The 140 fitting records exposed 30 applicable subsets. There were 20
compact responses and ten pairs of feedback graphs. These 40 parents
include full-data fits and duplicated presentations. Each graph nominated
eight sites. The two rankings chose different sites 36 times. Reusing
identical nominations gave 116 nonlinear fits, including 40 refit-only
controls. They consumed 3,942 function evaluations. All 116 produced
numerically checkable endpoints. In 98 of the 232 optimization stages
the evaluation count reached its cap.

The table uses the same 16 omitted events in each row. The two device
rows evaluate different parents on the same observations. Renamed
replicates produced identical numbers for this control and are omitted
from the table. The last column can choose the old estimate, the refit
or the profiled edit using fitting data alone.

| Graph | Parent | Refit | Raw edit | Profiled edit | Protected choice |
|---|---:|---:|---:|---:|---:|
| Compact, T2 hard | .005755 | .005437 | .005369 | .004596 | .005063 |
| Compact, perturbed T2 hard | .009917 | .010218 | .008565 | .007431 | .009917 |
| Feedback with recovery | .715839 | .697491 | .723120 | .799920 | .716337 |
| Feedback with inhibition | .396106 | .394833 | .393153 | .547497 | .392999 |

These are estimates for each additional graph in isolation. For instance,
the primary whole-graph run used a different graph in half of the named
perturbed packet's omissions. That run's actual score is 0.012182.

**Peak counts and timing.** On canonical T2 hard, the protected choice
adopted one of the four edits, improving three events and worsening one.
It retained the parent's glucose and insulin scores of 11/11 and 10/11.
Using the profiled edit on every subset would have lost one insulin success.
On perturbed T2 hard the protected rule retained all four original estimates.
The unrestricted profiled edit beat refitting on 14/16 events but lost one
glucose success. Each full-data compact refit with the profiled edit lost
both an individual peak check and an intervention check.

**Extrapolation.** For the inhibited feedback system, the unprotected
profiled edit beat refitting on nine events. On one fast periodic command,
its error rose by 2.06 versus the parent. For the recovery system the
largest loss was +1.50 on a sustained command. These failures outweighed
small improvements elsewhere. The local projection can save fits when
parameters duplicate a new direction, but it cannot guarantee safe
extrapolation. Keep this experiment as an ablation.

The maximum independent integration discrepancy was 0.000006 fitting SD.
There were no sampled domain violations. Model record
`03ae49be28621a31f68e6f750068380d5f907820e5d530c42029054b5d4c0679`,
score record
`ee9846e462ded270b69c2c21562d94ca897fa6f01bc1023804cc31cdc157c94c`.
