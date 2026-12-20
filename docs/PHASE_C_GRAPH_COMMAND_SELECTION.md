# Comparing fitted feedback equations on complete external commands

20 December 2026 · Optional extension to the [shared constructor](PHASE_C_SHARED_GRAPH_CHOICE.md)

The numerical question is which of two fitted equations to keep when
they explain existing trajectories, yet respond differently to a changed
external input. A **command** is the whole supplied input as a function of
time. Distinct initial states with the same command can be valuable for
identification. Counting them as independent tests of a *new input* would
overstate the information in the training set.

## Running from public files

Use the project environment and three different paths for the public
directory, run directory and output file. The public directory contains
`proposer_prompt.txt` and `train.json`. Each JSON request in the list has
`time`, `initial`, `inputs`, `auxiliaries` and `covariates`. Include empty maps
for absent roles. Only the public fitting rows contain target trajectories.

```bash
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.graph_choice fit --compare-commands --root "$RUN" "$PUBLIC"
python -m scripts.graph_choice predict --root "$RUN" --out "$FORECAST" "$REQUESTS"
```

Repeat the same commands to resume. The training record fixes the choice for
every later request, including inputs outside the fitting distribution.
For the original comparison omit the option and use a separate run directory.
The [event study](PHASE_C_ORION_NESTED.md) and
[stricter command study](PHASE_C_ORION_GROUPED.md) also have batch workflows.
Those share computations when the complete numerical fitting problem is
identical. The above entry point needs no saved study or response to a
previous request.

## One rule for all public packets

1. Fit the original pipeline, including its interpretation and mechanism
   checks, from the public data. Keep its graph, fallback and uncertainty
   record. Only a signed, single-input, single-target feedback contract with
   common preparation, input memory, persistent coupling and nonlinear
   feedback is eligible for this comparison.
2. A constant input with at least three alternating prominent extrema in
   the measured output nominates the two candidate loops. Prominence is
   0.25 fitting standard deviations. If the original fit lacks a qualifying
   whole constant event, look for the same evidence strictly inside a
   constant input interval. Always integrate the *whole* trajectory from
   its declared start. This avoids inventing a new initial state at a
   change of input. Transient ringing may also activate this rule.
3. Retain the two eligible full fits. One is a [self-excited
   loop](PHASE_C_ORION_STABILITY.md), the other has a [delayed opposing
   state](PHASE_C_ORION_CYCLES.md). Both must pass their original
   activation and numerical checks. When whole events qualified, reuse
   the exact endpoints. The segment extension can cost two more full fits.
4. Group identical varying inputs together. Order distinct inputs by
   variation, energy, size and path, then distribute adjacent inputs into
   three blocks. Retain any entirely constant inputs in each training set.
   Require at least three distinct varying commands. Recheck the oscillation
   criterion on each complement. Fit both models anew on each complement,
   including scales and initial-state inference. This costs six additional
   fits if there is enough evidence.
5. Predict each omitted training command as a free rollout. For each model
   average post-start squared error divided by that inner training variance
   within events, then within commands, then equally over distinct commands.
   Choose the lower error among eligible models with complete predictions.
   Break ties by the original training risk and then by the first loop.
   When the comparison is unavailable retain the least-risk eligible fit.
   Retain the preceding forecast policy when neither is available.
6. Issue from the chosen **full fit**. Keep the previous forecast and
   both eligible alternatives. If integration fails, try the lower-risk
   fit, the other executable loop and the original forecast in that order.
   No external request supplies later measurements to this decision.

The run records the earlier scientific review separately and marks both
new hypotheses unresolved. A numerical advantage cannot establish which
internal mechanism is present. In particular, command selection cannot
recover a trajectory that neither fitted model predicts. See the
[finite-choice analysis](PHASE_C_GRAPH_SELECTION_LIMIT.md).

## When it helped and when it hurt

| Omitted data | Whole fitting risk | Omitted-command selection | Self-excited loop alone | Delayed inhibition alone |
|---|---:|---:|---:|---:|
| Hard device, ordinary event groups | .697826 | .415169 | .715839 | .396106 |
| Hard device, similar inputs grouped | .50177 | .64140 | .67519 | .50177 |
| Synthetic oscillator, four new commands | .005219 | .005219 | .005219 | .184354 |

The hard device comparison uses 16 omitted training trajectories per
description. The two descriptions agree exactly. On the original assignment
the inner comparison recovered a good prediction on the sustained negative
command. On the reordered inputs, it changed exactly one group and made all
four predictions in that group worse. Removing each individual inner score
in turn left that choice intact. Ranking stability is insufficient evidence
of accuracy on new inputs. The second study also admits the same evidence
from constant intervals in both arms. See the [grouped
replication](PHASE_C_ORION_GROUPED.md) for the full procedure.

The CLI was additionally fitted from the eight public training events
of the [rotating synthetic example](PHASE_C_GRAPH_TRANSFER.md). It chose
the original self-excited loop with mean inner error .03403 versus .48291.
Removing each of six varying commands from that arithmetic ranking changed
no choice. The original four independent numerical requests scored .005219
under the selected loop. The fitted decision and prediction hashes were
identical on resume. This mechanism example was designed during development.

Keep this procedure optional. The extra computation did not reliably beat
the cheaper rule. Before a comparison on unseen systems, fix whether to use
the option for the entire study. Picking it separately after inspecting
outer outcomes would defeat the comparison.

## Standalone replay from the public files

Fitting both graphs and their inner comparisons from the 16-event public
hard-device directory took 48 min 31 s on one local worker. Neither the
reviewed graph choices nor numerical estimates from the panel were loaded.
The original whole-event rule found persistent turns. The 13
distinct varying commands produced inner scores .776831 and .488878.
Both selection methods chose the lagged inhibitor on the full fit.

Every inner group record, both fitted models, both risk scores and the
whole choice matched the independently executed panel. Using only initial
values and prescribed forcing, both models reproduced the archived full-fit
predictions on all 16 events exactly. Those are replay checks on the fitting
data. For estimated predictive error use the separate omissions above.

* Decision `919ec0401307c129d2144ba403c1ad17be564df18fc4accc85d18284a99acd32`.
* Prediction `2f23a0bcf323ff74a22a0364eaa9d37e09aead65a214f8dd0ac358863374695d`.

Both digests were identical on resumption. See the [interval-only
option](PHASE_C_GRAPH_INTERVALS.md) for a less expensive alternative
and [continuation](PHASE_C_ORION_CONTINUATION.md) for a separate check
of local optimization.
