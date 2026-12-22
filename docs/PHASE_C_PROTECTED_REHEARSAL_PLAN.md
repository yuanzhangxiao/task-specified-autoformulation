# From public instructions to protected equation and graph revisions

22 December 2026. Development protocol fixed before selecting revised
models. The unchanged [public constructor](PHASE_C_FULL_TRAINING_REHEARSAL.md)
can run while this stage is implemented. We use its complete training
policy in a new directory. Every packet supplies exactly its public prompt
and training split. Earlier studies of this suite informed the design.
No prior fitted graph, cached proposal, answer key, official validation
or test event is an input. The previous [coupled comparison](PHASE_C_COUPLED_REVISION_RESULTS.md)
motivates the deterministic library as the primary expansion method.
The separate optional 20B interface is unchanged and is off for this run.

## One rule for all packets

1. Make a fresh automatic selection with all training events. Check its
   input-only forecast against the exported representation. Preserve the
   public task reading, initialization, constraints and current scientific
   status. Use the original pipeline's fallback order where the numerical
   revision adapter is unsupported. Every variant and requested event
   stays in the accounting.
2. **Protect the numerical refit.** Give the original coefficients up to
   eight bounded fitting attempts in groups of two, three and three.
   Rotate sensitivity-ranked coefficient sets, skipping duplicates.
   Use the common optimizer and independently check its checkpoints.
   Commit a refit only after checking it against the starting model and
   the current incumbent. A successful intervention found on this path
   now constrains equation revision.
3. **Search and simplify.** Start with that refit. Give the deterministic
   coupled equation search two rounds of three attempts, adding at most
   one term per round. The first win may be provisional so that a pair of
   changes can work together. Rescreen the residual after each round.
   Pool eligible checkpoints including the no-change option. Find the
   lowest NMSE and take the simplest candidate within the larger of
   0.0001 and 5% of that best NMSE, the practical margin from the prior
   comparison. Compare all candidates to that same minimum. Minimize
   added states, new links, added terms, then mathematical operations,
   resolving residual ties by loss and stable order. This preference is
   local to the revision family. It makes no claim of minimality over the
   original construction search.
4. **Diagnose and refit.** Recompute every matched external-input contrast.
   Nominate one still-inadequate informative response. Give priority to a
   failed protected single-event intervention, then larger waveform RMSE
   in target training standard deviations. Resolve ties using coordinate and
   event order. We use neither benchmark names nor any nominated event,
   target, intervention time or sign. Attempt focused recovery on the
   existing graph, ranking adjustable coordinates by response sensitivity.
   Allow up to two refits. The optimizer uses the observed difference over
   the interval and at its measured extreme. Stop if a qualifying repair is
   found. A numerical failure cannot prove a graph structurally wrong.
5. **Escalate only on an outstanding response.** Check if a declared
   external driver can enter an editable differential rate leading to
   the affected observation, subject to the projected clauses, preparation,
   conservation and equation interface. Enumerate a missing direct link
   and paths via one new stable first-order state with shared zero initial
   value. Permit a filtered response, the difference of the current and
   filtered signals, or both routes where legal. No duplicate direct
   coefficient. Rates use the solver's time units. Search initial time
   scales from the sampling intervals and duration. Use the local
   predicted response across the coupled equations to shortlist at most
   four distinct trials. Fit the gain and, where present, time scale
   jointly with a block of existing coefficients. Audit the actual revised
   graph and trajectories. Keep the incumbent when no repair qualifies.
   The procedure can make a quantitative repair without identifying a
   scientific cause. Report concurrent shifts of auxiliary channels.

The numerical budget after initial construction is at most 20 fitting
attempts per variant, each with at most 36 objective/Jacobian evaluations
and up to three checkpoints. Count local screening, additional integrations
and independent audits separately. No repeat until success. Record attempted
operations, unavailable operations and rejection reasons. Fit one model per
packet for all schedules, with a fixed numerical fallback order. No model
is chosen by the error on an individual forecast.

## Admission and measurement

Keep the [existing safeguards](../scripts/coupled_revision/review.py) for
domain, initial conditions, coefficient sharing, signed recurring errors,
every event and target, adequate intervention waveforms, signs, protected
rare amplitudes and previously retained reversals. Inspect the fitted graph
itself. New links must not bypass tied balances or any represented prohibition.

- On the measured clock protect captured extrema and recovery, using the
  existing roughness floor and a 20% excursion tolerance. Protect the
  timing of resolved internal extremes within 5% of the event duration
  or one adjacent sampling interval, whichever is larger.
- For a resolved peak–dip–peak or dip–peak–dip, measure both swings at
  the observed times. Preserve a captured amplitude between half and twice
  the observed size. Protect captured timing of the turning points, with
  a window no wider than half the nearest separation except for sample
  resolution. Report depth both at the fixed times and at the forecast's
  own extrema. These are engineering tolerances, not error distributions.
- Ordinary changes require a stable NMSE improvement on two integration
  grids. Focused repairs must convert the nominated contrast to adequate
  on both grids, including its maximal observed response. The inherited
  50% relative waveform RMSE and 20% extreme-error bounds apply. A
  successful rescue may cost up to the smaller of 5% of mean NMSE and
  0.0001 in absolute NMSE, plus numerical roundoff. All other checks
  remain in force. Prefer a simpler qualifying repair in a practical tie.
  No partial response improvement is counted as a repair.

Report aggregate and paired errors for the incoming, refitted, expanded,
simplified and final models. Show what the shape gate rejected and how many
new terms the complexity rule avoided. Retain the previous study as a
historical comparison only. Differences between sequential stages do not
isolate all effects. Report the 28 variants, numerically duplicated
presentations, all events and each missed response. Repeat decisions under
renaming after compilation and test synthetic positive and negative
controls. Independently replay the chosen models from initial observations
and permitted schedules only. An unresolved specification assessment
does not withhold a forecast. The run measures training reproduction and
readiness for an independent evaluation, without claiming generalization.

## Pre-run clarifications from independent synthetic controls

These changes precede all protected benchmark revisions. Public parent
construction is already running independently. A synthetic nonzero
resting input moved an augmented equation off its required equilibrium.
For a system with a neutral-equilibrium contract, center new inputs on
the inherited neutral level before scaling and verify equilibrium and
local stability on the full augmented field. Refuse the link if that
level is unavailable. A separate one-sample shift revealed that a trough
could become 2.5 times too deep without changing its value at the earlier
index. Protect the same half-to-double range on the forecast's own two
swings as a separate check, alongside both fixed-time checks. For equal
measured rare-response strength break ties using output coordinate order.
Neither gain direction nor clock time is supplied to the algorithm.
