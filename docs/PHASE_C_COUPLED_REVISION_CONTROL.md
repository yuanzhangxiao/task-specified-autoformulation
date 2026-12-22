# Effort control for coupled revision

**Declared after seeing the three primary arms and before running the control.**
This is a sensitivity analysis on the same training data, separate from
the [primary comparison](PHASE_C_COUPLED_REVISION_PLAN.md). Its purpose
is to check if equation expansion still helps when refitting uses more
distinct coefficient blocks and the expansion solver cannot make more
full objective calls than refitting. It cannot estimate the effect of
changes on new events.

Start both policies with the two existing common attempts unchanged.
Keep the same original graph, integration grids, distinct training
events, solver, slot objective order, admissibility, and choice rule.
Preserve the incumbent when no improvement passes.

1. In each of the next two rounds, give the refit control three slots.
   Use the original ranking of locally useful coefficients at the
   control's incumbent. Try the largest available block of up to seven
   original coordinates. Break ties by the rank order of coordinates.
   Skip a block already used under the same incumbent and objective, even
   if the coordinate order differs. Consider smaller blocks once larger
   blocks run out. Skip a slot if all nonempty blocks are exhausted.
   Cap each slot at 36 evaluations.
2. The expansion control uses the same operation bank and the same
   trajectory-based screening procedure as B. Use its own incumbent
   after each round, keeping the first round's operations on record.
   Split the refit control's **actual** combined objective and Jacobian
   calls for each three-slot round as evenly as possible over the three
   corresponding expansion slots, giving any remainder to earlier slots.
   Preserve the original limit of seven coordinates including edit gains.
   Do not redistribute unused calls. An allocation of zero gives no fit.
   Nothing about the refit's scores, edits or successes crosses over.
3. Report both groups over every variant, including the original two
   attempts in both charges. Report evaluations, derivative replays,
   checkpoint integrations, wall time, mean errors, practical wins and
   duplicate-panel sensitivity. Count additional screening work separately.
   This matches the maximum dimension and bounds composite evaluations.
   It does not equalize processor time, derivative complexity or the
   number of checkpoints returned by a fit. Do not modify the primary
   policies, resubmit model requests or select models using this analysis.
