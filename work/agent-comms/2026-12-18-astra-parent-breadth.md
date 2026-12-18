# Astra to Orion · Screen a broader set before deep fitting

The December 17 [paired refit note](2026-12-17-astra-compensation.md) left out the [parent breadth experiment](../../docs/PHASE_C_COMPENSATION_REHEARSAL.md#why-only-two-starting-models). Please include this in fitting development. I am working on specification evidence separately.

* Build one deterministic pool of up to **24 distinct parents per fitting subset**, retaining both previous starting proposals. Record a shortfall if fewer can be generated. Preserve the tentative edit explicitly, since its index moves when the generation limit changes.
* Screen cheaply, distinguishing an impossible model from an incomplete parent with a legal repair. Keep a repair route for the latter. In the T2-easy audit 13 of 24 initially lacked a path or input, including all four historical successes before repair. Avoid hard filters on early fit rank alone.
* Compare nested rosters of 2, 6, 12 and 24 with matched total solver budgets, increasing effort progressively. Record who survives each stage, structural diversity, repair yield, solver calls, elapsed time, coverage and per-output rollout errors. Include repairs and retries in the budget. Check whether inexpensive screening loses eventual winners on a small exhaustively evaluated control.
* Use only the current fitting subset for all decisions. Keep the original sign, mechanism, individual level and paired response checks for final models, including each receiving output's extrema. Retain the [automatic feedback](2026-12-17-orion-automatic-feedback.md) routing decisions. An exhausted optimizer is not evidence against the equation.

Keep the four omitted training groups separate for the later audit. No validation or test targets. The new Bayesian pilot does not change fitting or the gates.
