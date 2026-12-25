# Same-parent control for the final six fits

Register this additional control before viewing new Qwen replies or
new forecast scores. The [primary experiment](PHASE_C_FIT_ALLOCATION_PLAN.md)
and its [two ordered searches](PHASE_C_FIT_ALLOCATION_METHOD.md) stay
frozen. The question here is which difference it makes to **where** the
guided fits start. This is a secondary comparison.

1. Run three rounds of the numerical algorithm. Keep all 18 candidates,
   including the option of returning a simpler earlier model.
2. Give all three methods the exact same parent that the numerical
   procedure would use to propose the next term. As in the original
   procedure, it minimizes estimation error in round three, with ties
   resolved by complexity and then order. The internal selection winner
   need not be this parent.
3. For the final six fits run the ordinary numerical, L or LF proposal
   procedure on this parent. The first four edits are determined
   identically by numerical rank. Thus at least the first 22 fits coincide
   and at most two priorities can change. An unfilled nomination returns
   to numerical ranking as usual. Do not replace any earlier fit.
4. Use exactly the original selection rule and gain refit on all paid
   candidates. Verify the first 22 offers, charges and results against
   the numerical log. Lock all three sets of forecasts before scoring.
   Also compare after matching actual parameter trials to the minimum
   across these three methods and both seeds for each output.

In the registered 18/6 policy the guided search may instead nominate
an early term and follow a different branch, paying for six new fits.
The prefix theorem concerns two self-contained streams. It makes no
optimality claim over the different, shared-parent construction here.

Report the three held-out means and paired differences of late guidance
against D, the two-stream 18/6 and the adaptive alternative with the same
Qwen proposals. Also report how often the parent transfer changed a fit
or the final equation. Use the original system, seed, tie and bootstrap
rules. The trial-matched sensitivity here compares the three last-round
arms with one another only. Do not select a winner using these outcomes.
The earlier replay remains separate from the prospective evaluation.
