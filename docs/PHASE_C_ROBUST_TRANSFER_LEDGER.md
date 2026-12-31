# Where a change in average error comes from

This is an explanatory accounting of the [registered comparisons](PHASE_C_ROBUST_TRANSFER_PLAN.md).
It was specified after training had begun and before issuance for
the new methods on any of these panels. We knew the earlier published
results and some current training results. There is no change to
the methods, votes, registered comparisons or uncertainty calculations.

## Checks and interpretation

1. Reopen each scored public forecast by digest. Check on every
   schedule that the three backups for routed and the one for compact
   preserve valid primary forecasts exactly. Compare the entire
   response, including issue flags, start and support. A different
   selected equation, a substituted curve receiving support, or a
   failure silently removed from the cohort is an error.
2. Compare shield with routed and combined with compact on precisely
   the schedules where their **own** shared primary failed. Keep
   repeated draws and show the number of distinct system-schedule pairs.
   Count improved, tied and worse cases. Keep both the original fraction
   of loss and the change as a contribution to the entire mean. Never
   measure success against a set of failures selected by the new method's
   forecast accuracy.
3. Decompose combined minus routed through polish, direct and compact.
   Each term is the difference of the already scored complete policies.
   This identity is order-dependent. A policy may gain by displacing an
   unhelpful restart even if it never adopts a smaller graph. For
   compact minus direct, distinguish an adopted cut, a shared point,
   and a different choice without adopting a cut. Report the sum of
   losses divided by the entire panel size within each category.
4. Tally structural screening, actual graph sizes, path repairs,
   and failures of valid issuance by the [boundary diagnostic](PHASE_C_ROBUST_TRANSFER_DIAGNOSTICS.md).
   Compare sizes as triples of hidden states, processes including any
   function correction, and coefficients including free initial states.
   Count an actual reduction against the starting model separately
   from accepting a deletion relative to a larger proposal. A failed
   sufficient boundary condition is inconclusive. Neither it nor any
   other result in this ledger influences the work allocated to a model.

## Running after verified scoring

Set `RECOUNT` and `PROFILES` from the verified output of
`scripts.robust_transfer.recount` and `scripts.robust_transfer.profiles`.
As in the [replay guide](PHASE_C_ROBUST_TRANSFER_REPLAY.md), use a
separate folder `Y` for each panel.

```bash
"$PY" -m scripts.robust_transfer.ledger "$Y" "$RECOUNT" "$PROFILES"
```

`analysis/ledger.json` contains the same event IDs and arm names, the
error decomposition and counts. Repeat the command to verify a saved
ledger. Only released forecasts and summaries are needed. No training,
hidden equations, reference curves or language calls are used by this
step.
