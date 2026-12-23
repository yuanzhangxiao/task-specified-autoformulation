# Stable symbols for the formal task

**Protocol addition, 22 December 2026 in Honolulu.** I inspected the
initial fits of the [direct formal run](PHASE_C_FORMAL_TASKS.md) and its
independent renaming control before writing this rule. Report those runs.
Do not choose the better spelling or the better model on any variant.

The constructor combined names supplied by the user with names for its
generated memory states and sorted the list. For example, `Gp` precedes
`autoM0`, whereas `signal00002` follows it. Even with the same random seed
the optimizer perturbed different coefficients. The maximum discrepancy
between the initial insulin predictions in the two runs was 18.23 pmol/L.
The issue arises inside the mathematical search even when the formal
meaning is correct.

## Rule fixed before the replacement run

1. Use exactly the same public documents, readings and training data.
   Replace the first channel in the declaration by `channel000001`, the
   second by `channel000002` and so on. Retain declaration order, channel
   roles, units, domain constraints, initializations and mechanism references.
   Keep an invertible table outside the numerical method. Type and value
   checks on the restored task and rows must pass before fitting.
2. Assign a document token from the encoded task and a counter for duplicates
   of an identical numerical packet. Keep the actual source digest and
   citations in the external register. Every occurrence gets its own fit.
   Neither public symbols nor prompt digests break mathematical ties.
3. Verify identical compiled inputs, including the token, under two
   changes of notation. Replace the original names with long neutral names
   and then with names that reverse their alphabetical order. Vary data
   dictionary order too. Do this for every packet before any numerical work.
4. Run the complete standalone combined policy from scratch for every
   presentation. Keep the budget, sign assumptions, checks, objective and
   stopping rule fixed, including no extra feature pass. This run is the
   operational recommendation regardless of its scores. The earlier
   name-sensitive runs are diagnostics only. Reissue all events, double
   check the public-to-internal map and report the comparisons after fitting.
   No validation or test inputs are used.

The formal channel list is ordered. Changing its declared order is outside
this invariance test. Permuting dictionaries on disk does not change the
declaration. A name-only substitution that preserves roles and the order
of the channel list gives the same numbered task and numerical histories.
Consequently a deterministic search of that packet receives identical
mathematical inputs. This claim does not cover changes to scientific
information, new kinds of mechanism, numerical libraries or hardware.
