# Independent matched transfer protocol

19 December 2026. Agreed with the independent evaluator before opening challenge 3, following the [second transfer challenge](PHASE_C_ORION_BLIND_TRANSFER.md). This is a synthetic, training-only protocol separate from official benchmark evaluation. Release 2 remains fixed at `1b06050bbb945991888c9d89ad68f1e1f6e80382`. No change to its equations, proposal ranking, tolerances or inference is permitted after seeing outcomes.

## Design

The evaluator selects a new set of small noiseless systems independently, including difficult systems, with a public prompt in the [portable language](../scripts/graph_release/language.py), 12 public training events, and four omitted events each. The evaluator retains teachers and omitted responses. The constructor receives only public training signals before sealing all decisions. Prediction inputs include initial target values only. There are no LLM calls, task-specific changes or human selections.

Compare three nested policies on **identical events**, with one submission of all three together. The constructor is executed once per case. Its stored trials define the following counterfactuals.

1. **Fixed** (`first`) is the first, fixed-response portable rule. At most three terms, cost seven, width 28 and 12,000 search nodes per search. Keep every refusal.
2. **Continuous** (`continuous_without_edits`) retains the fixed rule if it issued a forecast. Otherwise it uses exactly the permitted extension in the [release protocol](PHASE_C_GRAPH_TRANSFER_PROTOCOL.md), keeping the prefix before any residual-guided edits. At most 12 continuous joint fits. Apply the identical verification, adequacy and complexity-based selection rule to that prefix.
3. **Final** (`final`) is the second release. It also allows residual-guided edits up to the total budget of 16 joint fits, normally four more than the prefix. In the continuous arm and its extension, the two stages have at most 60 and 24 evaluations per fit. There are up to six terms per equation and cost 16 in the extended family. Forecast only the primary model. Both warnings and ordinary releases are issued. Abstentions and failed numerical integrations remain distinct.

The code verifies these decisions before opening prediction inputs, then emits three SHA-256 digests under one receipt. The evaluator checks each file and scores the three together, using the [same scoring convention](PHASE_C_ORION_BLIND_TRANSFER.md) as before. Record all individual scores, ordinary and warning coverage, failures, refusals, complete cases and mean and worst complete-case NMSE. Report paired differences only on common issued events with the denominator stated, and case comparisons only on common complete cases. Summarize disagreements including simplifications and adverse changes. A case-level development pass requires all four issued without failures and mean NMSE at most 0.10. The threshold is a descriptive yardstick carried over from the training panel. It is not a theorem or a test of scientific validity.

These nested policies examine the contribution of **allowing** more search. They do not isolate an advantage per optimizer call. The continuous extension changes sampling conventions, candidate functions, state representation, search and coefficient optimization together. The comparison of its prefix to the final policy keeps all initial searches identical, while charging the latter for the extra trials. Treat each system as one experimental unit. No statistical claim about all scientific problems follows from this small purposive stress set.

## Reproduction

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.graph_release.matched --challenge "$PUBLIC_CHALLENGE" \
  --root "$AUDIT_ROOT" --sha256 "$REGISTERED_PROTOCOL_DIGEST" --workers 2
```

[Matched driver](../scripts/graph_release/matched.py) and [prefix reconstruction](../scripts/graph_release/development.py). The development driver is also used for four-fold omissions of training events on the retired first challenge. Those events informed the design, so the results are explicitly exploratory. Its scores exclude the initial sample, with scales derived solely from the fitting complement. Previously withheld first-challenge outcomes stay private.
