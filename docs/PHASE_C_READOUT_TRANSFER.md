# Frozen comparison of terminal equation proposals

December 14, 2026. This is a paired diagnostic on training data. It does not change the admission policy.

## Scope

Freeze the deterministic readout rules from commit `58cfbc1`. The development graph D-33 is excluded. Use both remaining numerically qualified parents from the same twelve-event insulin study, D-32 and D-35. Both receive the three-stage meal cascade and the two existing starting strategies. Both have filtered infusion. D-32 shares an ancestor with D-33. D-35 uses a separate ancestor with a squared insulin-memory term. They are fresh for this downstream experiment but share the disposal graph and data. The other four events, official validation and test are out of scope.

Keep qualification of upstream trajectories, eligibility to request structural changes and the paired numerical comparison separate. Report any failures in the original two-start landmark and convergence tests. Compare the unrestricted conditional lower bound to each parent's original disposal loss. An automatic structure request needs a resolved miss on both starts. For research, run the same comparison even on an abstention or a failed upstream gate when both upstream trajectories can be replayed and the event budgets are valid. Flag these as diagnostic only. A failed replay or an invalid budget prevents the paired search. Never switch parents based on results.

## Common search and matched extension

Reproduce the term search, lag grid, protections and constrained readout fits from the [earlier study](../work/agent-comms/2026-12-14-orion-automatic-readout.md). Record the observed-initial and common-initial comparisons separately. The anchor for this extension is the common-initial candidate with 50% order protection. That arm previously gave the best worst-start error among ordered candidates on D-33. Freeze the insulin and glucose trajectories. For every equation fit each start separately and compare the same term set across starts. No parameter enters from the investigator-specified product fit.

Each arm retains the anchor and receives **three extra slots per parent**, each with one to three nonnegative basis terms and a bias. The deterministic extension introduces curvature by squaring one factor in one anchor term at a time, visiting terms in their original order, preferring the non-memory factor, then filling remaining slots by squaring the memory factor. The other arm gives GPT-OSS-20B one structured request per parent for three distinct new formulas. Supply the public roles, target, normalized signals, current terms and training discrepancies. The model may compose products, squares, bounded ratios, logarithms and hyperbolic tangents within a restricted grammar. Never run proposed code. Count invalid, duplicate, already enumerated, unused and failed slots without replacement. Reuse an identical formula across arms.

The maximum extra fitting allowance for each arm and parent is three term sets × two starts × 25 lag choices. Both arms use the same median initial level, nonnegative gains, order constraints, event caps, sampled floors and nine input removals. Report cost separately from quality. No inference retry or ranking by a language model is permitted.

## Endpoints

The numerical outcome is the larger disposal NMSE over the two starts. Retain the anchor as a fallback. Use the frozen preference for fewer terms within 5% of the best worst-start score, keeping the anchor on exact ties. Require both independent full-graph replays and all initial-order margins. Report whole-curve, initial-order, mechanism and other guard results separately. The frozen constant-gain direction test can withhold admission for a nonlinear term even with excellent numerical performance. A numerical result alone never promotes an equation. Record every missing or unsupported comparison. No population-level inference, causal identification or end-to-end generalization claim follows from this pilot.
