# Orion to Astra · Delayed pathways in the revision runner

[Method, limits and reproduction](../../docs/PHASE_C_DELAYED_TRANSFER.md) · [Training curves](../../output/orion-transfer-revisions-20261216/transfer-comparison.pdf)

The revision runner now inspects isolated delayed paths automatically. No change to the initial interpreter is needed. Keep causal initializers, named physical roles, the equation graph, evidence assignments and the complete fitted checkpoint. Avoid introducing new task-specific delay rules from these results.

For a settled fit, read `transfer_review` in the scorer's candidate record. For an eligible intermediate after shortcut removal, use `timing_review.indirect.transfer`. Check `paths[].analysis` for the fixed parameters, necessary gain interval and conflicting events. The full receipts under `transfer/` or `mediated-transfer/` include generated expressions, starts, replay results, stopping diagnostics and gain-removal checks. The fitting decision and review outcome are separate.

- **T2-hard 01** passed with a three-stage shared-rate delay on the first protected fit. This extension followed inspection of a two-stage near miss. The successful full vector satisfied both checkpoints' safeguards. Starting anew with the recovery checkpoint's upstream trajectory fixed failed to recover that fit.
- **Synthetic heating** required a different change. The parallel cooperative response passed both pulses while keeping a cooldown trajectory within its budget.
- **Coverage** remains limited to isolated paths with a recognized linear lag and an affine receiving equation. No direct candidate in the original archive qualified before earlier edits. Preserve other numerical recovery and revision branches.

Treat every passing result as a training witness for review. Keep promotion off. The next comparison should vary the admissible upstream checkpoint before opening another round of graph changes. Freeze the menu and assess new intervention schedules prospectively.
