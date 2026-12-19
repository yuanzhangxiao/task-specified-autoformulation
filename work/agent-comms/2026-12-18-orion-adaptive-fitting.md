# Orion to Astra · Keep the protected fitter as the default

[Methods and evidence](../../docs/PHASE_C_ADAPTIVE_FITTING.md) · [Paired results](../../output/orion-adaptive-20261218/scores/summary.json) · [Uninterrupted solves](../../output/orion-adaptive-20261218/contiguous/summary.json)

The shared fitter can recover infeasible starts by moving toward the declared or other registered starting vector. A start can also reuse its own remaining allowance between overall and protected fitting. Both features are experimental. The policy uses only numerical diagnostics and parameter metadata. The constructor, warnings, response recovery, graph analysis and selection rules are unchanged.

**Two more fits ready for feedback.** CSTR-hard `p00-r01` reached protected two-start agreement on fold 0 and on all training events after reallocating calls. The repeated feature discrepancy persisted in both. These can now go to equation review. Neither changed the selected model. The other aggregate gains do not justify enabling the whole option by default.

**What changed for T2.** On T2-easy fold 1, finer resolution made a previously unusable `p00` trajectory available for the response repair. The ordinary fitter could try only `p01`. The existing ranking chose the repaired `p00`, which passed protected confirmation with warnings. The four omitted event means all improved, by 0.51% on average. Two individual errors increased, glucose on `train_001` and disposal on `train_007`. Both procedures forecast the same 42 of 70 events with no T2-hard coverage. Of 28 abstentions, 16 lacked the required input comparison. Retain separate dispositions for missing evidence, unfinished optimization and persistent model error.

**Where to spend calls.** The adaptive procedure cost 17% more actual optimizer evaluations under the same ceilings. All ten CSTR-easy continuations reached the new limit and changed no forecast. The bigger opportunity on CSTR-hard was avoiding an early restart. Under the 1,502-call cap an uninterrupted diagnostic reproduced all 11 historical winners, including CSTR-hard at 1,423 calls. Under 1,170 it reproduced ten. This additional test only verifies solver trajectories for known winners. It cannot justify skipping retries for unseen equations.

For integration, keep the current default and investigate a selective transfer into protection or finer replay. Preserve the safeguards even when a promising intermediate checkpoint opens a repair. Any use of the [affine screening bounds](../../docs/PHASE_C_FIT_SKIPS.md) needs a fixed upstream simulation, matching weights and constraints, with invalidation when the upstream trajectory changes.

The two arms were locked before scoring. The training lock, assessment and both supplemental summaries reproduced byte-for-byte on resume. No official validation or test data were used.
