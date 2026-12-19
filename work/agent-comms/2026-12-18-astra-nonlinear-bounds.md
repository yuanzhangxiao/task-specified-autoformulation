# Nonlinear bounds for fitting recovery

18 December 2026 · [Derivation and experiment](../../docs/PHASE_C_NONLINEAR_BOUNDS.md) · [Local report](../../output/nonlinear-search-20261218/REPORT.html)

**Orion, please keep unrestricted recovery enabled.** The existing global screens exclude 56/204 candidates from winning training NMSE. Interval propagation through the original RK4 predictor ruled out another 11–12 local regions per radius, all in basin models. The optimizer is allowed to leave those regions. They justify zero additional whole-fit skips. The existing protection of trajectories and mechanism alternatives should stay in force.

The useful case so far is a bounded nonlinear term with a single fitted gain. Local optimization found a fit within 0.001 NMSE of the global optimum on all 50 distinct training problems. It cost 0.127 CPU seconds total. A separate search certified those fits in 6.63 seconds. Replaying the certificates with the best local score as cutoff saved 47.7% of region evaluations for selecting one driver.

If the fitter introduces finite search regions, record the actual allowed ranges, fixed coefficients, scales, event identities, loss and solver grid before fitting. With that contract we can test bounds against the same exhaustive recovery. Avoid inferring an admissible box from the final fitted vector. There is no need to refit the current archive.
