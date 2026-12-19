# Conservative guard on graph release 2

The [guard](../scripts/graph_release/guard.py) independently reviews a frozen release-2 export before deployment. It can withhold a forecast. It cannot restore an abstention, change coefficients, reorder hypotheses or promote an alternative. The [numerical audit](PHASE_C_ORION_RELEASE_AUDIT.md) motivated this addition. All earlier release files and scores remain unchanged.

## Bind review before forecasting

```python
from autoformalism.staged_topology import content_hash
from scripts.graph_release import guard

# Run before opening prediction schedules. Supply the original training complement.
receipt = guard.review(export, prompt, rows)
guard_id = content_hash(guard.implementation())

# The wrapping runner seals the receipt, implementation identity and export.
# Check the sealed records again on deployment, including the upstream route.
if (
    receipt["verdict"] == "pass"
    and receipt["export"] == export["artifact_sha256"]
    and guard_id == content_hash(guard.implementation())
):
    predictions = guard.predict(export, events, alternative=0)
```

The caller must persist and check the review. Prediction is stateless and cannot reconstruct the original prompt and fitting complement. Both calls verify the original release and decision receipts. Review additionally checks the digest of prompt and sorted training rows and reconstructs each portable contract. A pass leaves all upstream warnings intact. The JSON receipt includes a verdict, reasons, scope, export digest and an ordered list of checks for hypothesis zero and every issued alternative. One failing hypothesis withholds the entire export. A failed forecast raises `ValueError`. Use an individual call per event when separate failure accounting is needed.

Identity of the guard under `content_hash(guard.implementation())` is `1f82f3942beae9517ce1aeaf2951dd4d864c7d5a07420e5c6a2105768c4684de`. The implementation identity of the underlying pipeline remained `349e30d172d0f3822682ac048c5c589f045436dbd090ce5fab97ccd37b60edc2` on the development machine. Pin both. Review makes no new fit or LLM calls. Resume can reuse a sealed review for the same identities and export.

## What passes

**Portable and continuous engines** receive the scope `public_paths_and_finite_grid`. Every training event must replay. For each positive public clause at least one of its permitted sources must meet both the graph requirement and the intervention checks. Every prohibition is checked against the reconstructed graph. The release parser must accept every sentence. The guard recovers the literal distinction between “through memory” and “through a hidden state” and verifies the projection back to the frozen parsed clauses. A measured dynamic intermediate can support memory. A hidden-state request requires an intervening unobserved dynamical mode. Initial-value anchors and lags fed only by a target back into its own equation cannot establish hidden transmission.

**Protected and signed legacy engines** receive the scope `legacy_graph_receipt_and_finite_grid_only`. They require the original admissible effective-graph review and their own replay checks. The guard retains their declared target domains. An explicit `unspecified` remains unrestricted on the signed route. The portable intervention logic does not cover the legacy scientific templates. Report these routes separately.

**Every forecast** uses a separate singleton call at the selected index. The [replay checks](../scripts/graph_release/guard_replay.py) require the declared layout, finite returned samples, the right length and literal inequalities in output units. Even a tiny negative value fails a nonnegative requirement. A zero fails a positive requirement. There is no clipping. Portable and continuous starts must match the supplied measurements up to floating-point roundoff. For targets with a sign constraint the fixed engine also checks 16 and 48 subdivisions per input interval. The continuous engine checks the substep endpoints of its event-specific replay. These finite checks leave behavior between grid points uncertified.

## How a net effect is witnessed

The [probes](../scripts/graph_release/guard_probes.py) simulate three coupled responses at fixed parameter values.

1. Replay the reference trajectory from its initial measurements and supplied signals.
2. Change one source. Move it halfway toward its observed low or high value. For time-varying signals keep the first knot fixed. For static covariates change the constant. A measured source is driven from its own simulated path toward an extreme of the simulated training paths. No later measurement is injected. Other equations evolve freely. The available schedules and the fitted model remain unchanged.
3. Repeat the change while holding the intervening modes on their reference trajectories. For a memory clause this also holds intermediate measured dynamic states fixed. Fixed additive modes contribute their reference terms. Continuous replicas share their clamped derivatives at every RK stage. The model retains its selected held or linear forcing convention.

The total effect is response 2 minus 1. A memory or hidden-state claim also requires a mediated effect, response 2 minus 3, on the same intervention. This prevents a surviving direct term from masking two canceling hidden routes. The two effects can peak at different samples.

The guard tries the two extremes on up to four evenly spaced contexts from the sorted training roster and stops at the first witness for each source. It checks the deployment grid and twice as many integration substeps. At each grid it evaluates post-initial output changes divided by the target's frozen training scale. Each required effect's fine-grid maximum absolute change must exceed both 1e−7 and sixteen times its maximum coarse-to-fine discrepancy. The reference must agree with the issued samples within 1e−9 normalized on the original grid and 0.002 on the finer grid. These conservative numerical thresholds are engineering choices. They carry no statistical interpretation.

An absent path, constant source, failed probes or unresolved cancellation can cause abstention. A passing witness establishes a response in this model under a specific numerical intervention. It gives no guarantee of physiological validity, identifiability, response under every schedule or agreement with an unobserved experiment. The guard leaves likelihood precision, optimizer convergence, support nomination and coefficient feasibility to their respective stages.

## Reproduction

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests/test_graph_release_guard*.py
ruff check scripts/graph_release/guard*.py tests/test_graph_release_guard*.py
```

The 19 synthetic controls cover cancellation across equations and filters, a preserved direct path, hidden versus measured memory, a disjunction, an unexcited source, a static driver, disagreement across grids, strict signs, alternate failures, legacy routes, receipt integrity, order independence and forbidden measurements. The wider focused suite passed 51 tests. On the original synthetic counterexamples the guard withheld the canceled model, the measured-only hidden-state claim and the missed interior sign crossing. The scaled model passed its training checks. Its new negative forecast failed at prediction. The two pre-existing abstentions stayed withheld. No previous blind submission was reopened or rescored.
