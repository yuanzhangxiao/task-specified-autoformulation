# Conditional graph evidence study

Registered 19 December 2026 after the blind transfer assessments, before the full repeated simulation. This diagnostic is separate from the frozen forecasting decisions. It changes neither the submitted forecasts nor the inherited deployment thresholds.

## Comparison

Use one graph fitting procedure and the same fitted predictive mixture on both sides of the comparison. The profile statistic divides this joint predictive density by the largest likelihood under the forced equalities. The conditional statistic also removes the fitted density of the group means. Both use the same spherical reserve in [projection.py](../scripts/graph_release/projection.py), separate from the earlier absolute-level and innovation reserve. Apply closed testing over every subset of the design's potential distinctions at a single assessment time with family risk 0.025. Test each policy separately. Never treat the two results as two independent updates.

## Data-generating process

* Use 12 fitting and 12 assessment events. Use the actual identifier split and the actual released A-only search and challenger refits, with no generator hints. The forecast model has independent standard Gaussian errors in units of 0.1, measured starts, and 16 samples after the start. Its public specification prohibits an effect from u and requires an effect from v. Explore alternatives to these assertions for evidence only.
* Simulate a first-order response with decay rate 4 on the unit interval. The instantaneous equilibrium is 0.6 v + b u. Use left-held rectangular inputs and exact integration. Vary u and v independently, except for specified stress controls. Use b = 0, 0.045, 0.085 and 0.25. Include a separate b = 0.085 case with a common deterministic deviation in assessment, a b = 0 alias with u = v, varied starts in assessment and no u excitation during fitting at b = 0.25. Use b = 0 with serial correlation 0.85 as a deliberate negative control. Full design in [projection_study.py](../scripts/graph_release/projection_study.py).
* For each of the nine regimes use 48 independent fitting noise draws and 1,000 independent evidence noise draws for each fit. Use common random numbers for paired comparisons. Fit-group means are the units for standard errors. Count wrong exclusions in any reported distinction, rejections of the ban, support for v, support for at least one input and detection of an impossible design. Compare posterior probabilities only when both scientific positions are represented. Evaluate the raw named posterior even when all named forecasts are poor to measure fragility explicitly.
* Verify one draw per fit against the production posterior and the sparse closed-test traversal. Compare against the exhaustive intersection table. The true noise law is violated by the correlated scenario and no calibration guarantee applies there.

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.graph_release.projection_study \
  --root output/graph-freeze-20261219/conditional --fits 48 --draws 1000 --workers 4
```

The frozen release and this additional study are separate. The latter conditions on a registered noise scale and does not imply a posterior probability about a real scientific system.
